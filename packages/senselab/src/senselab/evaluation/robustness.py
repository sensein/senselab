"""`check_robustness`: whether each tool runs on the recordings people have, or refuses them clearly."""

import functools
import math
import tempfile
import textwrap
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, fields, replace
from importlib.metadata import version
from pathlib import Path
from typing import Annotated, Any, Literal, cast, get_args

from pydantic import AfterValidator, Field, PlainSerializer
from senselab_core.kernel._base import Frozen, FrozenMapping, thawed
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.dataset import Dataset
from senselab_core.runtime.call import InputMismatch
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.execution.executor import FaultRecord
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_worker.faults import FaultClass

from senselab._api.facade import Session, session
from senselab.evaluation._output import bullets, data_frame, plain, text_table
from senselab.evaluation.comparison import _check_kinds
from senselab.evaluation.conditions import SETTINGS, Condition, Kind, conditions, recordings_of
from senselab.evaluation.outputs import Apart, difference, has_times, is_empty, kernel_values
from senselab.evaluation.plausibility import (
    FlagRow,
    Ranges,
    duration_s,
    implausible,
    listed,
    never_measured,
    same_answer,
    unmeasured,
)
from senselab.evaluation.scoring import guarded
from senselab.evaluation.time_limit import can_limit
from senselab.evaluation.tools import Answer, AnyTool, Reading, ToolRow, located, of_machine, prepare, refuse_unbound

Status = Literal["ran", "refused", "absent", "failed", "stopped", "not_run", "blocked"]
"""What became of a tool on a recording.

`ran`: it gave an output, which may be `empty`. `refused`: it said it does not take this recording, or senselab could
not read the file. `absent`: it gave an absent result, or None. `stopped`: the time limit ended it. `not_run`: it was
not tried, as it was ended before or the condition's file could not be made. `blocked`: the machine kept it from being
tried, and another one may not: it has no device for the tool, its disk or memory is full, the Slurm job has too little
time left, the tool did not start, or the license policy forbids it. `failed`: anything else, such as an error that does
not say it is a refusal.
"""

STATUSES: tuple[Status, ...] = get_args(Status)
WORDS: Mapping[Status, tuple[str, str]] = {
    "ran": ("ran", "it gave an output"),
    "refused": ("refused", "it says that it does not take the recording"),
    "absent": ("absent", "it says that there is no result"),
    "failed": ("failed", "it broke with an error"),
    "stopped": ("too slow", "the time limit of {time_limit_s:g} s passed"),
    "not_run": ("not tried", "it was given up before, or the file could not be made"),
    "blocked": ("cannot run here", "the machine or its settings kept it from being tried"),
}
"""The word a print has for each status, and its meaning."""
SAME = "same on 2nd run"
"""The print's column of the recordings whose second run gave the same."""

RUNS_CAVEAT = (
    "This says whether a tool runs, not whether it is right: it measures no accuracy. A tool can run on everything and "
    "be wrong on all of it."
)


class CheckSettings(Frozen):
    """What a robustness check rarely needs to change.

    Attributes:
        bind: The record input each port of a task, or argument of a function, reads; by name when empty. `Tool` gives
            one tool its own.
        time_limit_s: Seconds one call of a tool may take. A task's model is loaded outside it, and a worker on this
            host that does not end by itself is replaced about a minute later.
        end_after: A tool is given up, and the recordings left `not_run`, once this many of its calls ran into the time
            limit or lost their worker. Other errors never keep a recording from being tried.
        repeat: Whether to run a tool a second time, computed again, on each recording it ended by itself on, and
            compare the outputs.
        same_rel: The largest difference of two runs, as part of the largest number, that still counts as the same.
        ranges: The lowest and highest value allowed by the name of an output column or by its unit, None for no bound;
            added to the packaged ones.
        slack_steps: How many of an output's own time steps a time may lie outside the recording.
        same_answer_min: The fewest recordings a tool must have run on for one answer to all of them to be flagged.
    """

    bind: Annotated[Mapping[str, str], AfterValidator(FrozenMapping), PlainSerializer(dict)] = FrozenMapping({})
    time_limit_s: Annotated[float, Field(gt=0)] = SETTINGS["time_limit_s"]
    end_after: Annotated[int, Field(ge=1)] = SETTINGS["end_after"]
    repeat: bool = True
    same_rel: Annotated[float, Field(ge=0)] = SETTINGS["same_rel"]
    ranges: Annotated[Ranges, AfterValidator(FrozenMapping), PlainSerializer(dict)] = FrozenMapping({})
    slack_steps: Annotated[float, Field(ge=0)] = SETTINGS["slack_steps"]
    same_answer_min: Annotated[int, Field(ge=2)] = SETTINGS["same_answer_min"]


@dataclass(frozen=True)
class CheckRow:
    """One tool on one recording.

    Attributes:
        tool: The tool's name.
        recording: The recording's id, for a generated one the condition's name.
        status: `ran`, `refused`, `absent`, `failed`, `stopped`, `not_run` or `blocked`.
        reason: Why it did not run; after `ran`, what is particular about its output: parts that are absent and their
            causes, that it is empty, or that it could not be checked.
        fault_type: The type of the error.
        seconds: The time of the call that gave the output, None where the run keeps none, as for a task that failed.
        batch: How many recordings that call was over.
        repeat: Whether a second, computed run gave the `same`, or `differs`; None when that is not known.
        repeat_reason: How it differs, or why that is not known.
        difference: The largest difference between the numbers of the two outputs, None when more than numbers differ.
            Two runs count as the `same` up to `same_rel`.
        empty: Whether it ran and gave nothing: no text, row or item in any output.
        missing: The outputs that are absent, and the columns without a value in any row.
    """

    tool: str
    recording: str
    status: Status
    reason: str = ""
    fault_type: str | None = None
    seconds: float | None = None
    batch: int | None = None
    repeat: Literal["same", "differs"] | None = None
    repeat_reason: str = ""
    difference: float | None = None
    empty: bool = False
    missing: tuple[str, ...] = ()


TABLES: Mapping[str, type] = {"items": CheckRow, "flags": FlagRow, "tools": ToolRow}
"""The tables of a `RobustnessCheck`, each with the type of its rows."""


@dataclass(frozen=True)
class RobustnessCheck:
    """Whether each tool ran on each recording.

    Attributes:
        items: One row per tool and recording.
        flags: Hints to look at an output.
        tools: How each tool was run the first time, its time, and its GPU memory where the run's records
            hold it.
        conditions: What is particular about each recording that was made for the check, by name.
        generated: The names of those senselab made. The print shows the messages of errors on these alone.
        settings: The settings used, and the `directory` its files were kept in.
        versions: The versions of senselab and its parts.
        notes: What was not checked, and why.
    """

    items: tuple[CheckRow, ...]
    flags: tuple[FlagRow, ...]
    tools: tuple[ToolRow, ...]
    conditions: Mapping[str, str]
    generated: tuple[str, ...]
    settings: Mapping[str, object]
    versions: Mapping[str, str]
    notes: tuple[str, ...] = field(default=())

    def to_dict(self) -> dict[str, Any]:
        """Return the check as plain JSON values."""
        return {f.name: plain(getattr(self, f.name)) for f in fields(self)}

    def to_frame(self, name: str) -> Any:  # noqa: ANN401 - a pandas data frame
        """Return the table `name`, one of `TABLES`, as a data frame.

        Raises:
            ValueError: `name` is none of them.
            MissingExtra: pandas is not installed.
        """
        return data_frame(
            name,
            {t: ([f.name for f in fields(row)], map(plain, getattr(self, t))) for t, row in TABLES.items()},
        )

    def __str__(self) -> str:
        """Return the result as text, without the messages of errors on your own recordings, which can hold paths."""
        parts = [RUNS_CAVEAT, _tools_text(self), _items_text(self)]
        parts.append(bullets("Did not run", _reasons(self)))
        parts.append(bullets("Ran, with a remark", _remarks(self)))
        parts.append(
            bullets("A second run gave something else, as a tool that draws random numbers does", _repeats(self))
        )
        parts.append(bullets("Hints (*) to look at an output; none says it is wrong", _flags(self.flags)))
        parts.append(bullets("Notes", self.notes))
        return "\n\n".join(part for part in parts if part)


def check_robustness(
    tools: Mapping[str, AnyTool],
    recordings: Kind | Sequence[Condition] | Dataset,
    settings: CheckSettings | None = None,
    directory: Path | None = None,
) -> RobustnessCheck:
    """Run every tool on every recording, twice, and say whether it ran, refused, or broke. No accuracy is measured.

    A recording a tool refuses or breaks on, a tool that cannot run here at all, or a condition whose file cannot be
    made does not stop the others.

    Args:
        tools: The tools by name: a configured task (`sl.audio.SpeechToText()`), a function called with the recording's
            inputs, or a `Tool` saying how to run either. A function refuses a recording by raising
            `senselab_worker.faults.ContentFault`.
        recordings: `"audio"` or `"video"` for the generated `conditions`, a list of `Condition`, or a dataset of your
            own recordings.
        settings: The rest; see `CheckSettings`.
        directory: Where a new directory is made for the generated files and the results, which are then kept; with
            None they are removed at the end. Where tools run on other machines, name one those machines see.

    Raises:
        ValueError, TypeError, ApiError: the check cannot be made as asked. Raised before any tool runs.
    """
    settings = settings or CheckSettings()
    chosen = conditions(recordings) if isinstance(recordings, str) else recordings
    made = tuple(c for c in chosen if isinstance(c, Condition)) if isinstance(chosen, Sequence) else ()
    _check_kinds(tools, RecordSet([]) if made else chosen, None, None)
    if not tools or (given := [name for name, tool in tools.items() if isinstance(tool, Mapping)]):
        what = f"{given[0]!r} is a mapping of outputs you already have" if tools else "there is none"
        raise ValueError(f"a check runs its tools, each a task or a function by name; {what}")
    with _directory(directory) as work:
        dataset, unmade = recordings_of(made, work) if made else (cast(Dataset, chosen), {})
        records = tuple(dataset.records())
        if not records:
            raise ValueError("a check needs at least one recording")
        refuse_unbound(tools, settings.bind, records)
        reading = Reading(
            records,
            dataset,
            settings.bind,
            None,
            lambda _: True,
            _read,
            every_port=True,
            time_limit_s=settings.time_limit_s,
            end_after=settings.end_after,
            unread_ran=True,
        )

        def apart(run: str) -> Reading:
            return replace(reading, session=_session(settings, work / "results" / run), run_root=work / "runs" / run)

        first = {name: prepare(name, tool, apart(f"first-{n}")) for n, (name, tool) in enumerate(tools.items())}
        lengths = {r.id: duration_s(r, dataset) for r in records}
        checked, typed = [], {}
        for n, (name, run) in enumerate(first.items()):
            row, answers = run()
            repeated = _again(name, tools[name], answers, apart(f"second-{n}")) if settings.repeat else {}
            checked.append(_checked(row, answers, repeated, lengths, settings))
            typed[name] = _times_typed(answers)
    rows = tuple(row for row, _, _ in checked)
    order = [c.name for c in made] or [r.id for r in records]
    return RobustnessCheck(
        items=tuple(
            sorted(
                [i for _, items, _ in checked for i in items]
                + [_unmade(t, c, f) for t in tools for c, f in unmade.items()],
                key=lambda item: (list(tools).index(item.tool), order.index(item.recording)),
            )
        ),
        flags=tuple(flag for _, _, flags in checked for flag in flags),
        tools=rows,
        conditions={c.name: c.about for c in made},
        generated=tuple(c.name for c in made if c.generated),
        settings=thawed(settings.model_dump(mode="json")) | {"directory": None if directory is None else str(work)},
        versions={name: version(name) for name in ("senselab", "senselab-core", "senselab-worker")},
        notes=_notes(rows, lengths, [name for name, held in typed.items() if held is False]),
    )


def _again(name: str, tool: AnyTool, answers: Mapping[str, Answer], reading: Reading) -> dict[str, Answer]:
    """Run `tool` again on the recordings it ended by itself on, and return its answers for those."""
    kept = tuple(r for r in reading.records if _by_itself(answers[r.id]))
    if len(kept) < len(reading.records):
        reading = replace(reading, records=kept, dataset=RecordSet([located(r, reading.dataset) for r in kept]))
    return prepare(name, tool, reading)()[1] if kept else {}


def _by_itself(answer: Answer) -> bool:
    """Whether a tool answered, refused or failed in its own time, with its worker left."""
    if answer.held or answer.stopped or answer.unasked or answer.none in ("refused", "not_run"):
        return False
    return answer.fault is None or not of_machine(answer.fault)


def _times_typed(answers: Mapping[str, Answer]) -> bool | None:
    """Return whether an output holds times whose type is known, None when there is no output to look at."""
    held = [a.value for a in answers.values() if a.none is None and not a.unread and not is_empty(a.value)]
    return any(map(has_times, held)) if held else None


def _unmade(tool: str, condition: str, fault: FaultRecord) -> CheckRow:
    return CheckRow(tool, condition, "not_run", f"its file could not be made: {fault.message}", fault.type)


@contextmanager
def _directory(given: Path | None) -> Iterator[Path]:
    """Yield a new, empty directory: one in `given` that is kept, or a temporary one."""
    if given is not None:
        given.mkdir(parents=True, exist_ok=True)
        yield Path(tempfile.mkdtemp(prefix="check-", dir=given)).absolute()
        return
    with tempfile.TemporaryDirectory(prefix="senselab-check-", ignore_cleanup_errors=True) as made:
        try:
            yield Path(made)
        finally:
            from senselab_core.runtime.execution.warm import close_default_session_in  # noqa: PLC0415 - needs pydra

            close_default_session_in(Path(made))


def _session(settings: CheckSettings, store: Path) -> Session:
    """Return the session in force with a result store of its own at `store` and calls bounded by the time limit.

    On this host a worker past the limit is also given up sooner than its profile says (`robustness.yaml`).
    """
    current = session()
    profile = current.execution or (current.pool.profile if current.pool is not None else ExecutionProfile.load())
    faults, pool = profile.faults, profile.pool
    replaced = min(faults.infrastructure_replacements, SETTINGS["replacements"])
    changed: dict[str, Frozen] = {
        "timeouts": profile.timeouts.model_copy(update={"request_s": settings.time_limit_s}),
        "faults": faults.model_copy(update={"infrastructure_replacements": replaced}),
    }
    if profile.substrate.kind == "local":
        grace = min(pool.timeout_grace_s or math.inf, SETTINGS["timeout_grace_s"])
        changed["pool"] = pool.model_copy(update={"timeout_grace_s": grace})
    return replace(current, execution=profile.model_copy(update=changed), pool=None, store=store)


def _read(value: object) -> object:
    """Return an output as kernel values, as it is when it cannot be read; one with every part absent is absent."""
    held = guarded(functools.partial(kernel_values, value))
    if isinstance(held, FaultRecord):
        return value
    parts = list(held.values()) if isinstance(held, Mapping) else []
    return parts[0] if parts and all(isinstance(p, Absent) for p in parts) else held


_NOT_TAKEN = InputMismatch.__name__
"""The type of the fault of a recording that was left out before the tool ran."""


def _status(answer: Answer, settings: CheckSettings) -> tuple[Status, str]:
    """Return what became of a tool on a recording, and why it gave no output."""
    fault, none = answer.fault, answer.none
    if none is None:
        return "ran", ""
    if none in ("absent", "missing"):
        return "absent", answer.reason or "it gave None"
    if none != "failed" or fault is None:
        return "blocked" if none == "refused" or answer.unasked else cast(Status, none), answer.reason
    if answer.stopped:
        return "stopped", f"stopped after the time limit of {settings.time_limit_s:g} s"
    if answer.unasked or of_machine(fault):
        return "blocked", fault.message
    return "refused" if fault.refusal or fault.type == _NOT_TAKEN else "failed", fault.message


def _checked(
    row: ToolRow,
    answers: Mapping[str, Answer],
    again: Mapping[str, Answer],
    lengths: Mapping[str, float | None],
    settings: CheckSettings,
) -> tuple[ToolRow, list[CheckRow], list[FlagRow]]:
    """Return how a tool was run, its row for each recording and its flags, from its first run and its second."""
    ranges = {**SETTINGS["ranges"], **settings.ranges}
    items, flags = [], []
    for name, answer in answers.items():
        status, reason = _status(answer, settings)
        item = CheckRow(
            row.tool,
            name,
            status,
            reason or "; ".join(_particular(answer)),
            None if answer.fault is None else answer.fault.type,
            answer.seconds,
            answer.batch,
            empty=status == "ran" and _gave_nothing(answer),
            missing=_missing(answer) if status == "ran" else (),
        )
        items.append(_repeated(item, answer, again.get(name), settings))
        if status == "ran" and not answer.unread:
            found = implausible(answer.value, lengths[name], ranges, settings.slack_steps)
            flags += [FlagRow(row.tool, name, kind, message) for kind, message in found.items()]
        elif status != "ran" and (answer.none == "missing" or not reason.strip()):
            flags.append(FlagRow(row.tool, name, "no_reason", f"it {_VERBS[status]} and does not say why"))
    held = [a.value for a in answers.values() if a.none is None and not a.unread]
    if same_answer(held, settings.same_answer_min):
        flags.append(
            FlagRow(row.tool, None, "same_answer", f"the same answer for all {len(held)} recordings it ran on")
        )
    if guarded(functools.partial(never_measured, held, settings.same_answer_min)) is True:
        flags.append(FlagRow(row.tool, None, "never_measured", "every value of every output is missing"))
    return row, items, flags


_VERBS: Mapping[Status, str] = {
    "ran": "ran",
    "refused": "refused",
    "absent": "gave no result",
    "failed": "failed",
    "stopped": "was stopped",
    "not_run": "was not run",
    "blocked": "could not run here",
}


def _particular(answer: Answer) -> Iterator[str]:
    """Yield what is particular about an output: its note, its absent and missing parts, and that it is empty."""
    if answer.note:
        yield answer.note
    value = answer.value
    if isinstance(value, Mapping):
        yield from (f"{port} is absent: {v.cause}" for port, v in value.items() if isinstance(v, Absent))
    if _gave_nothing(answer):
        yield "its output is empty"
    if columns := _without_value(answer):
        yield f"no row has a value of {listed(columns)}"


def _gave_nothing(answer: Answer) -> bool:
    return not answer.unread and guarded(functools.partial(is_empty, answer.value)) is True


def _without_value(answer: Answer) -> tuple[str, ...]:
    found = () if answer.unread else guarded(functools.partial(unmeasured, answer.value))
    return found if isinstance(found, tuple) else ()


def _missing(answer: Answer) -> tuple[str, ...]:
    """Return the absent parts of an output, and its columns without a value."""
    parts = answer.value.items() if isinstance(answer.value, Mapping) else ()
    return tuple(dict.fromkeys([*(str(p) for p, v in parts if isinstance(v, Absent)), *_without_value(answer)]))


def _not_repeated(item: CheckRow, first: Answer, second: Answer | None) -> str:
    """Return why a recording was not run again: what kept its `second` run from being tried, else its first run."""
    if second is not None:
        return f"not run again: {second.reason}"
    ended = "it breaks the tool on its own" if first.held else "it ended the tool's worker"
    return f"not run again, as {'the time limit stopped it' if item.status == 'stopped' else ended}"


def _repeated(item: CheckRow, first: Answer, second: Answer | None, settings: CheckSettings) -> CheckRow:
    """Return `item` with what a second run gave beside it, None for no second run.

    Of an error for want of memory the message is not compared, which can say how much was free.
    """
    if second is None or second.none == "not_run":
        repeats = settings.repeat and item.status != "blocked" and first.none != "not_run"
        return replace(item, repeat_reason=_not_repeated(item, first, second)) if repeats else item
    status, reason = _status(second, settings)
    kind = None if second.fault is None else second.fault.type
    if status != "ran" or item.status != "ran":
        full = second.fault is not None and second.fault.fault_class is FaultClass.RESOURCE
        if (status, kind) == (item.status, item.fault_type) and (full or reason == item.reason):
            return replace(item, repeat="same")
        why = f": {reason}" if reason else ""
        said = f"the first time it {_VERBS[item.status]}, then {_VERBS[status]}{why}"
        return replace(item, repeat="differs", repeat_reason=said)
    if first.unread or second.unread:
        return replace(item, repeat_reason="the outputs were not compared, as they cannot be copied")
    return _compared(item, guarded(functools.partial(difference, first.value, second.value)), settings.same_rel)


def _compared(item: CheckRow, apart: Apart | FaultRecord | None, same_rel: float) -> CheckRow:
    """Return `item` with how far its two outputs are apart."""
    if isinstance(apart, FaultRecord):
        return replace(item, repeat_reason=f"the outputs could not be compared: {apart.message}")
    if apart is None:
        return replace(item, repeat="differs", repeat_reason="more than its numbers differ")
    if apart.part <= same_rel:
        return replace(item, repeat="same", difference=apart.largest)
    why = f"numbers up to {apart.largest:.3g} apart"
    return replace(item, repeat="differs", repeat_reason=why, difference=apart.largest)


def _notes(rows: Sequence[ToolRow], lengths: Mapping[str, float | None], untimed: Sequence[str]) -> tuple[str, ...]:
    unknown = [name for name, length in lengths.items() if length is None]
    functions = [r.tool for r in rows if r.kind == "function"]
    notes: list[str | bool | Sequence[str]] = [
        unknown
        and f"times were not checked for {len(unknown)} recordings of unknown length ({listed(unknown)}); give it in "
        "seconds as `duration_s` in the sidecar",
        untimed
        and f"no output of {listed(untimed)} holds times of a senselab type, such as `Intervals`; any other times in "
        "them were not checked",
        functions
        and not can_limit()
        and f"{listed(functions)} had no time limit: it needs the main thread, and a system other than Windows",
        any(r.kind == "task" and r.device_peak_bytes is None for r in rows)
        and "how much memory a tool used is not in the records of its run",
    ]
    return tuple(note for note in notes if note and isinstance(note, str))


def shortened(reason: str) -> str:
    """Return `reason` on one line, its middle left out past `max_reason` characters: its end can name the cause."""
    text, limit = " ".join(reason.split()), SETTINGS["max_reason"]
    if len(text) <= limit:
        return text
    head = textwrap.shorten(text, limit // 2, placeholder=" ... ")
    return head + text[len(head) - limit :]


def _tools_text(check: RobustnessCheck) -> str:
    counted = Counter((i.tool, i.status) for i in check.items)
    shown = [s for s in STATUSES if s == "ran" or any(counted[t.tool, s] for t in check.tools)]
    limit = check.settings["time_limit_s"]
    meanings = [f"{WORDS[s][0]}: {WORDS[s][1].format(time_limit_s=limit)}" for s in shown]
    repeated = {t.tool: [i.repeat for i in check.items if i.tool == t.tool and i.repeat] for t in check.tools}
    memory = any(t.device_peak_bytes is not None for t in check.tools)
    if any(repeated.values()):
        meanings.append(f"{SAME}: of the recordings it was run on twice, those with the same end and output")
    table = text_table(
        ["tool", *(WORDS[s][0] for s in shown), SAME, "seconds", *(["GPU GB"] if memory else [])],
        (
            [t.tool, *(str(counted[t.tool, s]) for s in shown)]
            + [f"{repeated[t.tool].count('same')} of {len(repeated[t.tool])}" if repeated[t.tool] else "-"]
            + ["-" if t.compute_s is None else f"{t.compute_s:.3g}"]
            + ([_gigabytes(t.device_peak_bytes)] if memory else [])
            for t in sorted(check.tools, key=lambda t: (not counted[t.tool, "failed"], bool(counted[t.tool, "ran"])))
        ),
    )
    gave = {i.tool for i in check.items if i.status == "ran" and not i.empty}
    without = [t.tool for t in check.tools if not counted[t.tool, "ran"]]
    nothing = [t.tool for t in check.tools if t.tool not in gave and t.tool not in without]
    said = f"Not shown to run, as no recording gave an output: {', '.join(without)}\n" if without else ""
    said += f"Ran, but gave nothing on any recording: {', '.join(nothing)}\n" if nothing else ""
    return f"{table}\n{said}{'; '.join(meanings)}."


def _gigabytes(held: int | None) -> str:
    return "-" if held is None else f"{held / 1e9:.3g}"


def _items_text(check: RobustnessCheck) -> str:
    """Return the status of each tool on each recording, `*` beside one with a flag; empty for many recordings."""
    names = list(dict.fromkeys(i.recording for i in check.items))
    if len(names) > SETTINGS["max_rows"]:
        return f"{len(names)} recordings: each one's row is in the table `items`"
    flagged = {(f.tool, f.recording) for f in check.flags}
    status = {(i.tool, i.recording): WORDS[i.status][0] + "*" * ((i.tool, i.recording) in flagged) for i in check.items}
    tools = [t.tool for t in check.tools]
    return text_table(
        ["recording", *tools, *(["what it is"] if check.conditions else [])],
        ([n, *(status[t, n] for t in tools), *([check.conditions[n]] if check.conditions else [])] for n in names),
        names=len(tools) + 2,
    )


def _grouped(said: Iterable[tuple[str, str, str]]) -> list[str]:
    """Return a line per tool and text with the recordings it is said of, from `(tool, recording, text)`."""
    held: dict[tuple[str, str], list[str]] = {}
    for tool, recording, text in said:
        held.setdefault((tool, text), []).append(recording)
    return [f"{tool} on {listed(names)}: {text}" for (tool, text), names in held.items()]


def _reasons(check: RobustnessCheck) -> list[str]:
    """Return why tools did not run: the messages for `generated` recordings, for others the types of the errors."""
    refused = {t.tool: t.refusal for t in check.tools if t.refusal}
    lines = [f"{tool} cannot run here: {shortened(why)}" for tool, why in refused.items()]
    others = [i for i in check.items if i.status != "ran" and i.tool not in refused]
    lines += _grouped((i.tool, i.recording, f"{WORDS[i.status][0]}: {_said(check, i)}") for i in others)
    functions = {t.tool for t in check.tools if t.kind == "function"}
    notes: list[str | bool] = [
        any(i.fault_type and i.status != "stopped" and i.recording not in check.generated for i in others)
        and "the message of an error on a recording of your own is in the table `items`",
        any(i.status == "failed" and i.tool in functions for i in others)
        and "a function says that it refuses a recording by raising `senselab_worker.faults.ContentFault`",
    ]
    return [*lines, *(note for note in notes if isinstance(note, str))]


def _said(check: RobustnessCheck, item: CheckRow) -> str:
    """Return why a tool did not run: on a recording senselab did not make, of an error of the tool only its type."""
    if item.fault_type and item.status != "stopped" and item.recording not in check.generated:
        return item.fault_type
    return shortened(item.reason)


def _remarks(check: RobustnessCheck) -> list[str]:
    return _grouped((i.tool, i.recording, shortened(i.reason)) for i in check.items if i.status == "ran" and i.reason)


def _repeats(check: RobustnessCheck) -> list[str]:
    """Return how second runs differ: a line per tool with the largest difference of numbers, then the others."""
    differ = [i for i in check.items if i.repeat == "differs"]
    numbers = [i for i in differ if i.difference is not None]
    largest = {i.tool: i for i in sorted(numbers, key=lambda i: i.difference or 0)}
    return _grouped((i.tool, i.recording, largest[i.tool].repeat_reason) for i in numbers) + _grouped(
        (i.tool, i.recording, shortened(i.repeat_reason) if i.recording in check.generated else "see the table `items`")
        for i in differ
        if i.difference is None
    )


def _flags(flags: Sequence[FlagRow]) -> list[str]:
    """Return a line per tool and kind of flag, with the first message when they differ."""
    held: dict[tuple[str, str], list[FlagRow]] = {}
    for flag in flags:
        held.setdefault((flag.tool, flag.kind), []).append(flag)
    return [
        line
        + (" (the first message; the others are in the table `flags`)" if len({f.message for f in alike}) > 1 else "")
        for alike in held.values()
        for line in _grouped((f.tool, f.recording or "every recording", shortened(alike[0].message)) for f in alike)
    ]
