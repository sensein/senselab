"""`check_robustness`: whether each tool runs on the recordings people have, or refuses them clearly."""

import tempfile
import textwrap
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, fields, replace
from importlib.metadata import version
from pathlib import Path
from typing import Annotated, Any, Literal, cast

from pydantic import AfterValidator, Field, PlainSerializer
from senselab_core.kernel._base import Frozen, FrozenMapping, thawed
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.dataset import Dataset
from senselab_core.runtime.call import InputUnreadable
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.execution.executor import TIMED_OUT
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.runtime.worker_client import WorkerTimeout

from senselab._api.facade import Session, session
from senselab.evaluation._output import bullets, data_frame, plain, text_table
from senselab.evaluation.comparison import _check_kinds
from senselab.evaluation.conditions import SETTINGS, Condition, Kind, conditions, recordings_of
from senselab.evaluation.outputs import difference, kernel_values
from senselab.evaluation.plausibility import FlagRow, Ranges, duration_s, implausible, listed, same_answer
from senselab.evaluation.time_limit import TimeLimitReached, can_limit
from senselab.evaluation.tools import Answer, AnyTool, Ran, Reading, ToolRow, prepare, refuse_unbound

Status = Literal["ran", "refused", "absent", "failed", "stopped"]
"""What became of a tool on a recording.

`ran`: it gave an output. `refused`: it said it does not take this recording, senselab could not read the file, or the
tool cannot run on this host or under this license policy. `absent`: it gave an absent result, or None. `stopped`: the
time limit ended it. `failed`: anything else, such as an error that does not say it is a refusal.
"""

STATUSES: tuple[Status, ...] = ("ran", "refused", "absent", "failed", "stopped")

RUNS_CAVEAT = (
    "This says whether a tool runs, not whether it is right: it measures no accuracy. A tool can run on everything and "
    "be wrong on all of it."
)

STOPPED_TYPES = frozenset({TIMED_OUT, WorkerTimeout.__name__, TimeLimitReached.__name__})
"""The types of the faults a time limit leaves: of a call on the pool, of a worker, of a function in this process."""


class CheckSettings(Frozen):
    """What a robustness check rarely needs to change.

    Attributes:
        bind: The record input each port of a task, or argument of a function, reads; by name when empty. `Tool` gives
            one tool its own.
        time_limit_s: Seconds one call of a tool may take. A task's model is loaded outside it, and the pool gives a
            task a minute more, then several until it has replaced a worker that does not end by itself.
        repeat: Whether to run everything a second time, computed again, and compare the outputs.
        ranges: The lowest and highest value allowed by the name of an output column or by its unit, None for no bound;
            added to the packaged ones.
        slack_steps: How many of an output's own time steps a time may lie outside the recording.
        same_answer_min: The fewest recordings a tool must have run on for one answer to all of them to be flagged.
    """

    bind: Annotated[Mapping[str, str], AfterValidator(FrozenMapping), PlainSerializer(dict)] = FrozenMapping({})
    time_limit_s: Annotated[float, Field(gt=0)] = SETTINGS["time_limit_s"]
    repeat: bool = True
    ranges: Annotated[Ranges, AfterValidator(FrozenMapping), PlainSerializer(dict)] = FrozenMapping({})
    slack_steps: Annotated[float, Field(ge=0)] = SETTINGS["slack_steps"]
    same_answer_min: Annotated[int, Field(ge=2)] = SETTINGS["same_answer_min"]


@dataclass(frozen=True)
class CheckRow:
    """One tool on one recording.

    Attributes:
        tool: The tool's name.
        recording: The recording's id, for a generated one the condition's name.
        status: `ran`, `refused`, `absent`, `failed` or `stopped`.
        reason: Why it did not run; after `ran`, the outputs that are absent and their causes.
        fault_type: The type of the error.
        seconds: The time of the call that gave the output, None where the run keeps none, as for a task that failed.
        batch: How many recordings that call was over.
        repeat: Whether a second, computed run gave the `same`, or `differs`; None when that is not known.
        repeat_reason: How it differs, or why that is not known.
        difference: The largest difference between the numbers of the two outputs, None when more than numbers differ.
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


TABLES: Mapping[str, type] = {"items": CheckRow, "flags": FlagRow, "tools": ToolRow}
"""The tables of a `RobustnessCheck`, each with the type of its rows."""


@dataclass(frozen=True)
class RobustnessCheck:
    """Whether each tool ran on each recording.

    Attributes:
        items: One row per tool and recording.
        flags: Hints to look at an output.
        tools: How each tool was run the first time, its time, and its GPU memory where it used one. The records of a
            run hold no other memory.
        conditions: What is particular about each recording that was made for the check, by name.
        settings: The settings used, and the `directory` its files were kept in.
        versions: The versions of senselab and its parts.
        notes: What was not checked, and why.
    """

    items: tuple[CheckRow, ...]
    flags: tuple[FlagRow, ...]
    tools: tuple[ToolRow, ...]
    conditions: Mapping[str, str]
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
        parts.append(bullets("A second run gave something else", _repeats(self)))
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

    A recording a tool refuses or breaks on, or a tool that cannot run here at all, does not stop the others.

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
        dataset = recordings_of(made, work) if made else cast(Dataset, chosen)
        records = tuple(dataset.records())
        if not records:
            raise ValueError("a check needs at least one recording")
        refuse_unbound(tools, settings.bind, records)
        reading = Reading(records, dataset, settings.bind, None, lambda _: True, _read, True, settings.time_limit_s)
        runs = ("first", "second") if settings.repeat else ("first",)
        prepared = [
            [prepare(name, tool, replace(reading, session=_session(settings, work / f"{run}-{n}"))) for run in runs]
            for n, (name, tool) in enumerate(tools.items())
        ]
        lengths = {r.id: duration_s(r, dataset) for r in records}
        checked = [_checked([run() for run in again], lengths, settings) for again in prepared]
    rows = tuple(row for row, _, _ in checked)
    return RobustnessCheck(
        items=tuple(item for _, items, _ in checked for item in items),
        flags=tuple(flag for _, _, flags in checked for flag in flags),
        tools=rows,
        conditions={c.name: c.about for c in made},
        settings=thawed(settings.model_dump(mode="json")) | {"directory": None if directory is None else str(work)},
        versions={name: version(name) for name in ("senselab", "senselab-core", "senselab-worker")},
        notes=_notes(rows, lengths),
    )


@contextmanager
def _directory(given: Path | None) -> Iterator[Path]:
    """Yield a new, empty directory: one in `given` that is kept, or a temporary one."""
    if given is not None:
        given.mkdir(parents=True, exist_ok=True)
        yield Path(tempfile.mkdtemp(prefix="check-", dir=given)).absolute()
        return
    with tempfile.TemporaryDirectory(prefix="senselab-check-", ignore_cleanup_errors=True) as made:
        yield Path(made)


def _session(settings: CheckSettings, store: Path) -> Session:
    """Return the session in force with a result store of its own at `store` and calls bounded by the time limit."""
    current = session()
    profile = current.execution or (current.pool.profile if current.pool is not None else ExecutionProfile.load())
    timeouts = profile.timeouts.model_copy(update={"request_s": settings.time_limit_s})
    return replace(current, execution=profile.model_copy(update={"timeouts": timeouts}), pool=None, store=store)


def _read(value: object) -> object:
    """Return an output as kernel values; one whose every part is absent is the first part's absence."""
    held = kernel_values(value)
    parts = list(held.values()) if isinstance(held, Mapping) else []
    return parts[0] if parts and all(isinstance(p, Absent) for p in parts) else held


def _status(answer: Answer) -> tuple[Status, str]:
    """Return what became of a tool on a recording, and why it gave no output."""
    fault, none = answer.fault, answer.none
    if none is None:
        return "ran", ""
    if none == "refused":
        return "refused", answer.reason
    if none in ("absent", "missing"):
        return "absent", answer.reason or "it gave None"
    if fault is None:
        return "failed", answer.reason
    if fault.type in STOPPED_TYPES:
        return "stopped", fault.message
    said_so = fault.fault == "content" and not fault.gap
    return "refused" if said_so or fault.type == InputUnreadable.__name__ else "failed", fault.message


def _checked(
    runs: Sequence[Ran], lengths: Mapping[str, float | None], settings: CheckSettings
) -> tuple[ToolRow, list[CheckRow], list[FlagRow]]:
    """Return how a tool was run, its row for each recording and its flags, from its one or two runs."""
    (row, answers), again = runs[0], runs[1][1] if len(runs) > 1 else {}
    ranges = {**SETTINGS["ranges"], **settings.ranges}
    items, flags = [], []
    for name, answer in answers.items():
        status, reason = _status(answer)
        item = CheckRow(
            row.tool,
            name,
            status,
            reason or _absent_parts(answer.value),
            None if answer.fault is None else answer.fault.type,
            answer.seconds,
            answer.batch,
        )
        items.append(_repeated(item, answer, again[name]) if name in again else item)
        if status == "ran":
            found = implausible(answer.value, lengths[name], ranges, settings.slack_steps)
            flags += [FlagRow(row.tool, name, kind, message) for kind, message in found.items()]
        elif answer.none == "missing" or not reason.strip():
            flags.append(FlagRow(row.tool, name, "no_reason", f"it {_VERBS[status]} and does not say why"))
    held = [a.value for a in answers.values() if a.none is None]
    if same_answer(held, settings.same_answer_min):
        flags.append(
            FlagRow(row.tool, None, "same_answer", f"the same answer for all {len(held)} recordings it ran on")
        )
    return row, items, flags


_VERBS: Mapping[Status, str] = {
    "ran": "ran",
    "refused": "refused",
    "absent": "gave no result",
    "failed": "failed",
    "stopped": "was stopped",
}


def _absent_parts(value: object) -> str:
    """Return the outputs of a task that are absent and their causes, empty for none."""
    if not isinstance(value, Mapping):
        return ""
    return ", ".join(f"{port} is absent: {v.cause}" for port, v in value.items() if isinstance(v, Absent))


def _repeated(item: CheckRow, first: Answer, second: Answer) -> CheckRow:
    """Return `item` with what a second run gave beside it."""
    status, reason = _status(second)
    if status != item.status:
        why = f": {reason}" if reason else ""
        return replace(
            item, repeat="differs", repeat_reason=f"the first time it {_VERBS[item.status]}, then {_VERBS[status]}{why}"
        )
    if status != "ran":
        return replace(item, repeat="same")
    try:
        apart = difference(first.value, second.value)
    except Exception as error:  # noqa: BLE001 - outputs of any type
        return replace(item, repeat_reason=f"the outputs could not be compared: {error}")
    if apart is None:
        return replace(item, repeat="differs", repeat_reason="more than its numbers differ")
    if apart == 0:
        return replace(item, repeat="same", difference=0.0)
    return replace(item, repeat="differs", repeat_reason=f"numbers up to {apart:.3g} apart", difference=apart)


def _notes(rows: Sequence[ToolRow], lengths: Mapping[str, float | None]) -> tuple[str, ...]:
    unknown = [name for name, length in lengths.items() if length is None]
    functions = [r.tool for r in rows if r.kind == "function"]
    notes = [
        unknown
        and f"times were not checked for {len(unknown)} recordings of unknown length ({listed(unknown)}); give it in "
        "seconds as `duration_s` in the sidecar",
        functions
        and not can_limit()
        and f"{listed(functions)} had no time limit: it needs the main thread, and a system other than Windows",
        any(r.kind == "task" for r in rows) and "host memory is not in the records of a run; GPU memory is, per tool",
    ]
    return tuple(note for note in notes if note)


def _short(reason: str) -> str:
    return textwrap.shorten(reason, SETTINGS["max_reason"], placeholder=" ...")


def _tools_text(check: RobustnessCheck) -> str:
    counted = Counter((i.tool, i.status) for i in check.items)
    shown = [s for s in STATUSES if s == "ran" or any(counted[t.tool, s] for t in check.tools)]
    repeated = {t.tool: [i.repeat for i in check.items if i.tool == t.tool and i.repeat] for t in check.tools}
    memory = any(t.device_peak_bytes is not None for t in check.tools)
    return text_table(
        ["tool", *shown, "same twice", "seconds", *(["GPU GB"] if memory else [])],
        (
            [t.tool, *(str(counted[t.tool, s]) for s in shown)]
            + [f"{repeated[t.tool].count('same')} of {len(repeated[t.tool])}" if repeated[t.tool] else "-"]
            + ["-" if t.compute_s is None else f"{t.compute_s:.3g}"]
            + ([_gigabytes(t.device_peak_bytes)] if memory else [])
            for t in check.tools
        ),
    )


def _gigabytes(held: int | None) -> str:
    return "-" if held is None else f"{held / 1e9:.3g}"


def _items_text(check: RobustnessCheck) -> str:
    """Return the status of each tool on each recording, `*` beside one with a flag; empty for many recordings."""
    names = list(dict.fromkeys(i.recording for i in check.items))
    if len(names) > SETTINGS["max_rows"]:
        return f"{len(names)} recordings: each one's row is in the table `items`"
    flagged = {(f.tool, f.recording) for f in check.flags}
    status = {(i.tool, i.recording): i.status + "*" * ((i.tool, i.recording) in flagged) for i in check.items}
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
    """Return why tools did not run: the messages for conditions, for recordings of your own the types of the errors."""
    refused = {t.tool: t.refusal for t in check.tools if t.refusal}
    lines = [f"{tool} cannot run here: {_short(why)}" for tool, why in refused.items()]
    others = [i for i in check.items if i.status != "ran" and i.tool not in refused]
    hidden = not check.conditions and any(i.fault_type for i in others)
    lines += _grouped(
        (i.tool, i.recording, f"{i.status}: " + (_short(i.reason) if not (hidden and i.fault_type) else i.fault_type))
        for i in others
    )
    return [*lines, *(["the message of each error is in the table `items`"] if hidden else [])]


def _repeats(check: RobustnessCheck) -> list[str]:
    shown = check.conditions
    return _grouped(
        (i.tool, i.recording, _short(i.repeat_reason) if shown or i.difference else "see the table `items`")
        for i in check.items
        if i.repeat_reason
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
        for line in _grouped((f.tool, f.recording or "every recording", _short(alike[0].message)) for f in alike)
    ]
