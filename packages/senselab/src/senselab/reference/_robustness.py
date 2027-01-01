"""The "Runs on" page: what became of each tool on each recording, from the committed records of the runs.

`scripts/record_robustness.py` makes the records; `scripts/data/robustness_records.yaml` says on what.
"""

import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any, Literal, Self, get_args

from pydantic import AfterValidator, Field, ValidationError, field_serializer, model_validator
from senselab_core.kernel._base import Frozen
from senselab_core.runtime.envs import lock_file_sha

from senselab._api.packaged import env_lock
from senselab.evaluation.conditions import SETTINGS as GENERATED
from senselab.evaluation.robustness import WORDS, shortened
from senselab.reference._render import table
from senselab.reference._robustness_tools import (
    Kind,
    ToolId,
    entry,
    left_out,
    manifest,
    note,
    recordings_digest,
    setting_digest,
    settings,
    spec,
    tool_ids,
)

RECORDS = "docs_site/robustness_records"
"""The checkout directory of the records, one `<tool>.json` for each `ToolId`."""
Ended = Literal["ran", "empty", "refused", "absent", "failed", "out_of_memory", "stopped", "not_run"]
"""What became of a tool on a recording: `CheckRow.status`, with `empty` for one that ran and gave nothing.

`out_of_memory` is of a GPU."""
SAID: Mapping[Ended, str] = {
    **{status: WORDS[status][0] for status in get_args(Ended) if status in WORDS},
    "empty": "ran, but gave nothing",
    "out_of_memory": "ran out of GPU memory",
}
"""The page's word for each."""

_LINK = re.compile(r"https://[\w.-]+\.[a-z]{2,}(?=[/\s]|$)[\w./#%-]*")
_PRIVATE = re.compile(
    r"(?<![\w.])(?:~/|/(?=[\w.~-]*[A-Za-z])[\w.~-]+)|\b[A-Za-z]:\\|[\w.+-]+@[\w-]+\.\w|\b\d{1,3}(?:\.\d{1,3}){3}\b"
    r"|\b[a-z]*node[-_]?\d[\w-]*|\b(?:gpu|cpu|compute|login)-[\w-]*\d[\w-]*|\b[\w-]+(?:\.[\w-]+)*\.(?:edu|local|internal|cluster)\b",
    re.IGNORECASE,
)
"""A path from a root or a home, an e-mail, a network address, and the name of a machine."""


def refuse_private(text: str) -> str:
    """Return `text`, which a public record holds.

    Raises:
        ValueError: it has a path from a root or a home directory, an e-mail, or the name or address of a machine.
    """
    if _PRIVATE.search(_LINK.sub("", text)):
        raise ValueError("a record holds no path, e-mail, or name or address of a machine")
    return text


GAVE: frozenset[Ended] = frozenset({"ran", "empty"})
"""How a tool ended on a recording that it gave an output for, be it an empty one."""
BROKE: frozenset[Ended] = frozenset({"failed", "out_of_memory", "stopped"})
"""The ends that are an error of a tool, or its lack of memory or time."""
NOT_SHOWN = "Not shown to run: it gave no output at all."
"""What the page says of a tool that was tried and ended on nothing in one of `GAVE`."""
GAVE_NOTHING = "It ran, but gave nothing on any recording."
"""What the page says of a tool whose every output was empty."""

OUTDATED = "Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings."

Public = Annotated[str, AfterValidator(refuse_private)]
Shown = Annotated[Public, Field(pattern=r"^[\w .,()/@-]*$")]
"""Text the page shows, without a character that markdown or HTML reads."""
Model = Annotated[Public, Field(pattern=r"^([\w .,()/@-]*|https://[\w./-]+)$")]
"""A model's id as the page shows it: `Shown`, or an https address."""


class Versions(Frozen):
    """What a record is of: the tool, its versions, what it was tried on and how.

    `recordings` and `setting` are digests; the second is of the params, the check's settings, and the tools and models
    that make the inputs.
    """

    task_version: Public
    backend_version: Public
    env_lock: Public
    model_revision: Public | None
    recordings: Public
    setting: Public


class Tried(Frozen):
    """What became of a tool on one recording, the outputs and columns `missing` from what it gave, and its flags.

    `reason` is of a generated recording or a made-up text only. `without` is the task that gave no input for it. With
    `status_only` nothing but the status is held.
    """

    recording: Shown
    status: Ended
    generated: bool = False
    status_only: bool = False
    fault_type: Public | None = None
    reason: Public = ""
    repeat: Literal["same", "differs"] | None = None
    missing: tuple[Shown, ...] = ()
    without: Shown | None = None
    flags: tuple[Shown, ...] = ()

    @model_validator(mode="after")
    def _public(self) -> Self:
        if self.reason and not self.generated:
            raise ValueError("the reason on a recording of somebody is not in a record")
        more = (self.fault_type, self.reason, self.repeat, self.missing, self.without, self.flags)
        if self.status_only and any(more):
            raise ValueError("a recording marked status_only has its status only")
        return self


class Recorded(Frozen):
    """The record of one tool: what became of it on each recording.

    `device` is the name of the GPU, or `cpu`. `inputs` says for each input that no recording gives which tool made it.
    `seconds` is the computing time of the first run over all recordings, `gpu_bytes` the most GPU memory held.
    `last_failed` is the date of a later try that crashed, whose results are not here. Of a tool that crashed before it
    had a record, `tried` is empty and `commit` and `versions` are of that try.
    """

    format: Literal["robustness-record@2.0"]
    task: Shown
    backend: Shown
    model: Model | None
    versions: Versions
    commit: Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]
    date: Annotated[str, Field(pattern=r"^\d{4}-\d{2}-\d{2}$")]
    kind: Kind
    last_failed: Annotated[str, Field(pattern=r"^\d{4}-\d{2}-\d{2}$")] | None = None
    device: Shown | None = None
    inputs: Mapping[Shown, Shown] = Field(default_factory=dict)
    seconds: float | None = None
    gpu_bytes: int | None = None
    flags: tuple[Shown, ...] = ()
    tried: tuple[Tried, ...] = ()

    @field_serializer("inputs")
    def _plain(self, given: Mapping[str, str]) -> dict[str, str]:
        return dict(given)

    @model_validator(mode="after")
    def _of_something(self) -> Self:
        if not self.tried and self.last_failed is None:
            raise ValueError("a record says what a tool was tried on")
        return self

    @property
    def tool(self) -> ToolId:
        """Whose record it is."""
        return ToolId(self.task, self.backend, self.model)

    @property
    def said(self) -> str:
        """What the page says of a tool that no recording shows to give something, empty for another."""
        ended = {t.status for t in self.tried}
        return "" if "ran" in ended else GAVE_NOTHING if "empty" in ended else NOT_SHOWN


def versions(root: Path, tool: ToolId) -> Versions:
    """Return what a record of `tool` made now would be of."""
    backend, model = tool.declared(), entry(tool) if tool.model else None
    return Versions(
        task_version=spec(tool.task).version,
        backend_version=backend.version,
        env_lock=lock_file_sha(env_lock(backend)),
        model_revision=None if model is None else model.revision,
        recordings=recordings_digest(root, tool),
        setting=setting_digest(root, tool),
    )


class DamagedRecord(ValueError):
    """A file that is no record, or not the one its name says."""


def read_record(directory: Path, tool: ToolId) -> Recorded | None:
    """Return the record of `tool` in `directory`, None when there is none.

    Raises:
        DamagedRecord: the file is none, or of another tool.
    """
    path = directory / f"{tool.stem}.json"
    try:
        record = Recorded.model_validate(json.loads(path.read_bytes()))
    except FileNotFoundError:
        return None
    except (ValidationError, ValueError) as error:
        raise DamagedRecord(f"{path.name} is damaged: {type(error).__name__}") from error
    if record.tool != tool:
        raise DamagedRecord(f"{path.name} is the record of {record.tool.stem}")
    return record


def anchor(task: str) -> str:
    """Return the id of a task's section on the page."""
    return "runs-" + re.sub(r"[^a-z0-9]+", "-", task.lower())


def runs_on(root: Path) -> str:
    """Return the tables of the page: the recordings, then for each task its tools and what became of each."""
    by_task: dict[str, list[str]] = {}
    for tool in tool_ids():
        by_task.setdefault(tool.task, []).append(_tool(root, tool)[0])
    return "\n\n".join([_recordings(root), "## The tools", *(_task(t, said) for t, said in by_task.items())])


def counts(root: Path) -> str:
    """Return the first line of the page: how many tools gave an output, on what, and how many did not."""
    counted = Counter(_tool(root, tool)[1] for tool in tool_ids())
    damaged = counted["damaged"]
    parts = [
        f"{counted['gave nothing']} ran, but gave nothing on any recording",
        _are(counted["not shown"], "tried and", "not shown to run"),
        *([f"{counted['crashed']} crashed before it had a result"] if counted["crashed"] else []),
        *([f"{damaged} {'has a record' if damaged == 1 else 'have records'} that cannot be read"] if damaged else []),
        _are(counted["not run"], "", "not tried yet"),
    ]
    return (
        f"**{counted['run']} of {counted.total()} tools gave an output on a recording so far**, "
        f"{counted['made up']} on made-up values only. {', '.join(parts)}, and "
        f"{_are(counted['left out'], '', 'left out')}."
    )


def _are(count: int, was: str, what: str) -> str:
    verb = "is" if count == 1 else "are"
    return f"{count} {'was' if count == 1 else 'were'} {was} {verb} {what}" if was else f"{count} {verb} {what}"


def summary(held: Sequence[Recorded], commit: str) -> str:
    """Return a line per record with how many recordings ended in each way: crashes first, then other failures.

    A record of another commit than `commit`, or of before a crash, is said to be of before.
    """
    marks = {"": "", NOT_SHOWN: "; NOT SHOWN TO RUN", GAVE_NOTHING: "; GAVE NOTHING ON ANY RECORDING"}

    def line(record: Recorded) -> tuple[bool, bool, int, str]:
        counted, crashed = Counter(t.status for t in record.tried), record.last_failed is not None
        ends = ", ".join(f"{counted[s]} {SAID[s]}" for s in get_args(Ended) if counted[s])
        said = f"{ends}{marks[record.said]}" if ends else "without a result"
        if ends and (crashed or record.commit != commit):
            said = f"of before, at {record.commit[:12]} on {record.date}: {said}"
        if crashed:
            said = f"CRASHED on {record.last_failed}{';' if ends else ','} {said}"
        failed = any(counted[s] for s in BROKE)
        return not crashed, not failed, [NOT_SHOWN, GAVE_NOTHING, ""].index(record.said), f"{record.tool.stem}: {said}"

    return "\n".join(text for *_, text in sorted(map(line, held)))


def _recordings(root: Path) -> str:
    """Return a table of the recordings of each kind, with where the fetched ones are from."""
    parts = []
    held = settings(root)["recordings"]
    for kind, title in (("audio", "Sound"), ("video", "Video"), ("text", "Text")):
        made = GENERATED[kind]["conditions"] if kind in GENERATED else {}
        rows = [(f"`{name}`", what["about"], "made by senselab") for name, what in made.items()]
        for name, what in held.get(kind, {}).items():
            rows.append((f"`{name}`", what["about"], _source(root, what)))
        parts.append(f"### {title}\n\n{table(['Name', 'What it is', 'From'], rows)}")
    return "\n\n".join(["## The recordings", *parts])


def _source(root: Path, what: Mapping[str, Any]) -> str:
    if "manifest" not in what:
        return "written for this check"
    held = manifest(root, what["manifest"])
    return f"[{held.name}]({held.license.source}), {held.license.expression.removeprefix('LicenseRef-')}"


def _task(task: str, tools: Sequence[str]) -> str:
    return "\n\n".join([f'<a id="{anchor(task)}"></a>\n\n### [`{task}`](tasks/{task}.html)', *tools])


def _tool(root: Path, tool: ToolId) -> tuple[str, str]:
    """Return what became of one tool, and its part in `counts`."""
    name = f"**`{tool.backend}`**" + (f" with `{tool.model}`" if tool.model else "")
    if why := left_out(root, tool):
        return f"{name}: left out, as {why}.", "left out"
    try:
        record = read_record(root / RECORDS, tool)
    except DamagedRecord:
        return f"{name}: **its record cannot be read.**", "damaged"
    if record is None:
        return f"{name}: not run yet.", "not run"
    if not record.tried:
        at = f"with senselab {record.commit[:12]}"
        return f"{name}: **it crashed on {record.last_failed}, {at}, before it had a result.**", "crashed"
    lines = _ran(name, record, versions(root, tool))
    if said := note(root, tool):
        lines += f"\n- {said}"
    part = "made up" if record.kind == "made" else "run"
    return lines, {"": part, GAVE_NOTHING: "gave nothing", NOT_SHOWN: "not shown"}[record.said]


def _ran(name: str, record: Recorded, now: Versions) -> str:
    """Return the lines of a tool that ran: the recordings by what became of them, then what is particular."""
    ran = f"senselab {record.commit[:12]}, {record.date}"
    old = "" if record.versions == now else f" **{OUTDATED}**"
    if record.last_failed:
        old += f" **The last try, on {record.last_failed}, crashed; this is from before.**"
    where = "on the CPU" if record.device == "cpu" else f"on a GPU ({record.device})"
    shown = f" **{record.said}**" if record.said else ""
    lines = [f"{name}, {where}, {ran}.{shown}{old}\n"]
    if record.kind == "made":
        [tried] = record.tried
        return "\n".join([*lines, f"- tried on made-up values only, on no recording: {SAID[tried.status]}"])
    for status in get_args(Ended):
        if names := sorted(t.recording for t in record.tried if t.status == status):
            every = len(names) == len(record.tried) > 1
            said = f"every recording ({_names(names)})" if every else _names(names)
            lines.append(f"- {SAID[status]}: {said}")
            lines += _reasons([t for t in record.tried if t.status == status and t.status not in GAVE])
    for task in dict.fromkeys(t.without for t in record.tried if t.without):
        named = sorted(t.recording for t in record.tried if t.without == task)
        lines.append(f"- no input from [`{task}`](tasks/{task}.html): {_names(named)}")
    for part in dict.fromkeys(p for t in record.tried for p in t.missing):
        named = sorted(t.recording for t in record.tried if part in t.missing)
        lines.append(f"- ran, without any value of `{part}`: {_names(named)}")
    if differ := sorted(t.recording for t in record.tried if t.repeat == "differs"):
        lines.append(f"- a second run gave something else: {_names(differ)}")
    for kind in dict.fromkeys(f for t in record.tried for f in t.flags):
        named = sorted(t.recording for t in record.tried if kind in t.flags)
        lines.append(f"- an output to look at, for {kind.replace('_', ' ')}: {_names(named)}")
    lines += [f"- to look at over all recordings: {kind.replace('_', ' ')}" for kind in record.flags]
    if record.inputs:
        made = "; ".join(f"`{port}` from {_source_of(source)}" for port, source in record.inputs.items())
        lines.append(f"- made by another tool: {made}")
    return "\n".join(lines)


def _reasons(ended: Sequence[Tried]) -> list[str]:
    """Return a line per reason with its recordings. Reasons that differ in their numbers alone are one, the first."""
    alike: dict[str, list[Tried]] = {}
    for tried in ended:
        if tried.reason:
            alike.setdefault(re.sub(r"\d[\d.]*", "0", tried.reason), []).append(tried)
    return [f"  - `{_plain_text(held[0].reason)}`: {_names([t.recording for t in held])}" for held in alike.values()]


def _plain_text(reason: str) -> str:
    """Return `reason` on one line, cut to the length a print has, without the character that ends code in markdown."""
    return shortened(reason.replace("`", "'"))


def _source_of(source: str) -> str:
    task, _, model = source.partition(" with ")
    return f"[`{task}`](tasks/{task}.html)" + (f" with `{model}`" if model else "") if "." in task else source


def _names(names: Sequence[str]) -> str:
    return ", ".join(f"`{n}`" for n in names)
