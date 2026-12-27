"""The "Runs on" page: what became of each tool on each recording, from the committed records of the runs.

`scripts/record_robustness.py` makes the records; `scripts/data/robustness_records.yaml` says on what.
"""

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any, Literal, NamedTuple, Self

from pydantic import AfterValidator, Field, field_serializer, model_validator
from senselab_core.kernel._base import Frozen
from senselab_core.kernel.declare import REGISTRY, BackendSpec, Registry
from senselab_core.runtime.config import load_yaml
from senselab_core.runtime.envs import lock_file_sha
from senselab_core.runtime.fetch import DataManifest

from senselab._api.packaged import CATALOGUE, env_lock
from senselab.evaluation.conditions import SETTINGS as GENERATED
from senselab.evaluation.robustness import STATUSES, WORDS, Status
from senselab.reference._render import table

RECORDS = "docs_site/robustness_records"
"""The checkout directory of the records, one `<tool>.json` for each `ToolId`."""
SETTINGS = "scripts/data/robustness_records.yaml"
"""The checkout file saying what the tools are tried on and where their inputs come from."""
MANIFESTS = "benchmarks/manifests"
"""The checkout directory of the manifests of the recordings that are fetched."""

Kind = Literal["audio", "video", "text", "made"]
"""What a tool is tried on: sound files, video files, texts, or one set of small made-up values."""

_PRIVATE = re.compile(r"(?<![\w.:/])(?:~|/[\w.~-]+)/|\b[A-Za-z]:\\|[\w.+-]+@[\w-]+\.\w|\b\d{1,3}(?:\.\d{1,3}){3}\b")


def refuse_private(text: str) -> str:
    """Return `text`, which a public record holds.

    Raises:
        ValueError: it has a path from a root or a home directory, an e-mail or a network address.
    """
    if _PRIVATE.search(text):
        raise ValueError("a record holds no path, e-mail or network address")
    return text


Public = Annotated[str, AfterValidator(refuse_private)]
Shown = Annotated[Public, Field(pattern=r"^[\w .,()/@-]*$")]
"""Text the page shows, without a character that markdown or HTML reads."""


class ToolId(NamedTuple):
    """A task on one of its backends, with one of the models that run there, or None for a backend without one."""

    task: str
    backend: str
    model: str | None = None

    @property
    def stem(self) -> str:
        """The name of its record's file."""
        return "--".join([self.task, self.backend, *([self.model.replace("/", "-")] if self.model else [])])

    def declared(self, registry: Registry = REGISTRY) -> BackendSpec:
        """Return its backend's declaration."""
        return next(b for b in registry.backends(self.task) if b.name == self.backend)


def tool_ids(registry: Registry = REGISTRY) -> list[ToolId]:
    """Return every task on every backend with every model of the catalogue that runs there."""
    found = []
    for spec in registry.tasks():
        models = [m for m in CATALOGUE.entries if spec.name in m.tasks]
        for b in registry.backends(spec.name):
            here: list[str | None] = [m.id for m in models if not m.backends or b.name in m.backends]
            found += [ToolId(spec.name, b.name, model) for model in here or [None]]
    return found


class Versions(Frozen):
    """What a record is of: the tool, its versions and the recordings it was tried on."""

    task_version: Public
    backend_version: Public
    env_lock: Public
    model_revision: Public | None
    recordings: Public


class Tried(Frozen):
    """What became of a tool on one recording: `status` as in `CheckRow`, and the kinds of its flags.

    `reason` is of a generated recording or a made-up text only. With `status_only` nothing but the status is held.
    """

    recording: Shown
    status: Status
    generated: bool = False
    status_only: bool = False
    fault_type: Public | None = None
    reason: Public = ""
    repeat: Literal["same", "differs"] | None = None
    flags: tuple[Shown, ...] = ()

    @model_validator(mode="after")
    def _public(self) -> Self:
        if self.reason and not self.generated:
            raise ValueError("the reason on a recording of somebody is not in a record")
        if self.status_only and (self.fault_type or self.reason or self.repeat or self.flags):
            raise ValueError("a recording marked status_only has its status only")
        return self


class Recorded(Frozen):
    """The record of one tool: what became of it on each recording, or why it was `left_out`.

    `device` is the name of the GPU, or `cpu`. `inputs` says for each input that no recording gives which tool made it.
    `seconds` is the computing time of the first run over all recordings, `gpu_bytes` the most GPU memory held.
    """

    format: Literal["robustness-record@1.0"]
    task: Shown
    backend: Shown
    model: Shown | None
    versions: Versions
    commit: Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]
    date: Annotated[str, Field(pattern=r"^\d{4}-\d{2}-\d{2}$")]
    kind: Kind
    left_out: Shown | None = None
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
    def _one_or_the_other(self) -> Self:
        if bool(self.left_out) == bool(self.tried):
            raise ValueError("a record says what a tool was tried on, or why it was left out")
        return self

    @property
    def tool(self) -> ToolId:
        """Whose record it is."""
        return ToolId(self.task, self.backend, self.model)


def settings(root: Path) -> dict[str, Any]:
    """Return `SETTINGS` of the checkout at `root`, a recording with `members` as one for each of them."""
    held = load_yaml(root / SETTINGS, "robustness records")
    for kind, recordings in held["recordings"].items():
        held["recordings"][kind] = {
            name if number is None else f"{name}_{number + 1}": {**what, "member": number}
            for name, what in recordings.items()
            for number in ([None] if what.get("members") is None else range(what["members"]))
        }
    return held


def manifest(root: Path, name: str) -> DataManifest:
    """Return the manifest `name` of the checkout at `root`."""
    return DataManifest.model_validate(load_yaml(root / MANIFESTS / f"{name}.yaml", name))


def recordings_digest(root: Path, kind: Kind) -> str:
    """Return a digest of the recordings, texts or values tools of `kind` are tried on."""
    fetched = settings(root)["recordings"].get(kind, {})
    held: dict[str, Any] = {
        "generated": {k: GENERATED.get(k) for k in (kind, "voice")} if kind in GENERATED else None,
        "fetched": {
            name: (_sha256(root, what), what["member"]) if "manifest" in what else (what["text"], what.get("times"))
            for name, what in fetched.items()
        },
    }
    return hashlib.sha256(json.dumps(held, sort_keys=True).encode()).hexdigest()


def _sha256(root: Path, what: Mapping[str, Any]) -> str:
    return next(f.sha256 for f in manifest(root, what["manifest"]).files if f.path == what["file"])


def versions(root: Path, tool: ToolId, kind: Kind) -> Versions:
    """Return what a record of `tool` made now would be of."""
    spec = next(s for s in REGISTRY.tasks() if s.name == tool.task)
    backend = tool.declared()
    entry = next((m for m in CATALOGUE.entries if m.id == tool.model), None)
    return Versions(
        task_version=spec.version,
        backend_version=backend.version,
        env_lock=lock_file_sha(env_lock(backend)),
        model_revision=None if entry is None else entry.revision,
        recordings=recordings_digest(root, kind),
    )


def load_records(root: Path) -> dict[ToolId, Recorded]:
    """Return the committed records by tool.

    Raises:
        ValueError: a file is no record, or not named after its tool.
    """
    found = {}
    for path in sorted((root / RECORDS).glob("*.json")):
        record = Recorded.model_validate_json(path.read_bytes())
        if path.stem != record.tool.stem:
            raise ValueError(f"{path.name} is the record of {record.tool.stem}")
        found[record.tool] = record
    return found


def anchor(task: str) -> str:
    """Return the id of a task's section on the page."""
    return "runs-" + re.sub(r"[^a-z0-9]+", "-", task.lower())


def runs_on(root: Path) -> str:
    """Return the tables of the page: the recordings, then for each task its tools and what became of each."""
    records = load_records(root)
    by_task: dict[str, list[ToolId]] = {}
    for tool in tool_ids():
        by_task.setdefault(tool.task, []).append(tool)
    sections = [_task(root, task, tools, records) for task, tools in by_task.items()]
    return "\n\n".join([_recordings(root, records), "## The tools", *sections])


def _recordings(root: Path, records: Mapping[ToolId, Recorded]) -> str:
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


def _task(root: Path, task: str, tools: Sequence[ToolId], records: Mapping[ToolId, Recorded]) -> str:
    parts = [f'<a id="{anchor(task)}"></a>\n\n### [`{task}`](tasks/{task}.html)']
    parts += [_tool(root, tool, records.get(tool)) for tool in tools]
    return "\n\n".join(parts)


def _tool(root: Path, tool: ToolId, record: Recorded | None) -> str:
    """Return what became of one tool: a line per status with the recordings by name, then what ran."""
    name = f"**`{tool.backend}`**" + (f" with `{tool.model}`" if tool.model else "")
    if record is None:
        return f"{name}: not run yet."
    ran = f"senselab {record.commit[:12]}, {record.date}"
    older = record.versions != versions(root, tool, record.kind)
    note = " **Run at an older version of the tool or of the recordings.**" if older else ""
    if record.left_out:
        return f"{name}: left out, as {record.left_out} ({ran}).{note}"
    where = "on the CPU" if record.device == "cpu" else f"on a GPU ({record.device})"
    lines = [f"{name}, {where}, {ran}.{note}\n"]
    for status in STATUSES:
        if names := sorted(t.recording for t in record.tried if t.status == status):
            every = len(names) == len(record.tried) > 1
            said = f"every recording ({_names(names)})" if every else _names(names)
            lines.append(f"- {WORDS[status][0]}: {said}")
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


def _source_of(source: str) -> str:
    task, _, model = source.partition(" with ")
    return f"[`{task}`](tasks/{task}.html)" + (f" with `{model}`" if model else "") if "." in task else source


def _names(names: Sequence[str]) -> str:
    return ", ".join(f"`{n}`" for n in names)
