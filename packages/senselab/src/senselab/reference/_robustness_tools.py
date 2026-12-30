"""What each tool of the "Runs on" page is tried on, and where its inputs come from.

`SETTINGS` says it for `scripts/record_robustness.py`, which runs the tools, and for the page, which says whether a
record is of what would be tried now.
"""

import hashlib
import json
from collections.abc import Callable, Iterable, Mapping
from functools import cache
from pathlib import Path
from typing import Any, Literal, NamedTuple, cast

from senselab_core.kernel.declare import REGISTRY, BackendSpec, TaskSpec
from senselab_core.runtime.catalogue import CatalogueEntry
from senselab_core.runtime.config import load_yaml
from senselab_core.runtime.envs import lock_file_sha
from senselab_core.runtime.fetch import DataManifest

from senselab._api.packaged import CATALOGUE, env_lock, packaged_registry
from senselab.evaluation.conditions import SETTINGS as GENERATED
from senselab.reference._catalog import task_entry

SETTINGS = "scripts/data/robustness_records.yaml"
"""The checkout file saying what the tools are tried on and where their inputs come from."""
MANIFESTS = "benchmarks/manifests"
"""The checkout directory of the manifests of the recordings that are fetched."""

Kind = Literal["audio", "video", "text", "made"]
"""What a tool is tried on: sound files, video files, texts, or one set of small made-up values."""
RECORDING, MADE = "recording", "made"
"""The sources of an input that are no producer (`ports` of the settings)."""


class ToolId(NamedTuple):
    """A task on one of its backends, with one of the models that run there, or None for a backend without one."""

    task: str
    backend: str
    model: str | None = None

    @property
    def stem(self) -> str:
        """The name of its record's file; a model at an address is named by its file."""
        model = self.model or ""
        named = model.rsplit("/", 1)[-1] if "://" in model else model.replace("/", "-")
        return "--".join([self.task, self.backend, *([named] if named else [])])

    def declared(self) -> BackendSpec:
        """Return its backend's declaration."""
        return next(b for b in REGISTRY.backends(self.task) if b.name == self.backend)


def tool_ids() -> list[ToolId]:
    """Return every packaged task on every backend with every model of the catalogue that runs there."""
    registry, found = packaged_registry(), []
    for spec in registry.tasks():
        models = [m for m in CATALOGUE.entries if spec.name in m.tasks]
        for b in registry.backends(spec.name):
            here: list[str | None] = [m.id for m in models if not m.backends or b.name in m.backends]
            found += [ToolId(spec.name, b.name, model) for model in here or [None]]
    return found


@cache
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


@cache
def spec(task: str) -> TaskSpec:
    """Return the declaration of `task`."""
    return next(s for s in REGISTRY.tasks() if s.name == task)


@cache
def example(task: str) -> dict[str, Any]:
    """Return the call of the example of `task`."""
    return cast(dict[str, Any], task_entry(task, REGISTRY, None)["example"]["call"])


def params_of(root: Path, tool: ToolId) -> dict[str, Any]:
    """Return the params `tool` is run with: those of the task's example, but for a backend with its own."""
    own = settings(root)["params"].get(tool.task, {}).get(tool.backend, {})
    return {**example(tool.task)["params"], **own}


def note(root: Path, tool: ToolId) -> str | None:
    """Return what the page says of how `tool` was tried, where that is not as the others."""
    held: Mapping[str, str] = settings(root)["notes"]
    return held.get(tool.stem) or held.get(tool.task)


def entry(tool: ToolId) -> CatalogueEntry | None:
    """Return the entry of the model of `tool`, or of the example of its task; None for a task without one."""
    wanted = tool.model or example(tool.task)["model"]
    return next((m for m in CATALOGUE.entries if wanted and m.id == wanted.partition("@")[0]), None)


def models(root: Path, tool: ToolId) -> list[CatalogueEntry]:
    """Return the entries of every model `tool` loads: its own, and those its backends load beside it."""
    own, params = entry(tool), spec(tool.task).params.model_validate(params_of(root, tool))
    runs = [b for b in REGISTRY.backends(tool.task) if tool.backend in ("", b.name)]
    runs = [b for b in runs if own is None or not own.backends or b.name in own.backends]
    refs = {c.model for b in runs for c in b.companions_for(params)}
    beside = [m for m in CATALOGUE.entries if any((m.id, m.revision) == (r.id, r.ref) for r in refs)]
    return ([own] if own else []) + beside


def types_of(tool: ToolId) -> Mapping[str, str]:
    """Return the type of each input of `tool`, as its backend reads it."""
    return tool.declared().inputs_for(spec(tool.task)) if tool.backend else spec(tool.task).inputs


def maker(root: Path, producer: str) -> ToolId:
    """Return the tool of the producer `producer`, on whichever backend a run chooses if the settings name none."""
    held = settings(root)["producers"][producer]
    return ToolId(held["task"], held.get("backend", ""), held.get("model"))


def sources(root: Path, tool: ToolId, given: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return the source of each input of `tool`: `RECORDING`, `MADE` or the name of a producer.

    Raises:
        KeyError: neither the input nor its type has one in the settings.
    """
    held = settings(root)
    named = {port: held["ports"].get(f"{tool.task}.{port}") for port in types_of(tool)}
    own = {port: held["ports"].get(f"{tool.task}--{tool.backend}.{port}") for port in named}
    return {
        port: (given or {}).get(port) or own[port] or named[port] or held["types"][kind]
        for port, kind in types_of(tool).items()
    }


def parts(source: str) -> list[str]:
    """Return what `source` names: one source, or the producers whose values make a list, joined by ` + `."""
    return source.split(" + ")


def producer_sources(root: Path, producer: str) -> dict[str, str]:
    """Return the source of each input of the tool of `producer`."""
    return sources(root, maker(root, producer), settings(root)["producers"][producer].get("inputs"))


def needed(root: Path, tool: ToolId) -> list[str]:
    """Return the producers `tool` needs, each after those it needs itself."""
    found: list[str] = []

    def add(given: Iterable[str]) -> None:
        for name in given:
            if name not in (RECORDING, MADE, *found):
                add(producer_sources(root, name).values())
                found.append(name)

    add(part for source in sources(root, tool).values() for part in parts(source))
    return found


def kind_of(root: Path, tool: ToolId) -> Kind:
    """Return what `tool` is tried on: the kind of the recording that it or one of its producers reads."""
    if MADE in sources(root, tool).values():
        return "made"
    read = [(tool, sources(root, tool))]
    read += [(maker(root, name), producer_sources(root, name)) for name in needed(root, tool)]
    types = {types_of(t)[port] for t, held in read for port, source in held.items() if source == RECORDING}
    return "video" if "Video" in types else "text" if types & {"Text", "list[Text]"} else "audio"


def recordings_for(root: Path, tool: ToolId) -> dict[str, dict[str, Any]]:
    """Return the recordings of the settings `tool` may be tried on, by name.

    One of a child is only for a task the settings name, with inputs that only such tasks make.
    """
    held = settings(root)
    tasks = {tool.task, *(maker(root, name).task for name in needed(root, tool))}
    allowed = tasks <= set(held["for_children"])
    given = held["recordings"].get(kind_of(root, tool), {})
    return {name: what for name, what in given.items() if allowed or not what.get("child")}


def left_out(root: Path, tool: ToolId) -> str | None:
    """Return why `tool` is tried on nothing, None when it is: a model without a license, or the settings."""
    if tool.task in (reasons := settings(root)["not_tried"]):
        return str(reasons[tool.task])
    for used in [tool, *(maker(root, name) for name in needed(root, tool))]:
        for held in models(root, used):
            if any(x in held.license.expression for x in settings(root)["unstated_licenses"]):
                whose = "" if used is tool else f"one of its inputs is made by {used.task}, and "
                return f"{whose}the authors of {held.id} state no license for it"
    return None


def gated(root: Path, tool: ToolId, accepted: Callable[[str], bool]) -> str | None:
    """Return the model whose terms the account that runs `tool` must accept first, None when there is none."""
    for used in [tool, *(maker(root, name) for name in needed(root, tool))]:
        for held in models(root, used):
            if held.license.gated and not accepted(held.id):
                return held.id
    return None


def _digest(held: object) -> str:
    return hashlib.sha256(json.dumps(held, sort_keys=True).encode()).hexdigest()


def recordings_digest(root: Path, tool: ToolId) -> str:
    """Return a digest of the recordings, texts or values `tool` is tried on."""
    kind = kind_of(root, tool)
    return _digest(
        {
            "generated": {k: GENERATED.get(k) for k in (kind, "voice")} if kind in GENERATED else None,
            "fetched": {
                name: (_sha256(root, what), what["member"]) if "manifest" in what else (what["text"], what.get("times"))
                for name, what in recordings_for(root, tool).items()
            },
        }
    )


def _sha256(root: Path, what: Mapping[str, Any]) -> str:
    return next(f.sha256 for f in manifest(root, what["manifest"]).files if f.path == what["file"])


def _version(root: Path, tool: ToolId) -> dict[str, Any]:
    """Return the versions of the task, the backends and the models `tool` runs on."""
    backends = [b for b in REGISTRY.backends(tool.task) if tool.backend in ("", b.name)]
    return {
        "task": spec(tool.task).version,
        "backends": {b.name: (b.version, lock_file_sha(env_lock(b))) for b in backends},
        "models": [(m.id, m.revision) for m in models(root, tool)],
    }


def setting_digest(root: Path, tool: ToolId) -> str:
    """Return a digest of how `tool` is run: its params, the check's settings, and the tools that make its inputs."""
    made = {
        name: (settings(root)["producers"][name], params_of(root, by), _version(root, by))
        for name in needed(root, tool)
        for by in [maker(root, name)]
    }
    checked = {k: v for k, v in GENERATED.items() if k not in ("audio", "video", "voice")}
    own = [(m.id, m.revision) for m in models(root, tool)]
    return _digest([own, params_of(root, tool), sources(root, tool), made, checked])
