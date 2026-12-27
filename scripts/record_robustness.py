"""Try every tool on every recording and record what became of each: the records of the docs' "Runs on" page.

A tool is a task on one backend with one model, with the params of the task's example. Each runs in a process of its own
through `senselab.evaluation.check_robustness`, on the generated recordings and on those of
``scripts/data/robustness_records.yaml``, and leaves ``docs_site/robustness_records/<tool>.json``. An input no recording
gives is made by another tool, once for all that need it. A tool that has a record of this commit is skipped, so
the same command goes on where a run was stopped.

Usage::

    uv run python scripts/record_robustness.py --work DIR --fetch            # download the recordings, about 200 MB
    uv run python scripts/record_robustness.py --work DIR --produce          # make the inputs other tools make
    uv run python scripts/record_robustness.py --work DIR [--task T] [--backend B] [--model M] [--device cpu|cuda]
    uv run python scripts/record_robustness.py --list [the same filters]     # the tools, one per line

``--work`` holds the recordings, the outputs and the full results; those of the recordings marked ``status_only`` stay
there. Tools that can use a GPU are recorded on one. ``--profile`` gives the execution profile to run on.
"""

import argparse
import datetime
import functools
import getpass
import json
import operator
import os
import platform
import signal
import subprocess
import sys
import tarfile
import time
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, cast

from senselab_core.kernel.absent import Absent
from senselab_core.kernel.dataset import Record
from senselab_core.kernel.declare import REGISTRY, TaskSpec
from senselab_core.runtime.catalogue import CatalogueEntry
from senselab_core.runtime.datasets import RecordSet, from_records
from senselab_core.runtime.fetch import fetch
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.contracts import contract_items

from senselab._api.call import ConfiguredTask, callable_names
from senselab._api.facade import use
from senselab._api.packaged import CATALOGUE
from senselab.evaluation import CheckSettings, Condition, Tool, check_robustness, conditions
from senselab.evaluation.conditions import recordings_of
from senselab.evaluation.outputs import kernel_values
from senselab.evaluation.robustness import RobustnessCheck, _session
from senselab.evaluation.tools import Reading, prepare
from senselab.reference import _robustness as records
from senselab.reference._catalog import task_entry
from senselab.reference._robustness import Kind, Recorded, ToolId, Tried
from senselab.reference._site import git

import senselab

ROOT = Path(__file__).resolve().parents[1]
RECORDING, MADE = "recording", "made"
"""The sources of an input that are no producer (``ports`` of the settings)."""
MADE_UP = "made-up values"


@cache
def _settings() -> dict[str, Any]:
    return records.settings(ROOT)


@cache
def _spec(task: str) -> TaskSpec:
    return next(s for s in REGISTRY.tasks() if s.name == task)


@cache
def _example(task: str) -> dict[str, Any]:
    return cast(dict[str, Any], task_entry(task, REGISTRY, None)["example"]["call"])


def _made_with(name: str) -> ToolId:
    """Return the tool of the producer `name`, on whichever backend a run chooses."""
    held = _settings()["producers"][name]
    return ToolId(held["task"], "", held.get("model"))


def _entry(tool: ToolId) -> CatalogueEntry | None:
    """Return the entry of the model of `tool`, or of the example of its task; None for a task without one."""
    wanted = tool.model or _example(tool.task)["model"]
    return next((m for m in CATALOGUE.entries if wanted and m.id == wanted.partition("@")[0]), None)


def configured(tool: ToolId) -> ConfiguredTask:
    """Return the task of `tool` with its model and the params of the task's example."""
    found, entry = operator.attrgetter(callable_names(_spec(tool.task))[0])(senselab), _entry(tool)
    model = None if entry is None else f"{entry.id}@{entry.revision}"
    return cast(ConfiguredTask, found.from_mapping(model=model, params=_example(tool.task)["params"]))


def _types(tool: ToolId) -> Mapping[str, str]:
    """Return the type of each input of `tool`, as its backend reads it."""
    spec = _spec(tool.task)
    return tool.declared().inputs_for(spec) if tool.backend else spec.inputs


def sources(tool: ToolId, given: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return the source of each input of `tool`: `RECORDING`, `MADE` or the name of a producer.

    Raises:
        KeyError: neither the input nor its type has one in the settings.
    """
    held, given = _settings(), given or {}
    return {
        port: given.get(port) or held["ports"].get(f"{tool.task}.{port}") or held["types"][kind]
        for port, kind in _types(tool).items()
    }


def _producer_sources(name: str) -> dict[str, str]:
    return sources(_made_with(name), _settings()["producers"][name].get("inputs"))


def needed(tool: ToolId) -> list[str]:
    """Return the producers `tool` needs, each after those it needs itself."""
    found: list[str] = []

    def add(given: Iterable[str]) -> None:
        for name in given:
            if name not in (RECORDING, MADE, *found):
                add(_producer_sources(name).values())
                found.append(name)

    add(sources(tool).values())
    return found


def kind_of(tool: ToolId) -> Kind:
    """Return what `tool` is tried on: the kind of the recording that it or one of its producers reads."""
    if MADE in sources(tool).values():
        return "made"
    read = [(tool, sources(tool))] + [(_made_with(name), _producer_sources(name)) for name in needed(tool)]
    types = {_types(t)[port] for t, held in read for port, source in held.items() if source == RECORDING}
    return "video" if "Video" in types else "text" if "Text" in types else "audio"


def says_who_speaks(tool: ToolId) -> bool:
    """Whether `tool`, or one that makes an input of it, tells speakers apart or describes one."""
    held = _settings()
    for name in [tool.task, *(_made_with(p).task for p in needed(tool))]:
        types = {*_spec(name).inputs.values(), *_spec(name).outputs.values()}
        if name in held["speaker_tasks"] or any(s in t for s in held["speaker_types"] for t in types):
            return True
    return False


def recordings_for(tool: ToolId) -> dict[str, dict[str, Any]]:
    """Return the recordings of the settings `tool` may be tried on, by name."""
    held = _settings()["recordings"].get(kind_of(tool), {})
    apart = says_who_speaks(tool)
    return {name: what for name, what in held.items() if not (apart and what.get("not_for_speakers"))}


def left_out(tool: ToolId, accepted: Callable[[str], bool]) -> str | None:
    """Return why `tool` is not run, None when it is: the license of its model, or of one that makes an input.

    `accepted` says whether the account that runs this has accepted the terms of a gated model.
    """
    for used in [tool, *map(_made_with, needed(tool))]:
        entry = _entry(used)
        whose = "" if used is tool else f"one of its inputs is made by {used.task}, and "
        if entry is None:
            continue
        if any(x in entry.license.expression for x in _settings()["unstated_licenses"]):
            return f"{whose}the authors of {entry.id} state no license for it"
        if entry.license.gated and not accepted(entry.id):
            return f"{whose}the terms of {entry.id} were not accepted for this run"
    return None


@cache
def terms_accepted(model: str) -> bool:
    """Whether the token in use may read the files of a gated model."""
    from huggingface_hub import auth_check  # noqa: PLC0415 - reached for gated models only
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError  # noqa: PLC0415

    try:
        auth_check(model)
    except (GatedRepoError, RepositoryNotFoundError):
        return False
    return True


def fetched(name: str, what: Mapping[str, Any], work: Path, directory: Path) -> Path:
    """Return the file of a recording of the settings, one of an archive written to `directory`."""
    path = fetch(records.manifest(ROOT, what["manifest"]), cache_root=work / "recordings")[what["file"]]
    if what.get("member") is None:
        return path
    with tarfile.open(path) as archive:
        sounds = (m for m in archive if m.isfile() and m.name.endswith((".flac", ".wav")))
        member = next(m for n, m in enumerate(sounds) if n == what["member"])
        content = cast(Any, archive.extractfile(member)).read()
    target = directory / f"{name}{Path(member.name).suffix}"
    target.write_bytes(content)
    return target


@dataclass(frozen=True)
class Recordings:
    """What a tool is tried on: the records by their id, and why some could not be made."""

    given: Mapping[str, Record]
    unmade: Mapping[str, str]
    generated: Collection[str]


def recordings(tool: ToolId, work: Path, directory: Path) -> Recordings:
    """Return the recordings of `tool`, their files made in `directory` or fetched to `work`."""
    kind, held = kind_of(tool), recordings_for(tool)
    if kind == "made":
        [item] = contract_items(_spec(tool.task), ids=("made_up",))
        return Recordings({"made_up": next(iter(from_records([item]).records()))}, {}, {"made_up"})
    if kind == "text":
        rows = [{"id": name, "inputs": {RECORDING: what["text"] * what.get("times", 1)}} for name, what in held.items()]
        return Recordings({r.id: r for r in from_records(rows).records()}, {}, set(held))
    made = conditions(kind)
    asked = [
        *made,
        *(
            Condition(name, what["about"], kind, functools.partial(fetched, name, what, work), what.get("duration_s"))
            for name, what in held.items()
        ),
    ]
    dataset, unmade = recordings_of(asked, directory)
    given = {}
    for record in dataset.records():
        given[record.id] = record.model_copy(update={"inputs": {RECORDING: record.inputs[kind]}})
    return Recordings(given, {name: fault.type for name, fault in unmade.items()}, {c.name for c in made})


def _bound(
    record: Record, ports: Mapping[str, str], types: Mapping[str, str], made: Mapping[str, Mapping[str, object]]
) -> Record | None:
    """Return `record` with a value for each of `ports`, None when a producer gave none for it."""
    values: dict[str, object] = {}
    for port, source in ports.items():
        if source == RECORDING:
            continue
        value = made[source].get(record.id)
        if value is None or isinstance(value, Absent):
            return None
        values[port] = [value] if types[port].startswith("list[") and not isinstance(value, list) else value
    [found] = from_records([{"id": record.id, "inputs": values, "sidecar": record.sidecar}]).records()
    read = {port: record.inputs[RECORDING] for port, source in ports.items() if source == RECORDING}
    return found.model_copy(update={"inputs": {**found.inputs, **read}})


def produced(names: Sequence[str], given: Mapping[str, Record], work: Path) -> dict[str, dict[str, object]]:
    """Return the output of each producer of `names` by recording, computed once for all runs that share `work`."""
    made: dict[str, dict[str, object]] = {}
    settings = CheckSettings()
    for name in names:
        held = _settings()["producers"][name]
        maker = _made_with(name)
        ports, types = _producer_sources(name), _types(maker)
        wanted = [given[held["of"]]] if held.get("of") in given else [] if "of" in held else list(given.values())
        rows = [r for record in wanted if (r := _bound(record, ports, types, made)) is not None]
        made[name] = {}
        if not rows:
            continue
        reading = Reading(
            tuple(rows),
            RecordSet(rows),
            {},
            None,
            lambda _: True,
            kernel_values,
            every_port=True,
            time_limit_s=settings.time_limit_s,
            end_after=settings.end_after,
            session=_session(settings, work / "producers" / "results"),
            run_root=work / "producers" / "runs",
        )
        answers = prepare(name, Tool(configured(maker)), reading)()[1]
        found = {i: cast(Mapping[str, object], a.value)[held["output"]] for i, a in answers.items() if a.none is None}
        made[name] = dict.fromkeys(given, found.get(held["of"])) if "of" in held else found
    return made


def check(tool: ToolId, work: Path, settings: CheckSettings | None = None) -> tuple[RobustnessCheck, Recordings]:
    """Run `tool` on its recordings, and return what became of it and what it was tried on."""
    directory = work / "checks" / tool.stem
    directory.mkdir(parents=True, exist_ok=True)
    tried = recordings(tool, work, directory)
    ports, types = sources(tool), _types(tool)
    if MADE in ports.values():
        rows = list(tried.given.values())
    else:
        made = produced(needed(tool), tried.given, work)
        rows = [r for record in tried.given.values() if (r := _bound(record, ports, types, made)) is not None]
    how = Tool(configured(tool), stack=tool.declared().stack, bind={port: port for port in ports})
    found = check_robustness({tool.stem: how}, RecordSet(rows), settings, directory)
    [row] = found.tools
    if row.backend is not None and row.backend.partition("@")[0] != tool.backend:
        raise RuntimeError(f"{tool.stem} ran on backend {row.backend}")
    (directory / "check.json").write_text(json.dumps(found.to_dict(), indent=2), encoding="utf-8")
    return found, tried


def record(tool: ToolId, found: RobustnessCheck, tried: Recordings, device: str) -> Recorded:
    """Return the record of `tool`: what of its check may leave the machine it ran on."""
    held = recordings_for(tool)
    items = {i.recording: i for i in found.items}
    rows = []
    for name in [*tried.given, *tried.unmade]:
        item, generated = items.get(name), name in tried.generated
        only = bool(held.get(name, {}).get("status_only"))
        if item is None:
            why = "its file could not be made" if name in tried.unmade else "no tool gave the input it needs"
            row = Tried(recording=name, status="not_run", reason=why if generated else "", generated=generated)
        elif only:
            row = Tried(recording=name, status=item.status)
        else:
            row = Tried(
                recording=name,
                status=item.status,
                generated=generated,
                fault_type=item.fault_type,
                reason=_public(item.reason) if generated else "",
                repeat=item.repeat,
                flags=tuple(sorted({f.kind for f in found.flags if f.recording == name})),
            )
        rows.append(row.model_copy(update={"status_only": only}))
    [ran] = found.tools
    return replaced(
        blank(tool),
        device=device if ran.device_peak_bytes else "cpu",
        inputs=_made_by(tool),
        seconds=None if ran.compute_s is None else round(ran.compute_s, 1),
        gpu_bytes=ran.device_peak_bytes,
        flags=tuple(sorted({f.kind for f in found.flags if f.recording is None})),
        tried=tuple(rows),
    )


def replaced(given: Mapping[str, Any], **changes: object) -> Recorded:
    """Return the record `given` with `changes`, checked."""
    return Recorded.model_validate({**given, **changes})


def blank(tool: ToolId) -> dict[str, Any]:
    """Return what a record of `tool` says before it is run."""
    kind = kind_of(tool)
    return {
        "format": "robustness-record@1.0",
        **tool._asdict(),
        "versions": records.versions(ROOT, tool, kind),
        "commit": git(ROOT, "rev-parse", "HEAD"),
        "date": datetime.datetime.now(datetime.UTC).date().isoformat(),
        "kind": kind,
    }


def _made_by(tool: ToolId) -> dict[str, str]:
    """Return which tool makes each input of `tool` that no recording gives."""
    said = {}
    for port, source in sources(tool).items():
        if source == MADE:
            said[port] = MADE_UP
        elif source != RECORDING:
            maker = _made_with(source)
            entry = _entry(maker)
            said[port] = maker.task + (f" with {entry.id}" if entry else "")
    return said


def _public(reason: str) -> str:
    """Return `reason`, or nothing when it names a path, this machine or its user."""
    if any(name and name in reason for name in (platform.node().partition(".")[0], getpass.getuser())):
        return ""
    try:
        return records.refuse_private(" ".join(reason.split()))
    except ValueError:
        return ""


def gpu_name() -> str | None:
    """Return the name of this host's first GPU, None without one."""
    try:
        said = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return said.stdout.splitlines()[0].strip() if said.stdout.strip() else None


def used_hours(ledger: Path) -> float:
    """Return the hours all runs that share `ledger` have used."""
    return sum(float(p.read_text("utf-8") or 0) for p in ledger.glob("*.seconds")) / 3600


def bounded(
    command: Sequence[str], ledger: Path, hours: float, heartbeat_s: float, clock: Callable[[], float] = time.monotonic
) -> int | None:
    """Run `command` and return its exit code, or None when the `hours` of `ledger` ended it or left it no time.

    The time it uses is noted in a file of its own in `ledger` every `heartbeat_s` seconds, so that runs on other
    machines count it too.
    """
    ledger.mkdir(parents=True, exist_ok=True)
    if used_hours(ledger) >= hours:
        return None
    began = clock()
    child = subprocess.Popen(command, start_new_session=True)
    note = ledger / f"{datetime.datetime.now(datetime.UTC):%Y%m%dT%H%M%S%f}-{child.pid}.seconds"
    try:
        while True:
            try:
                return child.wait(heartbeat_s)
            except subprocess.TimeoutExpired:
                _note(note, clock() - began)
                if used_hours(ledger) >= hours:
                    return None
    finally:
        _note(note, clock() - began)
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()


def _note(path: Path, seconds: float) -> None:
    part = path.with_suffix(".part")
    part.write_text(f"{seconds:.1f}", encoding="utf-8")
    part.replace(path)


def is_done(tool: ToolId, out: Path) -> bool:
    """Whether `out` has a record of `tool` made at this commit on what it would be tried on now."""
    path = out / f"{tool.stem}.json"
    if not path.is_file():
        return False
    held = Recorded.model_validate_json(path.read_bytes())
    return held.commit == git(ROOT, "rev-parse", "HEAD") and held.versions == blank(tool)["versions"]


def chosen(args: argparse.Namespace) -> list[ToolId]:
    """Return the tools the filters of the command leave."""
    found = [
        t
        for t in records.tool_ids()
        if args.task in (None, t.task) and args.backend in (None, t.backend) and args.model in (None, t.model)
    ]
    return [t for t in found if args.device in (None, "cuda" if _on_gpu(t) else "cpu")]


def _on_gpu(tool: ToolId) -> bool:
    return "cuda" in tool.declared().devices


def _write(made: Recorded, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(made.model_dump(mode="json", exclude_defaults=True), indent=4)
    (out / f"{made.tool.stem}.json").write_text(text + "\n", encoding="utf-8")


def _one(tool: ToolId, args: argparse.Namespace) -> None:
    """Run and record `tool` in this process."""
    if why := left_out(tool, terms_accepted):
        _write(replaced(blank(tool), left_out=why), args.out)
        return
    with use(execution=args.profile and ExecutionProfile.load(args.profile)):
        found, tried = check(tool, args.work.resolve())
    _write(record(tool, found, tried, gpu_name() or "cpu"), args.out)


def _all_producers(work: Path) -> Iterator[str]:
    """Make the inputs of every tool that may run, yielding its name when they are made."""
    for tool in records.tool_ids():
        if needed(tool) and left_out(tool, terms_accepted) is None:
            directory = work / "checks" / f"producers-{kind_of(tool)}"
            directory.mkdir(parents=True, exist_ok=True)
            produced(needed(tool), recordings(tool, work, directory).given, work)
            yield tool.stem


def _dirty(out: Path) -> bool:
    kept = [f":!{out.relative_to(ROOT)}"] if out.is_relative_to(ROOT) else []
    return bool(git(ROOT, "status", "--porcelain", "--", ".", *kept))


def main(argv: list[str] | None = None) -> int:
    """Record the chosen tools; return 1 when one could not be recorded, 3 when the GPU hours are used up."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--task")
    parser.add_argument("--backend")
    parser.add_argument("--model")
    parser.add_argument("--device", choices=("cpu", "cuda"), help="the tools that run on the CPU alone, or the others")
    parser.add_argument("--work", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / records.RECORDS)
    parser.add_argument("--profile", help="the name or the file of an execution profile")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--produce", action="store_true")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    given = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(given)
    args.out = args.out.resolve()
    tools = chosen(args)
    if args.list:
        print("\n".join(t.stem for t in tools))
        return 0
    if args.work is None:
        parser.error("--work is required")
    if args.fetch:
        for name in {
            w["manifest"] for held in _settings()["recordings"].values() for w in held.values() if "manifest" in w
        }:
            fetch(records.manifest(ROOT, name), cache_root=args.work / "recordings")
        return 0
    if args.child:
        if args.produce:
            with use(execution=args.profile and ExecutionProfile.load(args.profile)):
                for made in _all_producers(args.work.resolve()):
                    print(f"made the inputs of {made}", flush=True)
            return 0
        [tool] = tools
        _one(tool, args)
        return 0
    if why := _refusal(tools, args):
        print(f"refused: {why}", file=sys.stderr)
        return 1
    return _run_all(tools, args)


def _refusal(tools: Sequence[ToolId], args: argparse.Namespace) -> str | None:
    """Return why this checkout or this machine cannot record `tools`, None when it can."""
    if gpu_name() is None and not args.produce and (needs := [t.stem for t in tools if _on_gpu(t)]):
        return f"this machine has no GPU, on which {needs[0]} is recorded; see --device"
    if _dirty(args.out):
        return "a record must come from a checkout without local modifications"
    return None


def _run_all(tools: Sequence[ToolId], args: argparse.Namespace) -> int:
    """Run each tool in a process of its own, those on a GPU host within the GPU hours."""
    held, on_gpu, failed = _settings(), gpu_name() is not None, []
    base = [sys.executable, __file__, "--child", "--work", str(args.work), "--out", str(args.out)]
    base += ["--profile", args.profile] if args.profile else []
    if args.produce:
        jobs = {"the producers": [*base, "--produce"]}
    else:
        jobs = {}
        for tool in tools:
            if is_done(tool, args.out):
                print(f"{tool.stem}: has a record of this commit")
                continue
            model = ["--model", tool.model] if tool.model else []
            jobs[tool.stem] = [*base, "--task", tool.task, "--backend", tool.backend, *model]
    hours = held["gpu_hours"] if on_gpu else float("inf")
    ledger = args.work / ("gpu-hours" if on_gpu else "cpu-hours")
    for name, command in jobs.items():
        code = bounded(command, ledger, hours, held["heartbeat_s"])
        if code is None:
            print(f"{name}: stopped, as the {hours:g} GPU hours are used up", file=sys.stderr)
            return 3
        print(f"{name}: {'done' if code == 0 else f'exit {code}'}", flush=True)
        failed += [name] if code else []
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
