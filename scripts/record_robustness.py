"""Try every tool on every recording and record what became of each: the records of the docs' "Runs on" page.

A tool is a task on one backend with one model, with the params of the task's example. Each runs in a process of its own
through `senselab.evaluation.check_robustness`, on the generated recordings and on those of
``scripts/data/robustness_records.yaml``, and leaves ``docs_site/robustness_records/<tool>.json``. An input no recording
gives is made by another tool, once for all runs that share ``--work``. A tool that has a record of this commit is
skipped, so the same command goes on where a run was stopped. One that was not tried, as this machine, a license or a
tool that makes an input kept it from that, leaves no record and exits with an error; what it gave for the other
recordings stays in ``--work``, for the next run. A tool that breaks on everything it is to make an input of is not
run again before the next commit, not by ``--produce`` either. ``--work`` holds pickles that are read back: keep it
writable by you alone.

Usage::

    uv run python scripts/record_robustness.py --work DIR --fetch            # download the recordings, about 200 MB
    uv run python scripts/record_robustness.py --work DIR --produce          # make the inputs other tools make, on a GPU
    uv run python scripts/record_robustness.py --work DIR [--task T] [--backend B] [--model M] [--device cpu|cuda]
    uv run python scripts/record_robustness.py --list [the same filters]     # the tools, one per line

``--work`` holds the recordings, the outputs and the full results; those of the recordings marked ``status_only`` stay
there. Tools that can use a GPU are recorded on one. ``--profile`` gives the execution profile to run on.
"""

import argparse
import contextlib
import datetime
import functools
import getpass
import json
import operator
import os
import pickle
import platform
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import astuple, dataclass, field, replace
from functools import cache
from pathlib import Path
from typing import Any, cast

from senselab_core.kernel.absent import Absent
from senselab_core.kernel.dataset import Record
from senselab_core.runtime.datasets import RecordSet, from_records
from senselab_core.runtime.fetch import FetchError, fetch
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.contracts import contract_items
from senselab_core.vendor.pydra.workers.pool.worker import allocation_end

from senselab._api.call import ApiError, ConfiguredTask, callable_names
from senselab._api.facade import use
from senselab.evaluation import CheckSettings, Condition, Tool, check_robustness, conditions
from senselab.evaluation.conditions import recordings_of
from senselab.evaluation.outputs import kernel_values
from senselab.evaluation.robustness import CheckRow, RobustnessCheck, _session, _status
from senselab.evaluation.tools import CRASHED, Reading, prepare
from senselab.reference import _robustness as records
from senselab.reference import _robustness_tools as tools
from senselab.reference._robustness import Ended, Recorded, Tried
from senselab.reference._robustness_tools import MADE, RECORDING, ToolId
from senselab.reference._site import git

import senselab

ROOT = Path(__file__).resolve().parents[1]
MADE_UP = "made-up values"
NOT_TRIED = 4
"""The exit code of a tool that was not tried, as something but the tool kept it from that."""


class NotTried(Exception):  # noqa: N818 - it says what became of a tool
    """The machine, a license or a tool that makes an input kept a tool from being tried."""


ENDS = {0: "done", NOT_TRIED: "not tried"}


def seconds_left() -> float | None:
    """Return the time left of the Slurm job this process is in, None outside of one."""
    ends_at = allocation_end()
    return None if ends_at is None else ends_at - time.time()


def _refuse_late(settings: CheckSettings) -> None:
    """Refuse an answer from the last part of a job, in which a worker takes no work.

    Raises:
        NotTried: less than the time limit of a call is left.
    """
    left = seconds_left()
    if left is not None and left < settings.time_limit_s:
        raise NotTried(f"its job had {left:.0f} s left, in which no worker takes work; use a longer job")


def configured(tool: ToolId, params: Mapping[str, Any]) -> ConfiguredTask:
    """Return the task of `tool` with its model and `params`."""
    found, held = operator.attrgetter(callable_names(tools.spec(tool.task))[0])(senselab), tools.entry(tool)
    model = None if held is None else f"{held.id}@{held.revision}"
    return cast(ConfiguredTask, found.from_mapping(model=model, params=params))


def _tool(tool: ToolId, params: Mapping[str, Any]) -> Tool:
    task = configured(tool, params)
    return Tool(task, stack=tool.backend) if tool.backend else Tool(task)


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


def fetch_all(work: Path) -> int:
    """Download every recording that a manifest names, whatever becomes of the others; return 1 when one failed."""
    failed = 0
    given = [w for held in tools.settings(ROOT)["recordings"].values() for w in held.values() if "manifest" in w]
    for name in dict.fromkeys(w["manifest"] for w in given):
        try:
            fetch(tools.manifest(ROOT, name), cache_root=work / "recordings")
        except FetchError as error:
            failed = 1
            print(f"{name}: {error}", file=sys.stderr)
    return failed


def fetched(name: str, what: Mapping[str, Any], work: Path, directory: Path) -> Path:
    """Return the file of a recording of the settings, one of an archive written to `directory`."""
    path = fetch(tools.manifest(ROOT, what["manifest"]), cache_root=work / "recordings")[what["file"]]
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
    """What a tool is tried on: the records by their id, why senselab could not make some, and which it made."""

    given: Mapping[str, Record]
    unmade: Mapping[str, str]
    generated: Collection[str]
    without: Mapping[str, str] = field(default_factory=dict)
    """For a recording that a tool making an input gave none for, the task of that tool."""


def recordings(tool: ToolId, work: Path, directory: Path) -> Recordings:
    """Return the recordings of `tool`, their files made in `directory` or fetched to `work`.

    Raises:
        NotTried: one could not be fetched.
    """
    kind, held = tools.kind_of(ROOT, tool), tools.recordings_for(ROOT, tool)
    if kind == "made":
        [item] = contract_items(tools.spec(tool.task), ids=("made_up",))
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
    if lacking := sorted(set(unmade) & set(held)):
        raise NotTried(f"{lacking[0]} could not be fetched: {unmade[lacking[0]].message}")
    given = {}
    for record in dataset.records():
        given[record.id] = record.model_copy(update={"inputs": {RECORDING: record.inputs[kind]}})
    return Recordings(given, {name: fault.type for name, fault in unmade.items()}, {c.name for c in made})


@dataclass(frozen=True)
class Made:
    """What a producer gave for one recording, or None and what became of it instead."""

    status: str
    value: object = None
    reason: str = ""


def _value(made: Made | None) -> object:
    return None if made is None or isinstance(made.value, Absent) else made.value


def _bound(
    record: Record, ports: Mapping[str, str], types: Mapping[str, str], made: Mapping[str, Mapping[str, Made]]
) -> Record | None:
    """Return `record` with a value for each of `ports`, None when a producer gave none for it."""
    values: dict[str, object] = {}
    for port, source in ports.items():
        if source == RECORDING:
            continue
        found = [_value(made[part].get(record.id)) for part in tools.parts(source)]
        if None in found:
            return None
        single = len(found) == 1 and (isinstance(found[0], list) or not types[port].startswith("list["))
        values[port] = found[0] if single else found
    [bound] = from_records([{"id": record.id, "inputs": values, "sidecar": record.sidecar}]).records()
    read = {port: record.inputs[RECORDING] for port, source in ports.items() if source == RECORDING}
    return bound.model_copy(update={"inputs": {**bound.inputs, **read}})


def _kept(name: str, recording: str, work: Path) -> Path:
    return work / "producers" / git(ROOT, "rev-parse", "HEAD") / name / f"{recording}.pickle"


def _read(path: Path) -> Made:
    return Made(*pickle.loads(path.read_bytes()))  # noqa: S301 - this script wrote it


def produced(names: Sequence[str], given: Mapping[str, Record], work: Path) -> dict[str, dict[str, Made]]:
    """Return what each producer of `names` made of each recording.

    All runs of a commit that share `work` read what one of them made, also that it failed.

    Raises:
        NotTried: a producer could not run, or broke on every recording.
    """
    made: dict[str, dict[str, Made]] = {}
    for name in names:
        held = tools.settings(ROOT)["producers"][name]
        ports, types = tools.producer_sources(ROOT, name), tools.types_of(tools.maker(ROOT, name))
        wanted = [given[i] for i in ([held["of"]] if "of" in held else given) if i in given]
        rows = [r for record in wanted if (r := _bound(record, ports, types, made)) is not None]
        found = {r.id: _read(path) for r in rows if (path := _kept(name, r.id, work)).is_file()}
        if missing := [r for r in rows if r.id not in found]:
            found |= _made(name, held["output"], missing, ports, work)
        _refuse_unmade(name, found)
        first = found.get(held.get("of", ""))
        made[name] = dict.fromkeys(given, first) if first else found
    return made


def _made(name: str, output: str, rows: Sequence[Record], ports: Mapping[str, str], work: Path) -> dict[str, Made]:
    """Run the producer `name` on `rows`, keep what it gave and return it.

    Raises:
        NotTried: it cannot run here at all.
    """
    settings, maker = CheckSettings(), tools.maker(ROOT, name)
    reading = Reading(
        tuple(rows),
        RecordSet(rows),
        dict(zip(ports, ports, strict=True)),
        None,
        lambda _: True,
        kernel_values,
        every_port=True,
        time_limit_s=settings.time_limit_s,
        end_after=settings.end_after,
        session=_session(settings, work / "producers" / "results"),
        run_root=work / "producers" / "runs",
    )
    try:
        ran, answers = prepare(name, _tool(maker, tools.params_of(ROOT, maker)), reading)()
    except (ApiError, OSError) as error:
        raise NotTried(f"{maker.task}, which makes {name}, could not start: {error}") from error
    _refuse_late(settings)
    if ran.refusal:
        raise NotTried(f"{maker.task}, which makes {name}, cannot run here: {ran.refusal}")
    found = {}
    for recording, answer in answers.items():
        status, reason = _status(answer, settings)
        value = cast(Mapping[str, object], answer.value)[output] if status == "ran" else None
        found[recording] = Made(status, value, reason)
        write(_kept(name, recording, work), pickle.dumps(astuple(found[recording])))
    return found


def _refuse_unmade(name: str, found: Mapping[str, Made]) -> None:
    """Refuse a producer that broke on every recording, or that the machine kept from one.

    Raises:
        NotTried: it did; `--produce` tries the second kind again.
    """
    whose = f"{tools.maker(ROOT, name).task}, which makes {name},"
    if blocked := [m for m in found.values() if m.status == "blocked"]:
        raise NotTried(f"{whose} was kept from {len(blocked)} recordings: {blocked[0].reason}; see --produce")
    if found and all(m.status in ("failed", "stopped", "not_run") for m in found.values()):
        raise NotTried(f"{whose} failed on every recording: {next(iter(found.values())).reason}")


def check(tool: ToolId, work: Path) -> tuple[RobustnessCheck, Recordings]:
    """Run `tool` on its recordings, and return what became of it and what it was tried on.

    Raises:
        NotTried: something but the tool kept it from a recording.
    """
    directory = work / "checks" / tool.stem
    directory.mkdir(parents=True, exist_ok=True)
    tried = recordings(tool, work, directory)
    ports, types = tools.sources(ROOT, tool), tools.types_of(tool)
    if MADE in ports.values():
        rows = list(tried.given.values())
    else:
        made = produced(tools.needed(ROOT, tool), tried.given, work)
        rows = [r for record in tried.given.values() if (r := _bound(record, ports, types, made)) is not None]
        tried = replace(tried, without=_without(made, tried.given))
    if not rows:
        raise NotTried("the tools that make its inputs gave none for any recording")
    before = _partial(tool, work)
    if before is not None:
        rows = [r for r in rows if r.id not in {i.recording for i in before.items}]
    how = replace(_tool(tool, tools.params_of(ROOT, tool)), bind={port: port for port in ports})
    settings = CheckSettings()
    found = check_robustness({tool.stem: how}, RecordSet(rows), settings, directory)
    _refuse_late(settings)
    [row] = found.tools
    if row.backend is not None and row.backend.partition("@")[0] != tool.backend:
        raise RuntimeError(f"{tool.stem} ran on backend {row.backend}")
    found = found if before is None else joined(before, found)
    write(directory / "check.json", json.dumps(found.to_dict(), indent=2).encode())
    _say_crashed(tool, found)
    if blocked := [i for i in found.items if i.status == "blocked"]:
        kept = without_blocked(found)
        if kept.items:
            write(_partial_path(tool, work), pickle.dumps(kept))
        raise NotTried(f"it was kept from {len(blocked)} recordings: {blocked[0].reason}")
    return found, tried


def _partial_path(tool: ToolId, work: Path) -> Path:
    return work / "partial" / git(ROOT, "rev-parse", "HEAD") / f"{tool.stem}.pickle"


def _partial(tool: ToolId, work: Path) -> RobustnessCheck | None:
    """Return what an earlier run of this commit found of `tool`, before the machine kept it from a recording."""
    path = _partial_path(tool, work)
    return pickle.loads(path.read_bytes()) if path.is_file() else None  # noqa: S301 - this script wrote it


def without_blocked(found: RobustnessCheck) -> RobustnessCheck:
    """Return `found` without the recordings the machine kept its tool from."""
    return replace(found, items=tuple(i for i in found.items if i.status != "blocked"))


def joined(before: RobustnessCheck, after: RobustnessCheck) -> RobustnessCheck:
    """Return the check of one tool, tried on some recordings in one run and on the others in the next."""
    [first], [second] = before.tools, after.tools
    seconds = [t.compute_s for t in (first, second) if t.compute_s is not None]
    peaks = [t.device_peak_bytes for t in (first, second) if t.device_peak_bytes is not None]
    ran = replace(second, compute_s=sum(seconds) if seconds else None, device_peak_bytes=max(peaks, default=None))
    items, flags = (*before.items, *after.items), tuple(dict.fromkeys((*before.flags, *after.flags)))
    return replace(after, items=items, flags=flags, tools=(ran,))


def _say_crashed(tool: ToolId, found: RobustnessCheck) -> None:
    """Name the recordings that ended the tool's process, as a host without memory does, too."""
    if crashed := [i.recording for i in found.items if i.fault_type == CRASHED]:
        print(f"{tool.stem}: its process died on {', '.join(crashed)}; see whether this host ran out of memory")


def _without(made: Mapping[str, Mapping[str, Made]], given: Iterable[str]) -> dict[str, str]:
    """Return, for each recording that a producer of `made` has nothing for, the task of the first one."""
    found: dict[str, str] = {}
    for name in made:
        for recording in given:
            if _value(made[name].get(recording)) is None:
                found.setdefault(recording, tools.maker(ROOT, name).task)
    return found


def record(tool: ToolId, found: RobustnessCheck, tried: Recordings, device: str) -> Recorded:
    """Return the record of `tool`: what of its check may leave the machine it ran on."""
    [ran] = found.tools
    items = {i.recording: i for i in found.items}
    kinds = {name: tuple(sorted({f.kind for f in found.flags if f.recording == name})) for name in items}
    held, rows = tools.recordings_for(ROOT, tool), []
    for name in [*tried.given, *tried.unmade]:
        item, generated = items.get(name), name in tried.generated
        if item is None:
            why = "its file could not be made" if name in tried.unmade else ""
            row = Tried(
                recording=name, status="not_run", reason=why, generated=generated, without=tried.without.get(name)
            )
        else:
            row = Tried(
                recording=name,
                status=_ended(item, ran.device),
                generated=generated,
                fault_type=item.fault_type,
                reason=_public(item.reason) if generated else "",
                repeat=item.repeat,
                missing=item.missing,
                flags=kinds[name],
            )
        only = bool(held.get(name, {}).get("status_only"))
        rows.append(Tried(recording=name, status=row.status, status_only=True) if only else row)
    return replaced(
        blank(tool),
        device=device if ran.device == "cuda" else "cpu",
        inputs=_made_by(tool),
        seconds=None if ran.compute_s is None else round(ran.compute_s, 1),
        gpu_bytes=ran.device_peak_bytes,
        flags=tuple(sorted({f.kind for f in found.flags if f.recording is None})),
        tried=tuple(rows),
    )


def _ended(item: CheckRow, device: str | None) -> Ended:
    """Return the record's word for the end of `item`: the memory of the host is never a record's, so it is the GPU's."""
    if item.status == "failed" and device == "cuda" and item.fault_type in tools.settings(ROOT)["memory_faults"]:
        return "out_of_memory"
    return "empty" if item.empty else cast(Ended, item.status)


def replaced(given: Mapping[str, Any], **changes: object) -> Recorded:
    """Return the record `given` with `changes`, checked."""
    return Recorded.model_validate({**given, **changes})


def blank(tool: ToolId) -> dict[str, Any]:
    """Return what a record of `tool` says before it is run."""
    return {
        "format": "robustness-record@2.0",
        **tool._asdict(),
        "versions": records.versions(ROOT, tool),
        "commit": git(ROOT, "rev-parse", "HEAD"),
        "date": datetime.datetime.now(datetime.UTC).date().isoformat(),
        "kind": tools.kind_of(ROOT, tool),
    }


def _made_by(tool: ToolId) -> dict[str, str]:
    """Return which tool makes each input of `tool` that no recording gives."""
    said = {}
    for port, source in tools.sources(ROOT, tool).items():
        if source == MADE:
            said[port] = MADE_UP
        elif source != RECORDING:
            maker = tools.maker(ROOT, tools.parts(source)[0])
            held = tools.entry(maker)
            said[port] = maker.task + (f" with {held.id}" if held else "")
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
    write(path, f"{seconds:.1f}".encode())


def write(path: Path, content: bytes) -> None:
    """Write `path` as a whole or not at all, also beside another run that writes it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as part:
        part.write(content)
    os.chmod(part.name, 0o644)
    Path(part.name).replace(path)


def is_done(tool: ToolId, out: Path) -> bool:
    """Whether `out` has a record of `tool` made at this commit of what it would be tried on now."""
    try:
        held = records.read_record(out, tool)
    except records.DamagedRecord as error:
        print(f"{tool.stem}: {error}; it is made again", file=sys.stderr)
        return False
    if held is None or held.last_failed:
        return False
    return held.commit == git(ROOT, "rev-parse", "HEAD") and held.versions == records.versions(ROOT, tool)


def mark_failed(tool: ToolId, out: Path) -> None:
    """Say in the record `out` has of `tool`, if any, that a later try crashed today."""
    with contextlib.suppress(records.DamagedRecord):
        if held := records.read_record(out, tool):
            _write(held.model_copy(update={"last_failed": blank(tool)["date"]}), out)


def chosen(args: argparse.Namespace) -> list[ToolId]:
    """Return the tools the filters of the command leave."""
    found = [
        t
        for t in tools.tool_ids()
        if args.task in (None, t.task) and args.backend in (None, t.backend) and args.model in (None, t.model)
    ]
    return [t for t in found if args.device in (None, "cuda" if _on_gpu(t) else "cpu")]


def _on_gpu(tool: ToolId) -> bool:
    return "cuda" in tool.declared().devices


def _write(made: Recorded, out: Path) -> None:
    text = json.dumps(made.model_dump(mode="json", exclude_defaults=True), indent=4)
    write(out / f"{made.tool.stem}.json", (text + "\n").encode())


def _one(tool: ToolId, args: argparse.Namespace) -> None:
    """Run and record `tool` in this process.

    Raises:
        NotTried: something but the tool kept it from being tried, and there is no record.
    """
    if model := tools.gated(ROOT, tool, terms_accepted):
        raise NotTried(f"the terms of {model} are not accepted for the account of this run")
    with use(execution=args.profile and ExecutionProfile.load(args.profile)):
        found, tried = check(tool, args.work.resolve())
    _write(record(tool, found, tried, gpu_name() or "cpu"), args.out)


def make_all(asked: Iterable[ToolId], work: Path) -> int:
    """Make the inputs of each of `asked` that may run, whatever becomes of the others; return 1 when one lacks some.

    What the machine kept from a producer in an earlier run is tried again.
    """
    lacking = 0
    for path in _kept("*", "*", work).parent.parent.glob("*/*.pickle"):
        if _read(path).status == "blocked":
            path.unlink(missing_ok=True)
    for tool in asked:
        if not tools.needed(ROOT, tool) or tools.left_out(ROOT, tool):
            continue
        directory = work / "checks" / f"producers-{tools.kind_of(ROOT, tool)}"
        directory.mkdir(parents=True, exist_ok=True)
        try:
            if model := tools.gated(ROOT, tool, terms_accepted):
                raise NotTried(f"the terms of {model} are not accepted for the account of this run")
            produced(tools.needed(ROOT, tool), recordings(tool, work, directory).given, work)
        except NotTried as error:
            lacking = 1
            print(f"not made for {tool.stem}: {error}", file=sys.stderr, flush=True)
        else:
            print(f"made the inputs of {tool.stem}", flush=True)
    return lacking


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
    asked = chosen(args)
    if args.list:
        print("\n".join(t.stem for t in asked))
        return 0
    if args.work is None:
        parser.error("--work is required")
    if args.fetch:
        return fetch_all(args.work)
    if args.child:
        return _child(asked, args)
    if why := _refusal(asked, args):
        print(f"refused: {why}", file=sys.stderr)
        return 1
    return _run_all(asked, args)


def _child(asked: Sequence[ToolId], args: argparse.Namespace) -> int:
    """Make the inputs of `asked`, or record the one there is, in this process, and return the exit code."""
    if args.produce:
        with use(execution=args.profile and ExecutionProfile.load(args.profile)):
            return make_all(asked, args.work.resolve())
    [tool] = asked
    try:
        _one(tool, args)
    except NotTried as error:
        print(f"{tool.stem} was not tried: {error}", file=sys.stderr)
        return NOT_TRIED
    return 0


def _refusal(asked: Sequence[ToolId], args: argparse.Namespace) -> str | None:
    """Return why this checkout or this machine cannot record `asked`, None when it can."""
    if gpu_name() is None and not args.produce and (needs := [t.stem for t in asked if _on_gpu(t)]):
        return f"this machine has no GPU, on which {needs[0]} is recorded; see --device"
    if _dirty(args.out):
        return "a record must come from a checkout without local modifications"
    return None


def _jobs(asked: Sequence[ToolId], args: argparse.Namespace, base: Sequence[str]) -> dict[ToolId | None, list[str]]:
    """Return the command of each tool that still lacks a record, or under None the one that makes the inputs."""
    if args.produce:
        filters = [f"--{k}={v}" for k in ("task", "backend", "model", "device") if (v := getattr(args, k))]
        return {None: [*base, "--produce", *filters]}
    jobs: dict[ToolId | None, list[str]] = {}
    for tool in asked:
        if why := tools.left_out(ROOT, tool):
            print(f"{tool.stem}: left out, as {why}")
        elif is_done(tool, args.out):
            print(f"{tool.stem}: has a record of this commit")
        else:
            model = ["--model", tool.model] if tool.model else []
            jobs[tool] = [*base, "--task", tool.task, "--backend", tool.backend, *model]
    return jobs


def _run_all(asked: Sequence[ToolId], args: argparse.Namespace) -> int:
    """Run each tool in a process of its own, within the GPU hours on a GPU host and within the job's time."""
    held, on_gpu = tools.settings(ROOT), gpu_name() is not None
    ended: dict[str, list[str]] = {}
    base = [sys.executable, __file__, "--child", "--work", str(args.work), "--out", str(args.out)]
    base += ["--profile", args.profile] if args.profile else []
    jobs = _jobs(asked, args, base)
    hours = held["gpu_hours"] if on_gpu else float("inf")
    needed = CheckSettings().time_limit_s + held["tool_s"]
    ledger = args.work / ("gpu-hours" if on_gpu else "cpu-hours")
    for job, command in jobs.items():
        name = job.stem if job else "the producers"
        if (left := seconds_left()) is not None and left < needed:
            ended.setdefault("not started", []).append(name)
            continue
        code = bounded(command, ledger, hours, held["heartbeat_s"])
        if code is None:
            print(f"{name}: stopped, as the {hours:g} GPU hours are used up", file=sys.stderr)
            return 3
        print(f"{name}: {ENDS.get(code, f'exit {code}')}", flush=True)
        if code:
            ended.setdefault(ENDS.get(code, "broke"), []).append(name)
        if job and code > 0 and code != NOT_TRIED:
            mark_failed(job, args.out)
    for word, names in ended.items():
        print(f"{word}: {', '.join(names)}", file=sys.stderr)
    return 1 if ended else 0


if __name__ == "__main__":
    sys.exit(main())
