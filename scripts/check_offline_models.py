"""Check that each packaged backend loads the models it declares and no other.

uv run --no-sync python scripts/check_offline_models.py [LABEL ...] --profile site-profile.yaml --out report.json

For each backend and each model a call may name, one example item runs three times: as usual, which builds the env and
fetches the models; online with new caches that hold only the model of the call and the backend's companion models; and
with the same where nothing outside the computer can be reached. The last two are traced. Each of these is a failure: a
weights file that no declaration names, opened or fetched; a repo fetched beside those declared; a declared model of
which nothing is opened. Other large files opened from an installed package, and files gone after the run, are listed
for a person to read. The item runs with the example's params, and again with those that turn a companion on; other
params are not covered.

Linux with `unshare` and `strace`. A backend that needs a GPU is skipped, and named, where there is none. Exits 1 when a
backend fails, 3 when none does and one is skipped.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit

from senselab_core.kernel.companions import Companion
from senselab_core.kernel.declare import REGISTRY, BackendSpec, TaskSpec, backend_label
from senselab_core.kernel.identity import ModelRef

WEIGHTS = frozenset(
    ".bin .caffemodel .ckpt .gguf .h5 .joblib .keras .model .nemo .npy .npz .onnx .params .pb .pickle .pkl .pt .pth "
    ".safetensors .task .tflite .ubj".split()
)
"""The suffixes weights are kept under."""
CODE = frozenset(".a .c .dll .dylib .egg .h .js .pem .py .pyc .pyd .pyi .so .ttf .zip".split())
"""The suffixes of code, libraries, fonts and certificates, large or not."""
LARGE_BYTES = 100_000
"""A file of a package at least this large is listed, whatever its suffix."""
PACKAGES = frozenset({"site-packages", "dist-packages"})
"""The directories packages are installed in."""
NOT_COVERED = "Each case ran one example item with the params it names; what other params load is not covered."
ASKED = re.compile(r'"([^"]*)"')
"""The path a call asks for, which the line of a call resumed after another does not hold."""
OPENED = re.compile(r"= \d+<([^>]*)>(?:\(deleted\))?$")
"""What `strace -y` says of a call that opened a file: the file's own path."""
TRACE = "-f -y -qq --seccomp-bpf -e trace=open,openat -o".split()
ISOLATE = """
set -e
echo "127.0.0.1 localhost $(uname -n)" > "$1.hosts"
mount --bind "$1.hosts" /etc/hosts
ip link set lo up
trace="$1"
shift
exec strace TRACE "$trace" "$@"
""".replace("TRACE", " ".join(TRACE))
"""In namespaces of its own, with only the loopback device."""


def kept_at(ref: ModelRef, home: Path) -> Path | None:
    """Return where model `ref` is kept under the Hugging Face home `home`; None for a file of an installed package."""
    if ref.source == "package":
        return None
    if ref.source == "url":
        return home / "senselab" / f"{ref.ref}{Path(urlsplit(ref.id).path).suffix}"
    return home / "hub" / f"models--{ref.id.replace('/', '--')}"


def linked(refs: Iterable[ModelRef], home: Path, fresh: Path) -> list[ModelRef]:
    """Link each model of `refs` kept under `home` into the new home `fresh`; return those that are not kept."""
    missing = []
    for ref in refs:
        kept, link = kept_at(ref, home), kept_at(ref, fresh)
        if kept is None or link is None:
            continue
        if not kept.exists():
            missing.append(ref)
            continue
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(kept.resolve())
    return missing


def opened(trace: Iterable[str]) -> dict[Path, str]:
    """Return each file a trace shows to have been opened, with the suffix it was asked for by."""
    found: dict[Path, str] = {}
    for line in trace:
        if (call := OPENED.search(line.rstrip())) is not None:
            asked, real = ASKED.search(line), Path(call[1])
            names = (Path(asked[1]) if asked else real, real)
            suffix = next((name.suffix for name in names if name.suffix in WEIGHTS), "")
            found[real] = found.get(real) or suffix
    return found


def judged(files: Mapping[Path, str], refs: Sequence[ModelRef], home: Path) -> dict[str, list[str]]:
    """Return what `files`, opened by a run whose models are kept under `home`, are beside the models `refs`.

    `undeclared` are the weights files that no model holds, `not_opened` the models none of the files is of, `large`
    the other large files of a package, and `gone` the weights files that are no more.
    """
    roots = {ref: kept.resolve() for ref in refs if (kept := kept_at(ref, home)) is not None}
    digests = {ref.ref: ref for ref in refs if ref.source == "package"}
    seen, undeclared, large, gone = set(), [], [], []
    for path, suffix in files.items():
        holder = next((ref for ref, root in roots.items() if path.is_relative_to(root)), None)
        if holder is None and suffix and not path.is_file():
            gone.append(str(path))
        elif holder is None and suffix:
            with path.open("rb") as handle:
                holder = digests.get(hashlib.file_digest(handle, "sha256").hexdigest())
            if holder is None:
                undeclared.append(str(path))
        elif holder is None and _large(path):
            large.append(str(path))
        if holder is not None:
            seen.add(holder)
    idle = [str(ref) for ref in refs if ref not in seen]
    return {"undeclared": sorted(undeclared), "not_opened": idle, "large": sorted(large), "gone": sorted(gone)}


def _large(path: Path) -> bool:
    code = path.suffix in CODE or ".so." in path.name
    return not code and not PACKAGES.isdisjoint(path.parts) and path.is_file() and path.stat().st_size >= LARGE_BYTES


def fetched(caches: Path) -> dict[str, list[str]]:
    """Return what a run added to the new directory `caches`, whose links are the declared models.

    `fetched` are the weights files and the hub repos, `cached` every other file.
    """
    repos, weights, others = set(), [], []
    for folder, _, names in os.walk(caches):
        for path in (Path(folder, name) for name in names):
            if path.is_symlink() and path.parent.name in {"hub", "senselab"}:
                continue
            inside = path.relative_to(caches)
            repo = next((part for part in inside.parts if part.startswith(("models--", "datasets--"))), None)
            if repo is not None and ".locks" not in inside.parts:
                repos.add(repo)
            else:
                (weights if path.suffix in WEIGHTS else others).append(str(inside))
    return {"fetched": sorted([*repos, *weights]), "cached": sorted(others)}


FAILURES = frozenset({"undeclared", "not_opened", "fetched", "not_kept", "error"})
"""What a run may be found with that fails it."""


def cases(labels: Sequence[str]) -> Iterator[tuple[TaskSpec, BackendSpec, str | None, dict[str, Any]]]:
    """Yield each backend `labels` name, or every one, with each model a call may name and each set of params to give.

    The model is None when a call names none. The params are none beyond the example's, then for each companion the
    example does not run, those it runs for.
    """
    from senselab._api.packaged import CATALOGUE  # noqa: PLC0415 - registers the packaged tasks

    found = [(t, b) for t in REGISTRY.tasks() for b in REGISTRY.backends(t.name)]
    if unknown := sorted(set(labels) - {backend_label(REGISTRY, b) for _, b in found}):
        raise SystemExit(f"no backend {', '.join(unknown)}")
    for task, backend in found:
        if labels and backend_label(REGISTRY, backend) not in labels:
            continue
        entry = CATALOGUE.backend_entry(backend)
        idle = [c for c in backend.companions if c not in _run_by(task, backend, {})]
        given: list[dict[str, Any]] = [{}, *({name: values[0] for name, values in c.when.items()} for c in idle)]
        for model in backend.models or (None if entry is None else entry.id,):
            yield from ((task, backend, model, asked) for asked in given)


def _run_by(task: TaskSpec, backend: BackendSpec, asked: Mapping[str, Any]) -> tuple[Companion, ...]:
    """Return the companions a call of the example's params and `asked` runs."""
    from senselab_core.testing.contracts import probe_params  # noqa: PLC0415 - loads on use

    return backend.companions_for(task.params.model_validate({**probe_params(task).model_dump(), **asked}))


def answer(label: str, model: str | None, asked: Mapping[str, Any], profile: Path, network: str) -> None:
    """Run one example item, with the params `asked` beside its own, on a new worker of the backend `label` names."""
    from senselab_core.runtime.profiles import ExecutionProfile  # noqa: PLC0415 - read by the child process alone
    from senselab_core.testing.contracts import run_first  # noqa: PLC0415 - as above
    from senselab_core.testing.workers import RealWorkers  # noqa: PLC0415 - as above
    from senselab_worker.faults import FaultClass  # noqa: PLC0415 - as above

    task, backend, *_ = next(cases([label]))
    workers = RealWorkers(ExecutionProfile.load(profile, {"network": network}))
    try:
        worker = workers(task.name, backend.name, model)
        asking = SimpleNamespace(run=lambda items, request: worker.run(items, {**request, **asked}))
        result = run_first(task, backend, asking, _speech())
    finally:
        workers.close()
    if "error" in result and result["error"]["fault"] != FaultClass.CONTENT:
        raise SystemExit(json.dumps(result["error"]))


def _speech() -> Any:  # noqa: ANN401 - an array
    import numpy  # noqa: PLC0415 - read by the child process alone
    import soundfile  # noqa: PLC0415 - as above
    from senselab.signal.tasks.resample import resample_array  # noqa: PLC0415 - as above
    from senselab_core.testing.contracts import AUDIO_RATE  # noqa: PLC0415 - as above

    path = Path(__file__).resolve().parents[1] / "tutorial_audio_files" / "sample_speech.wav"
    samples, rate = soundfile.read(path, dtype="float32", always_2d=True)
    return resample_array(samples.mean(axis=1)[None, :], int(rate), AUDIO_RATE)[0].astype(numpy.float32)


def check(  # noqa: PLR0913 - a case, and where to run it
    task: TaskSpec, backend: BackendSpec, model: str | None, asked: Mapping[str, Any], profile: Path, scratch: Path
) -> dict[str, Any]:
    """Run a case each way, `scratch` a new directory, and return what was found by way, empty when nothing was."""
    from huggingface_hub import constants  # noqa: PLC0415 - loads on use
    from senselab._api.packaged import CATALOGUE  # noqa: PLC0415 - as above

    main = [] if model is None else [CATALOGUE.entry(model).ref]
    refs = [*main, *(c.model for c in backend.companions)]
    idle = {str(c.model) for c in set(backend.companions) - set(_run_by(task, backend, asked))}
    home = Path(constants.HF_HOME)
    environment = {k: v for k, v in os.environ.items() if k not in {"HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"}}
    run = [sys.executable, __file__, "--answer", backend_label(REGISTRY, backend), "--profile", str(profile)]
    run += ["--asked", json.dumps(asked), *([] if model is None else ["--model", model])]
    usual = _run([*run, "--network", "online"], {**environment, "HF_HOME": str(home)})
    if usual.returncode:
        return {"usual": {"error": usual.stdout[-4000:]}}
    ways = {
        "online": ["strace", *TRACE],
        "offline": ["unshare", "--map-root-user", "--net", "--mount", "sh", "-c", ISOLATE, "sh"],
    }
    report = {}
    for network, wrapper in ways.items():
        caches, trace = scratch / network, scratch / f"{network}.trace"
        caches.mkdir()
        if missing := linked(refs, home, caches / "hf"):
            return {network: {"not_kept": [str(ref) for ref in missing]}}
        new = {"HF_HOME": str(caches / "hf"), "TORCH_HOME": str(caches / "torch"), "XDG_CACHE_HOME": str(caches)}
        done = _run([*wrapper, str(trace), *run, "--network", network], {**environment, **new})
        with trace.open(errors="replace") if trace.is_file() else open(os.devnull) as lines:
            found: dict[str, Any] = {**judged(opened(lines), refs, caches / "hf"), **fetched(caches)}
        found["not_opened"] = [ref for ref in found["not_opened"] if ref not in idle]
        if done.returncode:
            found["error"] = done.stdout[-4000:]
        report[network] = {k: v for k, v in found.items() if v}
    return {network: found for network, found in report.items() if found}


def _run(argv: list[str], environment: Mapping[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        argv,
        env=dict(environment),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        check=False,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Check the backends asked for, print a line for each, write the report and return `exit_code`."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("labels", nargs="*", metavar="LABEL", help="backend labels; every packaged backend if omitted")
    parser.add_argument("--profile", type=Path, required=True, help="the execution profile file to open envs under")
    parser.add_argument("--out", type=Path, help="where to write the report")
    parser.add_argument("--only", choices=("cpu", "gpu"), help="the backends that run on a CPU, or those that cannot")
    parser.add_argument("--answer", help=argparse.SUPPRESS)
    parser.add_argument("--model", help=argparse.SUPPRESS)
    parser.add_argument("--network", help=argparse.SUPPRESS)
    parser.add_argument("--asked", type=json.loads, default={}, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.answer:
        answer(args.answer, args.model, args.asked, args.profile, args.network)
        return 0
    from senselab_core.runtime.hardware import probe_hardware, visible_gpus  # noqa: PLC0415 - as the command above

    has_gpu = bool(visible_gpus(probe_hardware()))
    report: dict[str, dict[str, Any]] = {}
    skipped = []
    for task, backend, model, asked in cases(args.labels):
        name = " ".join([backend_label(REGISTRY, backend), model or "-", *(f"{k}={v}" for k, v in asked.items())])
        on_cpu = "cpu" in backend.devices
        if args.only and on_cpu != (args.only == "cpu"):
            continue
        if not on_cpu and not has_gpu:
            skipped.append(name)
            continue
        with tempfile.TemporaryDirectory(prefix="offline-models-") as scratch:
            report[name] = check(task, backend, model, asked, args.profile.resolve(), Path(scratch))
        print(f"{name}: {'FAILED' if failed(report[name]) else 'ok'} {json.dumps(report[name])}", flush=True)
        if args.out:
            record = {"covers": NOT_COVERED, "cases": report, "skipped": skipped}
            args.out.write_text(json.dumps(record, indent=1) + "\n")
    print(NOT_COVERED)
    if skipped:
        print(f"skipped, as they need a GPU and there is none: {', '.join(skipped)}")
    return exit_code(report, skipped)


def failed(found: Mapping[str, Mapping[str, Any]]) -> bool:
    """Whether what was found of one case, by way of running, holds a failure."""
    return any(not FAILURES.isdisjoint(by_way) for by_way in found.values())


def exit_code(report: Mapping[str, Mapping[str, Mapping[str, Any]]], skipped: Sequence[str]) -> int:
    """Return 1 when a case failed or none was asked for, 3 when none failed and some were skipped, else 0."""
    if any(map(failed, report.values())) or not (report or skipped):
        return 1
    return 3 if skipped else 0


if __name__ == "__main__":
    sys.exit(main())
