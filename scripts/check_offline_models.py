"""Check that each packaged backend loads the models it declares and no other.

uv run --no-sync python scripts/check_offline_models.py [LABEL ...] --profile site-profile.yaml --out report.json

For each backend and each model a call may name, one example item runs twice: once as usual, which builds the env and
fetches the models, and once where nothing outside the computer can be reached, with a cache that holds only the model
of the call and the backend's companion models. The second run is traced. A weights file it opens that no declaration
names, or a declared model it opens nothing of, is a failure. Linux with `unshare` and `strace`; a backend that needs a
GPU is skipped, and said to be, where there is none. Exits 1 when any backend fails.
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

from senselab_core.kernel.declare import REGISTRY, BackendSpec, TaskSpec, backend_label
from senselab_core.kernel.identity import ModelRef

WEIGHTS = frozenset(
    ".bin .caffemodel .ckpt .gguf .h5 .keras .nemo .npz .onnx .pb .pickle .pkl .pt .pth .safetensors .tflite".split()
)
"""The suffixes weights are kept under."""
ASKED = re.compile(r'"([^"]*)"')
"""The path a call asks for, which the line of a call resumed after another does not hold."""
OPENED = re.compile(r"= \d+<([^>]*)>$")
"""What `strace -y` says of a call that opened a file: the file's own path."""
ISOLATE = """
set -e
echo "127.0.0.1 localhost $(uname -n)" > "$1.hosts"
mount --bind "$1.hosts" /etc/hosts
ip link set lo up
trace="$1"
shift
exec strace -f -y -qq --seccomp-bpf -e trace=open,openat -o "$trace" "$@"
"""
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
    """Return the weights files of `files` that no model of `refs` holds, and the models none of `files` is of."""
    roots = {ref: kept.resolve() for ref in refs if (kept := kept_at(ref, home)) is not None}
    digests = {ref.ref: ref for ref in refs if ref.source == "package"}
    seen, undeclared = set(), []
    for path, suffix in files.items():
        holder = next((ref for ref, root in roots.items() if path.is_relative_to(root)), None)
        if holder is None and suffix and path.is_file():
            with path.open("rb") as handle:
                holder = digests.get(hashlib.file_digest(handle, "sha256").hexdigest())
            if holder is None:
                undeclared.append(str(path))
        if holder is not None:
            seen.add(holder)
    return {"undeclared": sorted(undeclared), "not_opened": [str(ref) for ref in refs if ref not in seen]}


def cases(labels: Sequence[str]) -> Iterator[tuple[TaskSpec, BackendSpec, str | None]]:
    """Yield each backend `labels` name, or every one, with each model a call may name, None when it takes none."""
    from senselab._api.packaged import CATALOGUE  # noqa: PLC0415 - registers the packaged tasks

    found = [(t, b) for t in REGISTRY.tasks() for b in REGISTRY.backends(t.name)]
    if unknown := sorted(set(labels) - {backend_label(REGISTRY, b) for _, b in found}):
        raise SystemExit(f"no backend {', '.join(unknown)}")
    for task, backend in found:
        if labels and backend_label(REGISTRY, backend) not in labels:
            continue
        entry = CATALOGUE.backend_entry(backend)
        for model in backend.models or (None if entry is None else entry.id,):
            yield task, backend, model


def answer(label: str, model: str | None, profile: Path, network: str) -> None:
    """Run one example item on a new worker of the backend `label` names, with every companion it may load."""
    from senselab_core.runtime.profiles import ExecutionProfile  # noqa: PLC0415 - read by the child process alone
    from senselab_core.testing.contracts import run_first  # noqa: PLC0415 - as above
    from senselab_core.testing.workers import RealWorkers  # noqa: PLC0415 - as above
    from senselab_worker.faults import FaultClass  # noqa: PLC0415 - as above

    task, backend, _ = next(cases([label]))
    asked = {name: values[0] for c in backend.companions for name, values in c.when.items()}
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


def check(backend: BackendSpec, model: str | None, profile: Path, scratch: Path) -> dict[str, Any]:
    """Run `backend` on `model` both ways, `scratch` a new directory, and return what is wrong, empty when nothing is."""
    from huggingface_hub import constants  # noqa: PLC0415 - loads on use
    from senselab._api.packaged import CATALOGUE  # noqa: PLC0415 - as above

    main = [] if model is None else [CATALOGUE.entry(model).ref]
    refs = [*main, *(c.model for c in backend.companions)]
    home, fresh, trace = Path(constants.HF_HOME), scratch / "hf", scratch / "trace"
    environment = {k: v for k, v in os.environ.items() if k not in {"HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"}}
    run = [sys.executable, __file__, "--answer", backend_label(REGISTRY, backend), "--profile", str(profile)]
    run += [] if model is None else ["--model", model]
    online = _run([*run, "--network", "online"], {**environment, "HF_HOME": str(home)})
    if online.returncode:
        return {"online": online.stdout[-4000:]}
    fresh.mkdir()
    if missing := linked(refs, home, fresh):
        return {"not_kept": [str(ref) for ref in missing]}
    isolated = ["unshare", "--map-root-user", "--net", "--mount", "sh", "-c", ISOLATE, "sh", str(trace)]
    offline = _run([*isolated, *run, "--network", "offline"], {**environment, "HF_HOME": str(fresh)})
    with trace.open(errors="replace") if trace.is_file() else open(os.devnull) as lines:
        found = judged(opened(lines), refs, fresh)
    wrong: dict[str, Any] = {k: v for k, v in found.items() if v}
    return {**wrong, "offline": offline.stdout[-4000:]} if offline.returncode else wrong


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
    """Check the backends asked for, print a line for each and write the report; return 1 if any failed."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("labels", nargs="*", metavar="LABEL", help="backend labels; every packaged backend if omitted")
    parser.add_argument("--profile", type=Path, required=True, help="the execution profile file to open envs under")
    parser.add_argument("--out", type=Path, help="where to write the report")
    parser.add_argument("--only", choices=("cpu", "gpu"), help="the backends that run on a CPU, or those that cannot")
    parser.add_argument("--answer", help=argparse.SUPPRESS)
    parser.add_argument("--model", help=argparse.SUPPRESS)
    parser.add_argument("--network", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.answer:
        answer(args.answer, args.model, args.profile, args.network)
        return 0
    from senselab_core.runtime.hardware import probe_hardware, visible_gpus  # noqa: PLC0415 - as the command above

    has_gpu, report = bool(visible_gpus(probe_hardware())), {}
    for _, backend, model in cases(args.labels):
        name = f"{backend_label(REGISTRY, backend)} {model or '-'}"
        on_cpu = "cpu" in backend.devices
        if args.only and on_cpu != (args.only == "cpu"):
            continue
        if not on_cpu and not has_gpu:
            report[name] = {"skipped": "needs a GPU"}
        else:
            with tempfile.TemporaryDirectory(prefix="offline-models-") as scratch:
                report[name] = check(backend, model, args.profile.resolve(), Path(scratch))
        print(f"{name}: {json.dumps(report[name]) if report[name] else 'ok'}", flush=True)
        if args.out:
            args.out.write_text(json.dumps(report, indent=1) + "\n")
    return int(any(set(found) - {"skipped"} for found in report.values()) or not report)


if __name__ == "__main__":
    sys.exit(main())
