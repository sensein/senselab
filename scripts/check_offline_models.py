"""Check that each packaged backend loads the models it declares and no other.

uv run --no-sync python scripts/check_offline_models.py [LABEL ...] --profile site-profile.yaml --out report.json

For each backend and each model a call may name, one example item runs three times: as usual, which builds the env and
fetches the models; online with a new home directory whose caches hold only the model of the call and the backend's
companion models; and with the same where nothing outside the computer can be reached. The last two are traced. Each of
these is a failure: a weights file that no declaration names, opened or fetched, also when it is deleted after; a repo
fetched beside those declared; a declared model of which nothing is opened; an example the backend refuses. A weights
file that the run without a network makes too, as an unpacked or converted model, is `made` and no failure. The other
large files that are opened are listed once at the end, with their size and backends, for a person to read, who then adds
what each is to `READ`: the next run lists it no more, and fails one that is a model and that no backend declares. The item
runs with the example's params, and again with those that turn a companion on; other params are not covered.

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
"""The suffixes of code, libraries, fonts and certificates, which are not listed; nor is a package's metadata."""
LARGE_BYTES = 100_000
"""A file at least this large is listed, whatever its suffix."""
SYSTEM = tuple(map(Path, ("/bin", "/dev", "/etc", "/lib", "/lib64", "/proc", "/run", "/sbin", "/sys", "/usr")))
"""The directories of the operating system, whose large files are not listed."""
ROOT = Path(__file__).resolve().parents[1]
"""This checkout, whose own files are no model of a library."""
PACKAGES = frozenset({"site-packages", "dist-packages"})
"""The directories packages are installed in, where a `.pth` file is a list of paths."""
ARRAYS = "senselab-arrays-"
"""The start of the name of a temporary directory senselab hands arrays to a worker in."""
MODEL = "model"
"""What `READ` says of a file that is a model, which a backend must declare."""
READ = {
    "4f9eb51f361fd7d7d22d342dec7bb98178a21aa9c944507f25898b8ca213e54d": (
        "scikit-image, morphology/ball_decompositions.npy",
        "structuring elements",
    ),
    "769739e7b3d8c7061993682cdf45a0c048940952fb78e31b172d830f7e78e7ee": (
        "scikit-image, morphology/disk_decompositions.npy",
        "structuring elements",
    ),
    "968ac9e6c7a53051ef24d8561673dd31de81b2feb9b5bff01b1d3b6b2473113c": ("nagisa, data/nagisa_v001.dict", "word list"),
    "cc157a9ab78f92bf11ed98a69b285768d6627cf5cd57a581e6c06693effce37d": (
        "qwen-asr, inference/assets/korean_dict_jieba.dict",
        "word list",
    ),
    "7cd25c3ceec031ef84fe84fc7e3702e09db08aa853eff5cd5a27556b240fd429": (
        "iso639-lang, data/iso-639.json",
        "language codes",
    ),
    "d13599b358f9fba8b70b56ded1715177b89c19b87c8043d33a4a5b564b58a90c": (
        "iso639-lang, data/iso-639_deprecated.json",
        "language codes",
    ),
    "2c61a9bb90a8c50c46bfbab484838863a12335bfdd0a92b4809f3faf1756b22d": (
        "pycountry, databases/iso639-3.json",
        "language codes",
    ),
    "5c2fae37c86e68c3a38605a95f512d7d12d5f3db986310be47f57304aa72a5ee": (
        "triton, backends/nvidia/lib/libdevice.10.bc",
        "code: NVIDIA's math functions as LLVM bitcode",
    ),
    "0f7d4527844eb514d4a4948e822da90fbb16a34a0bbbbc6adc6498747a5aafb0": (
        "opencv-python-headless, data/haarcascade_frontalface_default.xml",
        MODEL,
    ),
}
"""The files a person read, by sha256: the package and path, and what each is. A file with another digest is new."""
COMPILED = (".cache/vllm/torch_compile_cache",)
"""The folders of the new home whose large files are code that a library compiled in the run."""
CACHE_VARIABLES = frozenset(
    "HF_ASSETS_CACHE HF_HUB_CACHE HF_MODULES_CACHE HF_XET_CACHE HUGGINGFACE_HUB_CACHE TORCH_HOME TRANSFORMERS_CACHE "
    "XDG_CACHE_HOME XDG_CONFIG_HOME XDG_DATA_HOME XDG_STATE_HOME".split()
)
"""The variables that would take a library's cache out of the home directory."""
REFUSED = 4
"""The exit code of a run whose backend refused the example."""
NOT_COVERED = (
    "Each case ran one example item with the params it names; what other params load is not covered. "
    "A backend that declares no model of its own ran the default model of its task; a model of a user's is not covered. "
    f"A file under {LARGE_BYTES} bytes is seen only with a suffix weights have. A file fetched online under the name of "
    "one that is unpacked or converted offline too is taken for that one. Weights compiled into a library or written in "
    "its code are not seen. The large files of vLLM's compile cache are not listed."
)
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
            suffix = next((name.suffix for name in names if _named_as_weights(name)), "")
            found[real] = found.get(real) or suffix
    return found


def _named_as_weights(path: Path) -> bool:
    paths = path.suffix == ".pth" and path.parent.name in PACKAGES
    return path.suffix in WEIGHTS and not paths and not path.parent.name.startswith(ARRAYS)


def _files(ref: ModelRef, home: Path) -> set[Path]:
    """Return the files of model `ref` kept under the Hugging Face home `home`, a hub model's at its commit alone."""
    kept = kept_at(ref, home)
    if kept is None:
        return set()
    if ref.source == "url":
        return {kept.resolve()}
    return {path.resolve() for path in (*(kept / "snapshots" / ref.ref).rglob("*"), kept / "trees" / f"{ref.ref}.json")}


def judged(files: Mapping[Path, str], refs: Sequence[ModelRef], home: Path) -> dict[str, Any]:
    """Return what `files`, opened by a run with the new home `home`, are beside the models `refs`.

    `undeclared` are the weights files that no model holds, there or gone since, `not_opened` the models none of the
    files is of, `made` the weights files under `home`, and `large` the sizes of the other large files that nobody read.
    Large files in the folders `COMPILED` are left out. A file somebody read and found to be a model (`READ`) is a weights file, whatever its suffix.
    """
    compiled = [home.resolve() / folder for folder in COMPILED]
    held = {path: ref for ref in refs for path in _files(ref, home / "hf")}
    digests = {ref.ref: ref for ref in refs if ref.source == "package"}
    seen: set[ModelRef] = set()
    undeclared, made, large = [], [], {}
    for path, suffix in files.items():
        holder = held.get(path)
        if holder is None and suffix and path.is_relative_to(home.resolve()):
            made.append(_under(path, home))
        elif holder is None and (suffix or _large(path)):
            digest = _sha256(path)
            holder, verdict = digests.get(digest), READ.get(digest, ("", ""))[1]
            if holder is None and (verdict == MODEL or (suffix and not verdict)):
                undeclared.append(str(path) if path.is_file() else f"{path} (deleted since)")
            elif holder is None and not verdict and not any(path.is_relative_to(folder) for folder in compiled):
                large[_under(path, home)] = _large(path)
        if holder is not None:
            seen.add(holder)
    idle = [str(ref) for ref in refs if ref not in seen]
    return {"undeclared": sorted(undeclared), "not_opened": idle, "made": sorted(made), "large": large}


def _under(path: Path, home: Path) -> str:
    home = home.resolve()
    return f"new home: {path.relative_to(home)}" if path.is_relative_to(home) else str(path)


def _sha256(path: Path) -> str:
    if not path.is_file():
        return ""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _large(path: Path) -> int:
    """Return the size of `path`, 0 when it is small, gone, code, of this checkout or of the operating system."""
    own = path.is_relative_to(ROOT) and PACKAGES.isdisjoint(path.parts)
    code = path.suffix in CODE or ".so." in path.name or path.parent.suffix == ".dist-info"
    if own or code or any(path.is_relative_to(root) for root in SYSTEM) or not path.is_file():
        return 0
    with path.open("rb") as handle:
        if handle.read(4) == b"\x7fELF":
            return 0
    size = path.stat().st_size
    return size if size >= LARGE_BYTES else 0


def added(home: Path) -> tuple[list[str], list[str]]:
    """Return the hub repos and the weights files a run left in the new home `home`, whose links are the models."""
    repos, weights = set(), []
    for folder, _, names in os.walk(home):
        for path in (Path(folder, name) for name in names):
            inside = path.relative_to(home)
            repo = next((part for part in inside.parts if part.startswith(("models--", "datasets--"))), None)
            if repo is not None and ".locks" not in inside.parts:
                repos.add(repo)
            elif _named_as_weights(path) and not path.is_symlink():
                weights.append(f"new home: {inside}")
    return sorted(repos), sorted(weights)


def compared(online: Mapping[str, Any], offline: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Return what the two runs found, what the online run made and the other did not as `fetched`."""
    makes = {Path(path).name for path in offline["made"]}
    fetched = [path for path in online["made"] if Path(path).name not in makes]
    both = {"online": {**online, "fetched": sorted([*online["repos"], *fetched])}, "offline": dict(offline)}
    both["online"]["made"] = [path for path in online["made"] if path not in fetched]
    both["offline"]["fetched"] = offline["repos"]
    kept = {way: {k: v for k, v in found.items() if v and k != "repos"} for way, found in both.items()}
    return {way: found for way, found in kept.items() if found}


FAILURES = frozenset({"undeclared", "not_opened", "fetched", "not_kept", "refused", "error"})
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


def answer(label: str, model: str | None, asked: Mapping[str, Any], profile: Path, override: Mapping[str, Any]) -> int:
    """Run one example item, with the params `asked` beside its own, on a new worker of the backend `label` names.

    Returns 0 when it is answered and `REFUSED` when the backend refuses its content.
    """
    from senselab_core.runtime.profiles import ExecutionProfile  # noqa: PLC0415 - read by the child process alone
    from senselab_core.testing.contracts import run_first  # noqa: PLC0415 - as above
    from senselab_core.testing.workers import RealWorkers  # noqa: PLC0415 - as above
    from senselab_worker.faults import FaultClass  # noqa: PLC0415 - as above

    task, backend, *_ = next(cases([label]))
    workers = RealWorkers(ExecutionProfile.load(profile, override))
    try:
        worker = workers(task.name, backend.name, model)

        def run(items: Sequence[Mapping[str, Any]], request: Mapping[str, Any]) -> Any:  # noqa: ANN401 - as `run_first`
            return worker.run([_spoken(task, item) for item in items], {**request, **asked})

        result = run_first(task, backend, SimpleNamespace(run=run), _speech())
    finally:
        workers.close()
    if "error" not in result:
        return 0
    print(json.dumps(result["error"]))
    return REFUSED if result["error"]["fault"] == FaultClass.CONTENT else 1


def _spoken(task: TaskSpec, item: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return `item`, the transcript that `audio.align` places given two words that may lie anywhere in the audio."""
    if task.name != "audio.align":
        return item
    segment = {"text": "one two", "span": None, "confidence": None, "children": []}
    transcript = {**item["inputs"]["transcript"], "segments": [segment], "extent": None, "time_step_ns": None}
    return {**item, "inputs": {**item["inputs"], "transcript": transcript}}


def _speech() -> Any:  # noqa: ANN401 - an array
    import numpy  # noqa: PLC0415 - read by the child process alone
    import soundfile  # noqa: PLC0415 - as above
    from senselab.signal.tasks.resample import resample_array  # noqa: PLC0415 - as above
    from senselab_core.testing.wire_inputs import AUDIO_RATE  # noqa: PLC0415 - as above

    path = Path(__file__).resolve().parents[1] / "tutorial_audio_files" / "sample_speech.wav"
    samples, rate = soundfile.read(path, dtype="float32", always_2d=True)
    return resample_array(samples.mean(axis=1)[None, :], int(rate), AUDIO_RATE)[0].astype(numpy.float32)


def new_home(environment: Mapping[str, str], home: Path) -> dict[str, str]:
    """Return `environment` with the home, temporary and Hugging Face directories under `home`.

    The token, uv's cache and interpreters, the tools of the old home and senselab's cache stay where they are.
    """
    from huggingface_hub import constants  # noqa: PLC0415 - loads on use
    from senselab_core.runtime.revision import cache_root  # noqa: PLC0415 - as above

    old = Path.home()
    tools = [environment.get("PATH", os.defpath), old / ".local" / "bin", old / ".cargo" / "bin", old / ".pixi" / "bin"]
    kept = {k: v for k, v in environment.items() if k not in CACHE_VARIABLES}
    kept.setdefault("UV_CACHE_DIR", str(Path(environment.get("XDG_CACHE_HOME") or old / ".cache") / "uv"))
    data = Path(environment.get("XDG_DATA_HOME") or old / ".local" / "share")
    kept.setdefault("UV_PYTHON_INSTALL_DIR", str(data / "uv" / "python"))
    kept.setdefault("HF_TOKEN_PATH", constants.HF_TOKEN_PATH)
    return {
        **kept,
        "PATH": os.pathsep.join(map(str, tools)),
        "SENSELAB_CACHE": str(cache_root()),
        "HOME": str(home),
        "HF_HOME": str(home / "hf"),
        "TMPDIR": str(home / "tmp"),
    }


def check(  # noqa: PLR0913 - a case, and where to run it
    task: TaskSpec, backend: BackendSpec, model: str | None, asked: Mapping[str, Any], profile: Path, scratch: Path
) -> dict[str, Any]:
    """Run a case each way, `scratch` a new directory, and return what was found by way, empty when nothing was."""
    from huggingface_hub import constants  # noqa: PLC0415 - loads on use
    from senselab._api.packaged import CATALOGUE  # noqa: PLC0415 - as above
    from senselab_core.runtime.profiles import ExecutionProfile  # noqa: PLC0415 - as above

    main = [] if model is None else [CATALOGUE.entry(model).ref]
    refs = [*main, *(c.model for c in backend.companions)]
    idle = {str(c.model) for c in set(backend.companions) - set(_run_by(task, backend, asked))}
    held = ExecutionProfile.load(profile)
    roots = {kind: str(held.env_root(kind)) for kind in held.env_roots}
    run = [sys.executable, __file__, "--answer", backend_label(REGISTRY, backend), "--profile", str(profile)]
    run += ["--asked", json.dumps(asked), *([] if model is None else ["--model", model])]

    def answered(network: str, wrapper: Sequence[str], environment: Mapping[str, str]) -> dict[str, Any]:
        override = json.dumps({"network": network, "env_roots": roots})
        done = _run([*wrapper, *run, "--override", override], environment)
        wrong = {0: None, REFUSED: "refused"}.get(done.returncode, "error")
        return {} if wrong is None else {wrong: done.stdout[-4000:]}

    if wrong := answered("online", [], os.environ):
        return {"usual": wrong}
    ways = {
        "online": ["unshare", "--map-root-user", "strace", *TRACE],
        "offline": ["unshare", "--map-root-user", "--net", "--mount", "sh", "-c", ISOLATE, "sh"],
    }
    found: dict[str, dict[str, Any]] = {}
    for network, wrapper in ways.items():
        home, trace = scratch / network, scratch / f"{network}.trace"
        (home / "tmp").mkdir(parents=True)
        if missing := linked(refs, Path(constants.HF_HOME), home / "hf"):
            return {network: {"not_kept": [str(ref) for ref in missing]}}
        wrong = answered(network, [*wrapper, str(trace)], new_home(os.environ, home))
        with trace.open(errors="replace") if trace.is_file() else open(os.devnull) as lines:
            by_way = judged(opened(lines), refs, home)
        repos, weights = added(home)
        by_way["repos"], by_way["made"] = repos, sorted({*by_way["made"], *weights})
        by_way["not_opened"] = [ref for ref in by_way["not_opened"] if ref not in idle]
        found[network] = {**by_way, **wrong}
    return compared(found["online"], found["offline"])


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
    parser.add_argument("--override", type=json.loads, default={}, help=argparse.SUPPRESS)
    parser.add_argument("--asked", type=json.loads, default={}, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.answer:
        return answer(args.answer, args.model, args.asked, args.profile, args.override)
    from senselab_core.runtime.hardware import probe_hardware, visible_gpus  # noqa: PLC0415 - as the command above

    has_gpu = bool(visible_gpus(probe_hardware()))
    report: dict[str, dict[str, Any]] = {}
    skipped: list[str] = []

    def write(complete: bool) -> None:
        if args.out:
            args.out.write_text(json.dumps(recorded(report, skipped, complete), indent=1) + "\n")

    write(complete=False)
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
        shown = {way: {k: v for k, v in found.items() if k != "large"} for way, found in report[name].items()}
        print(f"{name}: {'FAILED' if failed(report[name]) else 'ok'} {json.dumps(shown)}", flush=True)
        write(complete=False)
    write(complete=True)
    print(NOT_COVERED)
    if skipped:
        print(f"skipped, as they need a GPU and there is none: {', '.join(skipped)}")
    listed = to_read(report)
    print(f"{len(listed)} large files of no declared model were opened; read whether one is a model:")
    for file in listed:
        print(f"  {file['bytes']:>12} {file['file']} ({', '.join(file['cases'])})")
    return exit_code(report, skipped)


def to_read(report: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> list[dict[str, Any]]:
    """Return each large file the cases of `report` list, once, the largest first, with its cases."""
    files: dict[str, dict[str, Any]] = {}
    for name, found in report.items():
        for path, size in {k: v for by_way in found.values() for k, v in by_way.get("large", {}).items()}.items():
            files.setdefault(path, {"file": path, "bytes": size, "cases": []})["cases"].append(name)
    return sorted(files.values(), key=lambda file: (-file["bytes"], file["file"]))


def recorded(
    report: Mapping[str, Mapping[str, Mapping[str, Any]]], skipped: Sequence[str], complete: bool
) -> dict[str, Any]:
    """Return the report's document; `complete` is false in one the script had not finished."""
    cases = {n: {w: {k: v for k, v in f.items() if k != "large"} for w, f in by.items()} for n, by in report.items()}
    listed = to_read(report)
    head = {"complete": complete, "covers": NOT_COVERED, "skipped": list(skipped)}
    return {**head, "cases": cases, "to_read_count": len(listed), "to_read": listed}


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
