"""What the 1.x golden scripts share: float32 loads, the recorded dtype, hex records and LibriSpeech utterances.

A golden script runs in the environment of a synced 1.x checkout and imports this module from its own directory.
"""

import io
import os
import re
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Mapping, MutableMapping, Sequence
from pathlib import Path
from typing import Any

import numpy
import torch

RATE = 16_000


def float32_loads(auto_model: Any) -> None:  # noqa: ANN401 - the transformers `AutoModel` class
    """Make `auto_model.from_pretrained` load float32 weights, as 2.x does, not the checkpoint's own dtype."""
    original = auto_model.from_pretrained

    def load(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - the third-party signature
        return original(*args, **{**kwargs, "dtype": torch.float32})

    auto_model.from_pretrained = load


def loaded_dtype(models: Mapping[str, Any]) -> str:
    """Return the one dtype of the loaded `models`.

    Raises:
        ValueError: when no model is loaded or they differ in dtype.
    """
    kinds = {str(m.dtype) for m in models.values()}
    if len(kinds) != 1:
        raise ValueError(f"expected one model dtype, found {sorted(kinds)}")
    return kinds.pop()


def hex_of(values: Any) -> str:  # noqa: ANN401 - an array or a tensor
    """Return `values` as the hex of little-endian float64, so every digit survives."""
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().numpy()
    return numpy.asarray(values, dtype="<f8").tobytes().hex()


def utterances(archive: Path, count: int) -> list[tuple[str, numpy.ndarray]]:
    """Return the first `count` utterances of the LibriSpeech `archive` as `(name, 16 kHz samples)`."""
    import soundfile  # noqa: PLC0415 - read only here

    found: list[tuple[str, numpy.ndarray]] = []
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            handle = tar.extractfile(member) if member.name.endswith(".flac") else None
            if handle is None:
                continue
            samples, rate = soundfile.read(io.BytesIO(handle.read()), dtype="float32")
            assert rate == RATE, f"{member.name} is at {rate} Hz"
            found.append((Path(member.name).stem, samples))
            if len(found) == count:
                break
    return found


def first_per_speaker(archive: Path, count: int) -> list[tuple[str, numpy.ndarray]]:
    """Return the first utterance of each of the first `count` distinct speakers of the LibriSpeech `archive`.

    A name is `speaker-chapter-utterance`.

    Raises:
        ValueError: the archive holds fewer than `count` speakers.
    """
    import soundfile  # noqa: PLC0415 - read only here

    found: dict[str, tuple[str, numpy.ndarray]] = {}
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            name = Path(member.name).stem
            handle = tar.extractfile(member) if member.name.endswith(".flac") else None
            if handle is None or name.split("-")[0] in found:
                continue
            samples, rate = soundfile.read(io.BytesIO(handle.read()), dtype="float32")
            assert rate == RATE, f"{member.name} is at {rate} Hz"
            found[name.split("-")[0]] = (name, samples)
            if len(found) == count:
                break
    if len(found) < count:
        raise ValueError(f"{archive} holds {len(found)} speakers, not {count}")
    return list(found.values())


def utterances_by_speaker(archive: Path, speakers: int, per_speaker: int) -> dict[str, list[tuple[str, numpy.ndarray]]]:
    """Return the first `per_speaker` utterances of each of the first `speakers` distinct speakers of the `archive`.

    A name is `speaker-chapter-utterance`; the archive lists a speaker's utterances together.

    Raises:
        ValueError: the archive holds fewer speakers, or a speaker fewer utterances, than asked.
    """
    import soundfile  # noqa: PLC0415 - read only here

    found: dict[str, list[tuple[str, numpy.ndarray]]] = {}
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            name = Path(member.name).stem
            speaker = name.split("-")[0]
            handle = tar.extractfile(member) if member.name.endswith(".flac") else None
            if handle is None or (speaker not in found and len(found) == speakers):
                continue
            if len(found.get(speaker, [])) == per_speaker:
                continue
            samples, rate = soundfile.read(io.BytesIO(handle.read()), dtype="float32")
            assert rate == RATE, f"{member.name} is at {rate} Hz"
            found.setdefault(speaker, []).append((name, samples))
            if len(found) == speakers and all(len(v) == per_speaker for v in found.values()):
                break
    if len(found) < speakers or any(len(v) < per_speaker for v in found.values()):
        raise ValueError(f"{archive} does not hold {per_speaker} utterances of each of {speakers} speakers")
    return found


def private_hf_home(root: Path, hub: Path, pins: Mapping[str, str]) -> Path:
    """Return a Hugging Face home under `root` whose `main` of each repository in `pins` is its pinned commit.

    `hub` is the cache the snapshots are in. Each repository of the private home holds the pinned snapshot alone, so a
    load by `main` reads exactly the pin, with no network.

    Raises:
        FileNotFoundError: a pinned snapshot is not in `hub`.
    """
    for repo, sha in pins.items():
        source = hub / f"models--{repo.replace('/', '--')}"
        if not (source / "snapshots" / sha).is_dir():
            raise FileNotFoundError(f"{repo} at {sha} is not in {hub}")
        target = root / "hub" / source.name
        (target / "snapshots").mkdir(parents=True)
        (target / "refs").mkdir()
        (target / "blobs").symlink_to(source / "blobs")
        (target / "snapshots" / sha).symlink_to(source / "snapshots" / sha)
        (target / "refs" / "main").write_text(sha)
    return root


def bind_private_hf_home(pins: Mapping[str, str], files: Mapping[str, Sequence[str]] | None = None) -> dict[str, str]:
    """Point this process at a private Hugging Face home whose `main` of each repository in `pins` is its commit.

    A snapshot missing from the default cache is fetched first by its commit, in another interpreter, so no process
    here reads a ref. `files` names, per repository, the patterns of the files to fetch; with none, the whole
    repository. Call it before 1.x's `senselab` or `huggingface_hub` is imported. Return the commit each `main`
    resolves to in 1.x's own resolver.
    """
    code = (
        "import sys\n"
        "from huggingface_hub import constants, snapshot_download\n"
        "print(constants.HF_HUB_CACHE)\n"
        "for spec in sys.argv[1:]:\n"
        "    repo, sha, *patterns = spec.split(',')\n"
        "    snapshot_download(repo, revision=sha, allow_patterns=patterns or None)\n"
    )
    specs = [",".join([repo, sha, *(files or {}).get(repo, ())]) for repo, sha in pins.items()]
    done = subprocess.run([sys.executable, "-c", code, *specs], check=True, capture_output=True, text=True)  # noqa: S603
    home = private_hf_home(Path(tempfile.mkdtemp(prefix="golden-hf-")), Path(done.stdout.splitlines()[0]), pins)
    os.environ.update({"HF_HOME": str(home), "HF_HUB_CACHE": str(home / "hub"), "HF_HUB_OFFLINE": "1"})
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from senselab.utils.dependencies import resolve_model  # noqa: PLC0415 - 1.x, after the home is set

    return {repo: str(resolve_model(repo, "main")[0]) for repo in pins}


def offline_load_of(hub_cache: Path, model_id: str, commit: str, environ: MutableMapping[str, str]) -> None:
    """Let an offline pyannote 3 load of `model_id` find `commit`, staged in `hub_cache`, through `environ`.

    pyannote 3 reads `PYANNOTE_CACHE`, not the hub cache, and loads the ref `main`; this points the first at the hub
    cache and makes `refs/main` of the model name `commit`.

    Raises:
        ValueError: `commit` is not a 40-hex commit.
    """
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError(f"refs/main is pinned to a 40-hex commit, not {commit!r}")
    ref = hub_cache / f"models--{model_id.replace('/', '--')}" / "refs" / "main"
    ref.parent.mkdir(parents=True, exist_ok=True)
    staged = ref.with_name(f"main.{commit}.tmp")
    staged.write_text(commit)
    staged.replace(ref)
    environ["PYANNOTE_CACHE"] = str(hub_cache)


def require_worker_device(device: str, cuda_available: bool) -> None:
    """Refuse a reference worker whose torch sees cuda unless `device` is `cuda`, so a recorded device is the one used.

    Raises:
        RuntimeError: `device` is `cuda` and torch cannot use it (1.x workers fall back to cpu silently), or
            `device` is `cpu` and it can.
    """
    if cuda_available != (device == "cuda"):
        raise RuntimeError(
            f"the reference worker is asked for {device} and torch.cuda.is_available() is {cuda_available}"
        )


def utterance_texts(archive: Path, names: Sequence[str]) -> dict[str, str]:
    """Return the reference text of each utterance in `names`, read from the chapter transcripts of the `archive`.

    A name is `speaker-chapter-utterance`.

    Raises:
        ValueError: a name has no transcript in the archive.
    """
    chapters = {name.rsplit("-", 1)[0] for name in names}
    found: dict[str, str] = {}
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            handle = tar.extractfile(member) if member.name.endswith(".trans.txt") else None
            if handle is None or Path(member.name).name.removesuffix(".trans.txt") not in chapters:
                continue
            for line in handle.read().decode("utf-8").splitlines():
                name, text = line.split(" ", 1)
                found[name] = text
    missing = [name for name in names if name not in found]
    if missing:
        raise ValueError(f"{archive} holds no transcript of {missing}")
    return {name: found[name] for name in names}
