"""What the 1.x golden scripts share: float32 loads, the recorded dtype, hex records and LibriSpeech utterances.

A golden script runs in the environment of a synced 1.x checkout and imports this module from its own directory.
"""

import io
import re
import tarfile
from collections.abc import Mapping, MutableMapping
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
