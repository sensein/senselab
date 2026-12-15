"""Write the 1.x SSL embeddings of LibriSpeech utterances: the goldens `audio.embeddings` (`transformers`) meets.

Usage, in the environment of a synced 1.x checkout::

    python benchmarks/ssl_embeddings_golden_1x.py OUT.json ARCHIVE COUNT MODEL REVISION DEVICE

Each of the first `COUNT` utterances of the LibriSpeech tarball `ARCHIVE` is embedded alone by
`extract_ssl_embeddings_from_audios` on `DEVICE` (`cpu` or `cuda`). The record holds its 16 kHz samples, the frame
count of the 1.x tensor `(layers, frames, hidden)` and the mean over frames of its last layer, both as the hex of
little-endian float64 so every digit survives. The model loads float32, as 2.x does, and the record names its dtype.
"""

import argparse
import io
import json
import tarfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, NamedTuple

import numpy
import torch

RATE = 16_000


class HFModelPin(NamedTuple):
    """A hub model and the 40-hex commit it is loaded at."""

    id: str
    revision: str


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


def _hex(values: Any) -> str:  # noqa: ANN401 - an array or a tensor
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().numpy()
    return numpy.asarray(values, dtype="<f8").tobytes().hex()


def _utterances(archive: Path, count: int) -> list[tuple[str, numpy.ndarray]]:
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


def main(out: Path, archive: Path, count: int, model: HFModelPin, device: str) -> None:
    """Embed `count` utterances of `archive` with 1.x and write the records to `out`."""
    from transformers import AutoModel

    from senselab.audio.data_structures import Audio
    from senselab.audio.tasks.ssl_embeddings import extract_ssl_embeddings_from_audios
    from senselab.audio.tasks.ssl_embeddings.self_supervised_features import SSLEmbeddingsFactory
    from senselab.utils.data_structures import DeviceType, HFModel

    float32_loads(AutoModel)
    spec = HFModel(path_or_uri=model.id, revision=model.revision)
    items = []
    for name, samples in _utterances(archive, count):
        audio = Audio(waveform=torch.from_numpy(samples)[None, :], sampling_rate=RATE)
        states = extract_ssl_embeddings_from_audios([audio], spec, device=DeviceType(device))[0]
        last = states[-1].double().cpu()
        items.append(
            {
                "id": name,
                "samples": _hex(samples),
                "frames": int(last.shape[0]),
                "vector": _hex(last.mean(dim=0)),
            }
        )
    out.write_text(
        json.dumps(
            {
                "model": model.id,
                "revision": model.revision,
                "device": device,
                "dtype": loaded_dtype(SSLEmbeddingsFactory._model),
                "items": items,
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("count", type=int)
    parser.add_argument("model")
    parser.add_argument("revision")
    parser.add_argument("device", choices=("cpu", "cuda"))
    arguments = parser.parse_args()
    main(
        arguments.out,
        arguments.archive,
        arguments.count,
        HFModelPin(arguments.model, arguments.revision),
        arguments.device,
    )
