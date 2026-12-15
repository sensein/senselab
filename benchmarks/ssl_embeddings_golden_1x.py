"""Write the 1.x SSL embeddings of LibriSpeech utterances: the goldens `audio.embeddings` (`transformers`) meets.

Usage, in the environment of a synced 1.x checkout::

    python benchmarks/ssl_embeddings_golden_1x.py OUT.json ARCHIVE COUNT MODEL REVISION DEVICE

Each of the first `COUNT` utterances of the LibriSpeech tarball `ARCHIVE` is embedded alone by
`extract_ssl_embeddings_from_audios` on `DEVICE` (`cpu` or `cuda`). The record holds its 16 kHz samples, the frame
count of the 1.x tensor `(layers, frames, hidden)` and the mean over frames of its last layer, both as the hex of
little-endian float64 so every digit survives.
"""

import argparse
import io
import json
import tarfile
from pathlib import Path
from typing import Any, NamedTuple

import numpy
import torch

RATE = 16_000


class HFModelPin(NamedTuple):
    """A hub model and the 40-hex commit it is loaded at."""

    id: str
    revision: str


def _hex(values: Any) -> str:  # noqa: ANN401 - an array or a tensor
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
    from senselab.audio.data_structures import Audio
    from senselab.audio.tasks.ssl_embeddings import extract_ssl_embeddings_from_audios
    from senselab.utils.data_structures import DeviceType, HFModel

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
        json.dumps({"model": model.id, "revision": model.revision, "device": device, "items": items}, indent=1)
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
