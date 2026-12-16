"""Write the 1.x Sortformer turns and Canary-Qwen transcripts of LibriSpeech utterances, the goldens of two backends.

`audio.diarize` (`sortformer`) and `audio.speech_to_text` (`canary-qwen`) meet them.

Usage, in the environment of a synced 1.x checkout of alpha `c4bb902b71725dd758dfad92b9f6fc182c71fef6`::

    python benchmarks/nemo_golden_1x.py OUT.json ARCHIVE COUNT KIND MODEL REVISION DEVICE

Each of the first `COUNT` utterances of the LibriSpeech tarball `ARCHIVE` is processed alone, by
`diarize_audios_with_nvidia_sortformer` for `KIND` `diarize` and by `CanaryQwenASR.transcribe_with_canary_qwen` for
`asr`, on `DEVICE` (`cpu` or `cuda`) with the model `MODEL` at `REVISION`. The record holds each utterance's 16 kHz
samples as the hex of little-endian float64 and the 1.x result: the turns as `(speaker, start, end)`, or the text.
1.x runs NeMo in a subprocess env of its own, so the record names no dtype: both sides take the library's default,
which the 2.x env test reads from the loaded model.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from golden_1x import RATE, hex_of, utterances

KINDS = ("diarize", "asr")


def _diarize(audio: Any, model_id: str, revision: str, device: Any) -> dict[str, Any]:  # noqa: ANN401 - 1.x objects
    """Return the 1.x Sortformer turns of `audio`, each `(speaker, start_s, end_s)`."""
    from senselab.audio.tasks.speaker_diarization.nvidia import diarize_audios_with_nvidia_sortformer  # noqa: PLC0415
    from senselab.utils.data_structures import HFModel  # noqa: PLC0415 - 1.x

    model = HFModel(path_or_uri=model_id, revision=revision)
    [lines] = diarize_audios_with_nvidia_sortformer([audio], model=model, device=device)
    return {"turns": [[line.speaker, line.start, line.end] for line in lines]}


def _asr(audio: Any, model_id: str, revision: str, device: Any) -> dict[str, Any]:  # noqa: ANN401 - 1.x objects
    """Return the 1.x Canary-Qwen text of `audio`."""
    from senselab.audio.tasks.speech_to_text.canary_qwen import CanaryQwenASR  # noqa: PLC0415 - 1.x
    from senselab.utils.data_structures import HFModel  # noqa: PLC0415 - 1.x

    model = HFModel(path_or_uri=model_id, revision=revision)
    [line] = CanaryQwenASR.transcribe_with_canary_qwen([audio], model=model, device=device, chunk_strategy="none")
    return {"text": line.text}


def main(out: Path, archive: Path, count: int, kind: str, model_id: str, revision: str, device: str) -> None:  # noqa: PLR0913
    """Process `count` utterances of `archive` with 1.x and write the records to `out`."""
    from senselab.audio.data_structures import Audio  # noqa: PLC0415 - 1.x
    from senselab.utils.data_structures import DeviceType  # noqa: PLC0415 - 1.x

    items = []
    for name, samples in utterances(archive, count):
        audio = Audio(waveform=torch.from_numpy(samples)[None, :], sampling_rate=RATE)
        run = _diarize if kind == "diarize" else _asr
        items.append({"id": name, "samples": hex_of(samples), **run(audio, model_id, revision, DeviceType(device))})
    record = {"kind": kind, "model": model_id, "revision": revision, "device": device, "dtype": None, "items": items}
    out.write_text(json.dumps(record, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("count", type=int)
    parser.add_argument("kind", choices=KINDS)
    parser.add_argument("model")
    parser.add_argument("revision")
    parser.add_argument("device", choices=("cpu", "cuda"))
    arguments = parser.parse_args()
    main(
        arguments.out,
        arguments.archive,
        arguments.count,
        arguments.kind,
        arguments.model,
        arguments.revision,
        arguments.device,
    )
