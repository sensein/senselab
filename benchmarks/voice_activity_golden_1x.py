"""Write the 1.x voice segments of two-speaker LibriSpeech recordings, the golden of `pipelines.voice_activity`.

Usage, in the environment of a synced 1.x checkout of alpha `c4bb902b71725dd758dfad92b9f6fc182c71fef6`::

    python benchmarks/voice_activity_golden_1x.py OUT.json ARCHIVE COUNT MODEL REVISION DEVICE

Recording `i` of the first `COUNT` is the first utterance of the `i`th distinct speaker of the LibriSpeech tarball
`ARCHIVE` and that of the next speaker, 16 kHz mono: one after the other for `i` 0 (`a+b`), and for every other `i`
overlapped by `OVERLAP_S` seconds and summed (`a~b`), so that the speakers' turns touch. Each is processed alone by
`detect_human_voice_activity_in_audios` with its default model, on `DEVICE` (`cpu` or `cuda`). The record holds each
recording's samples as the hex of little-endian float64 and the `(start_s, end_s)` of each segment 1.x returned.

1.x loads the model by its `main` ref. The run therefore gets a job-private Hugging Face home whose `main` of `MODEL` is
`REVISION` and which holds that snapshot alone. The record's `resolved` is the commit `main` resolved to in 1.x's own
resolver, and its `device` the device the run was placed on.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy
import torch
from golden_1x import RATE, bind_private_hf_home, first_per_speaker, hex_of, require_worker_device

OVERLAP_S = 1
"""The seconds by which the second utterance of an overlapped recording starts before the first ends."""


def _mixed(head: numpy.ndarray, tail: numpy.ndarray, overlap: int) -> numpy.ndarray:
    """Return `head` then `tail`, the last `overlap` samples of `head` summed with the first of `tail`."""
    mixed = numpy.zeros(head.size + tail.size - overlap, dtype=numpy.float32)
    mixed[: head.size] += head
    mixed[head.size - overlap :] += tail
    return mixed


def main(  # noqa: PLR0913 - the output, the archive and count, the model and its revision, and the device
    out: Path, archive: Path, count: int, model_id: str, revision: str, device: str
) -> None:
    """Process `count` two-speaker recordings of `archive` with 1.x and write the record to `out`."""
    require_worker_device(device, torch.cuda.is_available())
    resolved = bind_private_hf_home({model_id: revision})
    from senselab.audio.data_structures import Audio  # noqa: PLC0415 - 1.x
    from senselab.audio.tasks.voice_activity_detection import detect_human_voice_activity_in_audios  # noqa: PLC0415
    from senselab.utils.data_structures import DeviceType  # noqa: PLC0415 - 1.x

    speakers = first_per_speaker(archive, count + 1)
    items: list[dict[str, Any]] = []
    for i, ((first, head), (second, tail)) in enumerate(zip(speakers, speakers[1:], strict=False)):
        samples = _mixed(head, tail, 0 if i == 0 else OVERLAP_S * RATE)
        audio = Audio(waveform=torch.from_numpy(samples)[None, :], sampling_rate=RATE)
        [lines] = detect_human_voice_activity_in_audios([audio], device=DeviceType(device))
        assert all(line.speaker == "VOICE" for line in lines)
        items.append(
            {
                "id": f"{first}{'+' if i == 0 else '~'}{second}",
                "samples": hex_of(samples),
                "segments": [[line.start, line.end] for line in lines],
            }
        )
    record = {"model": model_id, "revision": revision, "device": device, "resolved": resolved, "items": items}
    out.write_text(json.dumps(record, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("count", type=int)
    parser.add_argument("model")
    parser.add_argument("revision")
    parser.add_argument("device", choices=("cpu", "cuda"))
    arguments = parser.parse_args()
    main(arguments.out, arguments.archive, arguments.count, arguments.model, arguments.revision, arguments.device)
