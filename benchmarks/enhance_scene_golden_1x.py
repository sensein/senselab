"""Write the 1.x enhanced audio and Brouhaha frames of LibriSpeech utterances, the goldens of two tasks.

`audio.enhance` and `audio.scene_quality` meet them.

Usage, in the environment of a synced 1.x checkout of alpha `c4bb902b71725dd758dfad92b9f6fc182c71fef6`::

    python benchmarks/enhance_scene_golden_1x.py OUT.json ARCHIVE COUNT KIND MODEL REVISION DEVICE SEGMENT_S

Each of the first `COUNT` utterances of the LibriSpeech tarball `ARCHIVE` is processed alone, by `enhance_audios` for
`KIND` `enhance` and by `extract_brouhaha_frames` for `scene`, on `DEVICE` (`cpu` or `cuda`) with the model at
`REVISION`. The record holds each utterance's 16 kHz samples as the hex of little-endian float64 and the 1.x result in
the same form: the enhanced samples, or the `vad`, `snr_db` and `c50_db` frames with their `frame_hop_s`. A SpeechBrain
model loads float32, as 2.x does, and the enhancement record names its dtype. 1.x enhances in segments of
`SEGMENT_S` seconds (its `MAX_DURATION_SECONDS`), the segment of the 2.x run: its `segment_s`, or its budget's.
"""

import argparse
import json
import os
from pathlib import Path
from typing import Any

import torch
from golden_1x import RATE, hex_of, offline_load_of, require_worker_device, utterances

KINDS = ("enhance", "scene")


def _enhance(  # noqa: PLR0913 - the audio, the model and its revision, the device and the segment length
    audio: Any,  # noqa: ANN401 - a 1.x Audio
    model_id: str,
    revision: str,
    device: Any,  # noqa: ANN401 - a 1.x DeviceType
    segment_s: float,
) -> tuple[dict[str, Any], str]:
    """Return the 1.x enhanced samples of `audio` and the dtype of the loaded model."""
    from senselab.audio.tasks.speech_enhancement.api import enhance_audios  # noqa: PLC0415 - 1.x
    from senselab.audio.tasks.speech_enhancement.speechbrain import SpeechBrainEnhancer  # noqa: PLC0415 - 1.x
    from senselab.utils.data_structures import SpeechBrainModel  # noqa: PLC0415 - 1.x

    SpeechBrainEnhancer.MAX_DURATION_SECONDS = segment_s
    model = SpeechBrainModel(path_or_uri=model_id, revision=revision)
    enhanced = enhance_audios([audio], model=model, device=device)[0]
    kinds = {str(next(m.mods.parameters()).dtype) for m in SpeechBrainEnhancer._models.values()}
    assert len(kinds) == 1, f"expected one model dtype, found {sorted(kinds)}"
    return {"enhanced": hex_of(enhanced.waveform[0])}, kinds.pop()


def _scene(audio: Any, model_id: str, revision: str, device: Any) -> dict[str, Any]:  # noqa: ANN401 - 1.x
    """Return the 1.x Brouhaha frames of `audio`, computed on `device` by a worker that is checked to see it."""
    import subprocess  # noqa: PLC0415 - read only here

    from huggingface_hub import constants, snapshot_download  # noqa: PLC0415 - 1.x
    from senselab.utils.cuda_probe import HostCuda, pick_torch_index  # noqa: PLC0415 - 1.x
    from senselab.utils.subprocess_venv import ensure_venv, venv_python  # noqa: PLC0415 - 1.x

    from senselab.audio.tasks.scene_quality import brouhaha as brouhaha_1x  # noqa: PLC0415 - 1.x
    from senselab.audio.tasks.scene_quality.brouhaha import extract_brouhaha_frames  # noqa: PLC0415 - 1.x

    snapshot_download(model_id, revision=revision, token=os.environ.get("HF_TOKEN"))
    offline_load_of(Path(constants.HF_HUB_CACHE), model_id, revision, os.environ)
    ceiling = brouhaha_1x._BROUHAHA_MAX_CUDA_VERSION  # noqa: SLF001 - the newest CUDA its torch pin has wheels for
    host = HostCuda(version=ceiling if device.value == "cuda" else None, source="none", raw="")
    os.environ["SENSELAB_TORCH_INDEX_URL"] = pick_torch_index(host, max_cuda_version=ceiling).url
    venv = ensure_venv(
        brouhaha_1x._BROUHAHA_VENV,  # noqa: SLF001
        brouhaha_1x._BROUHAHA_REQUIREMENTS,  # noqa: SLF001
        python_version=brouhaha_1x._BROUHAHA_PYTHON,  # noqa: SLF001
        max_cuda_version=ceiling,
    )
    probe = subprocess.run(  # noqa: S603 - the venv interpreter 1.x built
        [str(venv_python(venv)), "-c", "import torch; print(torch.cuda.is_available())"],
        capture_output=True,
        text=True,
        check=True,
    )
    worker_cuda = probe.stdout.strip() == "True"
    require_worker_device(device.value, worker_cuda)
    frames = extract_brouhaha_frames([audio], device=device, model_id=model_id, revision=revision)[0]
    assert frames is not None, "1.x returned no Brouhaha frames"
    return {
        "vad": hex_of(frames.vad),
        "snr_db": hex_of(frames.snr_db),
        "c50_db": hex_of(frames.c50_db),
        "frame_hop_s": frames.frame_hop_s,
        "worker_cuda": worker_cuda,
    }


def main(  # noqa: PLR0913 - the output, the archive and count, and what to run and on
    out: Path, archive: Path, count: int, kind: str, model_id: str, revision: str, device: str, segment_s: float
) -> None:
    """Process `count` utterances of `archive` with 1.x and write the records to `out`."""
    from senselab.audio.data_structures import Audio  # noqa: PLC0415 - 1.x
    from senselab.utils.data_structures import DeviceType  # noqa: PLC0415 - 1.x

    dtype = None
    items = []
    for name, samples in utterances(archive, count):
        audio = Audio(waveform=torch.from_numpy(samples)[None, :], sampling_rate=RATE)
        if kind == "enhance":
            result, dtype = _enhance(audio, model_id, revision, DeviceType(device), segment_s)
        else:
            result = _scene(audio, model_id, revision, DeviceType(device))
        items.append({"id": name, "samples": hex_of(samples), **result})
    record = {"kind": kind, "model": model_id, "revision": revision, "device": device, "dtype": dtype, "items": items}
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
    parser.add_argument("segment_s", type=float)
    arguments = parser.parse_args()
    main(
        arguments.out,
        arguments.archive,
        arguments.count,
        arguments.kind,
        arguments.model,
        arguments.revision,
        arguments.device,
        arguments.segment_s,
    )
