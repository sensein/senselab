"""Write the 1.x classifications of LibriSpeech utterances: the goldens `audio.classify` and `labels.membership` meet.

Usage, in the environment of a synced 1.x checkout at the Task 1 mark::

    python benchmarks/classify_golden_1x.py OUT.json ARCHIVE COUNT KIND MODEL REVISION DEVICE

Each of the first `COUNT` utterances of the LibriSpeech tarball `ARCHIVE` is classified alone, by `classify_audios`
over windows of `WIN_S` every `HOP_S` for `KIND` `ast`, by `classify_audios` with `"yamnet"` for `yamnet`, and by
`classify_emotions_from_speech` over the whole audio for `emotion`, on `DEVICE` (`cpu` or `cuda`; ignored by YAMNet).
A hub model loads float32, as 2.x does, and the record names its dtype. The record holds each utterance's 16 kHz
samples as the hex of little-endian float64, and per window its span in seconds and every label's score, and the
`top_label` and `top_k_labels` (k = `TOP_K`) of each window.
"""

import argparse
import io
import json
import tarfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy
import torch

RATE = 16_000
WIN_S = 2.0
HOP_S = 1.0
TOP_K = 3
ALL_LABELS = 100_000
"""A `top_k` past every model's label count, so each window keeps all of them."""
KINDS = ("ast", "yamnet", "emotion")


def float32_loads(auto_model: Any) -> None:  # noqa: ANN401 - the transformers `AutoModel` class
    """Make `auto_model.from_pretrained` load float32 weights, as 2.x does, not the checkpoint's own dtype."""
    original = auto_model.from_pretrained

    def load(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - the third-party signature
        return original(*args, **{**kwargs, "dtype": torch.float32})

    auto_model.from_pretrained = load


def loaded_dtype(pipelines: Mapping[str, Any]) -> str | None:
    """Return the one dtype of the models of the loaded `pipelines`, None for none (YAMNet loads no torch model).

    Raises:
        ValueError: when the models differ in dtype.
    """
    kinds = {str(p.model.dtype) for p in pipelines.values()}
    if len(kinds) > 1:
        raise ValueError(f"expected one model dtype, found {sorted(kinds)}")
    return kinds.pop() if kinds else None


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


def _windows(kind: str, audio: Any, model: Any, device: Any) -> list[dict[str, Any]]:  # noqa: ANN401 - 1.x objects
    """Return the 1.x windows of `audio`: `start`, `end` and `label_scores` `[{label: score}, ...]`."""
    from senselab.audio.tasks.classification.api import classify_audios  # noqa: PLC0415 - 1.x
    from senselab.audio.tasks.classification.speech_emotion_recognition.api import (  # noqa: PLC0415 - 1.x
        classify_emotions_from_speech,
    )

    if kind == "yamnet":
        return classify_audios([audio], "yamnet", top_k=ALL_LABELS)[0]  # type: ignore[no-any-return]
    if kind == "ast":
        return classify_audios(  # type: ignore[no-any-return]
            [audio], model, device=device, win_length=WIN_S, hop_length=HOP_S, top_k=ALL_LABELS
        )[0]
    result = classify_emotions_from_speech([audio], model, device=device)[0]
    seconds = audio.waveform.shape[-1] / RATE
    return [
        {"start": 0.0, "end": seconds, "label_scores": [{k: float(v)} for k, v in zip(result.labels, result.scores)]}
    ]


def main(  # noqa: PLR0913 - the output, the archive and count, and what to classify with and on
    out: Path, archive: Path, count: int, kind: str, model_id: str, revision: str, device: str
) -> None:
    """Classify `count` utterances of `archive` with 1.x and write the records to `out`."""
    from transformers import AutoModelForAudioClassification

    from senselab.audio.data_structures import Audio
    from senselab.audio.tasks.classification.huggingface import HuggingFaceAudioClassifier
    from senselab.audio.tasks.classification.label_scores import top_label
    from senselab.audio.tasks.classification.level_probe import top_k_labels
    from senselab.utils.data_structures import DeviceType, HFModel

    float32_loads(AutoModelForAudioClassification)
    model = None if kind == "yamnet" else HFModel(path_or_uri=model_id, revision=revision)
    items = []
    for name, samples in _utterances(archive, count):
        audio = Audio(waveform=torch.from_numpy(samples)[None, :], sampling_rate=RATE)
        windows = _windows(kind, audio, model, DeviceType(device))
        items.append(
            {
                "id": name,
                "samples": _hex(samples),
                "windows": [
                    {
                        "start": w["start"],
                        "end": w["end"],
                        "label_scores": [[next(iter(d)), next(iter(d.values()))] for d in w["label_scores"]],
                        "top_label": list(top_label(w) or []),
                        "top_k_labels": list(top_k_labels(w, TOP_K)),
                    }
                    for w in windows
                ],
            }
        )
    out.write_text(
        json.dumps(
            {
                "kind": kind,
                "model": model_id,
                "revision": revision,
                "device": device,
                "dtype": loaded_dtype(HuggingFaceAudioClassifier._pipelines),
                "win_length": WIN_S if kind == "ast" else None,
                "hop_length": HOP_S if kind == "ast" else None,
                "top_k": TOP_K,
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
