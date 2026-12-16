"""Write the 1.x Qwen3-ASR transcripts and the word times of the Qwen3 and MMS aligners, the goldens of three backends.

`audio.speech_to_text` (`qwen-asr`) and `audio.align` (`qwen-aligner`, `mms`) meet them.

Usage, in the environment of a synced 1.x checkout of alpha `c4bb902b71725dd758dfad92b9f6fc182c71fef6`::

    python benchmarks/align_golden_1x.py OUT.json ARCHIVE COUNT KIND MODEL REVISION DEVICE [--pin ID REVISION]...

Each of the first `COUNT` utterances of the LibriSpeech tarball `ARCHIVE` is processed alone on `DEVICE` (`cpu` or
`cuda`) with the model `MODEL` at `REVISION`: for `KIND` `asr` by `QwenASR.transcribe_with_qwen` with word times, the
companion aligner being the `--pin` of `Qwen/Qwen3-ForcedAligner-0.6B`; for `align-qwen` by `QwenASR.align_with_qwen`;
for `align-mms` by `align_transcriptions` with MMS-1B-All. The aligners place the utterance's reference words. The
record holds each input's samples as the hex of little-endian float64, its reference text, and the 1.x words as
`(text, start_s, end_s)`.

1.x loads each model by its `main` ref. The run therefore gets a job-private Hugging Face home whose `main` of `MODEL`
and of each `--pin` repository is that commit and which holds that snapshot alone; a snapshot not yet in the default
cache is fetched by its commit first. The record's `resolved` is the commit each `main` resolved to in 1.x's own
resolver, and its `device` the device the run was placed on.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch
from golden_1x import RATE, hex_of, private_hf_home, require_worker_device, utterance_texts, utterances

KINDS = ("asr", "align-qwen", "align-mms")
FILES = {
    "Qwen/Qwen3-ASR-1.7B": ["*.json", "*.safetensors", "merges.txt"],
    "drivendata/pasketti-word": ["*.json", "*.safetensors", "merges.txt"],
    "Qwen/Qwen3-ForcedAligner-0.6B": ["*.json", "*.safetensors", "merges.txt"],
    "facebook/mms-1b-all": ["*.json", "model.safetensors", "adapter.eng.safetensors"],
}
"""The files of each repository 1.x reads."""
ALIGNER = "Qwen/Qwen3-ForcedAligner-0.6B"


def _words(line: Any) -> list[list[Any]]:  # noqa: ANN401 - a 1.x `ScriptLine`
    return [[c.text, c.start, c.end] for c in line.chunks or []]


def _asr(audio: Any, model_id: str, revision: str, device: Any, pins: dict[str, str]) -> dict[str, Any]:  # noqa: ANN401 - 1.x objects
    """Return the 1.x text and word times of `audio`."""
    from senselab.audio.tasks.speech_to_text.qwen import QwenASR  # noqa: PLC0415 - 1.x
    from senselab.utils.data_structures import HFModel  # noqa: PLC0415 - 1.x

    model = HFModel(path_or_uri=model_id, revision=revision)
    [line] = QwenASR.transcribe_with_qwen(
        [audio], model=model, device=device, return_timestamps=True, aligner_revision=pins[ALIGNER]
    )
    return {"text": line.text, "words": _words(line)}


def _align_qwen(audio: Any, text: str, model_id: str, revision: str, device: Any) -> list[list[Any]]:  # noqa: ANN401 - 1.x objects
    """Return the 1.x word times the Qwen3 aligner places for `text` in `audio`."""
    from senselab.audio.tasks.speech_to_text.qwen import QwenASR  # noqa: PLC0415 - 1.x
    from senselab.utils.data_structures import Language, ScriptLine  # noqa: PLC0415 - 1.x

    [[line]] = QwenASR.align_with_qwen(
        [(audio, ScriptLine(text=text), Language(language_code="en"))],
        aligner_model=model_id,
        device=device,
        aligner_revision=revision,
    )
    return _words(line)


def _align_mms(  # noqa: ANN401 - 1.x objects
    audio: Any,  # noqa: ANN401
    text: str,
    model_id: str,
    device: Any,  # noqa: ANN401
) -> tuple[list[list[Any]], list[list[Any]], str]:
    """Return the 1.x word times MMS places for `text` in `audio`, the same words from their own characters, the dtype.

    1.x starts a word where the delimiter before it starts; the words from their own characters span the first
    to the last of their letters, as the words of `align_words_mms_fa` did.
    """
    from senselab.audio.tasks.forced_alignment import forced_alignment  # noqa: PLC0415 - 1.x
    from senselab.utils.data_structures import Language, ScriptLine  # noqa: PLC0415 - 1.x

    forced_alignment._select_device_and_dtype = lambda *a, **k: (device, torch.float32)  # noqa: ARG005
    duration = audio.waveform.shape[-1] / audio.sampling_rate
    [lines] = forced_alignment.align_transcriptions(
        [(audio, ScriptLine(text=text, start=0.0, end=duration), Language(language_code="en"))],
        levels_to_keep={"asr": True, "word": True, "char": True},
        aligner_model=model_id,
    )
    words = [w for sentence in lines[0].chunks or [] for w in sentence.chunks or []]
    [(_, model)] = forced_alignment._ALIGNER_CACHE.values()
    letters = [[c for c in w.chunks or [] if c.text.strip()] for w in words]
    own = [[w.text, min(c.start for c in cs), max(c.end for c in cs)] for w, cs in zip(words, letters) if cs]
    return [[w.text, w.start, w.end] for w in words], own, str(model.dtype)


def _fetch(pins: dict[str, str]) -> Path:
    """Fetch each pinned snapshot missing from the default cache by its commit; return that cache's directory."""
    code = (
        "import sys\n"
        "from huggingface_hub import constants, snapshot_download\n"
        "print(constants.HF_HUB_CACHE)\n"
        "for spec in sys.argv[1:]:\n"
        "    repo, sha, *patterns = spec.split(',')\n"
        "    snapshot_download(repo, revision=sha, allow_patterns=patterns)\n"
    )
    specs = [",".join([repo, sha, *FILES[repo]]) for repo, sha in pins.items()]
    done = subprocess.run([sys.executable, "-c", code, *specs], check=True, capture_output=True, text=True)  # noqa: S603
    return Path(done.stdout.splitlines()[0])


def _bind(pins: dict[str, str]) -> dict[str, str]:
    """Point this process at a private Hugging Face home whose `main` is each pin; return what 1.x resolves them to."""
    home = private_hf_home(Path(tempfile.mkdtemp(prefix="golden-hf-")), _fetch(pins), pins)
    os.environ.update({"HF_HOME": str(home), "HF_HUB_CACHE": str(home / "hub"), "HF_HUB_OFFLINE": "1"})
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from senselab.utils.dependencies import resolve_model  # noqa: PLC0415 - 1.x, after the home is set

    return {repo: str(resolve_model(repo, "main")[0]) for repo in pins}


def main(  # noqa: PLR0913 - the output, the archive and count, what to run and on, and the pins
    out: Path, archive: Path, count: int, kind: str, model_id: str, revision: str, device: str, pins: dict[str, str]
) -> None:
    """Process the first `count` utterances with 1.x and write the records to `out`."""
    require_worker_device(device, torch.cuda.is_available())
    resolved = _bind({model_id: revision, **pins})
    from senselab.audio.data_structures import Audio  # noqa: PLC0415 - 1.x
    from senselab.utils.data_structures import DeviceType  # noqa: PLC0415 - 1.x

    given = utterances(archive, count)
    texts = utterance_texts(archive, [name for name, _ in given])
    placed = DeviceType(device)
    dtype = None
    items = []
    for name, samples in given:
        audio = Audio(waveform=torch.from_numpy(samples)[None, :], sampling_rate=RATE)
        item: dict[str, Any] = {"id": name, "samples": hex_of(samples), "reference": texts[name]}
        if kind == "asr":
            item.update(_asr(audio, model_id, revision, placed, {**pins, model_id: revision}))
        elif kind == "align-qwen":
            item["words"] = _align_qwen(audio, texts[name], model_id, revision, placed)
        else:
            item["words"], item["words_own_characters"], dtype = _align_mms(audio, texts[name], model_id, placed)
        items.append(item)
    record = {
        "kind": kind,
        "model": model_id,
        "revision": revision,
        "device": placed.value,
        "dtype": dtype,
        "resolved": resolved,
        "items": items,
    }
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
    parser.add_argument("--pin", nargs=2, action="append", default=[], metavar=("ID", "REVISION"))
    arguments = parser.parse_args()
    main(
        arguments.out,
        arguments.archive,
        arguments.count,
        arguments.kind,
        arguments.model,
        arguments.revision,
        arguments.device,
        dict(arguments.pin),
    )
