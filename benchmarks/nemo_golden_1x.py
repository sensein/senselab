"""Write the 1.x Sortformer turns and Canary-Qwen transcripts of 16 kHz inputs, the goldens of two backends.

`audio.diarize` (`sortformer`) and `audio.speech_to_text` (`canary-qwen`) meet them.

Usage, in the environment of a synced 1.x checkout of alpha `c4bb902b71725dd758dfad92b9f6fc182c71fef6`::

    python benchmarks/nemo_golden_1x.py OUT.json ARCHIVE COUNT KIND MODEL REVISION DEVICE \
        [--pin ID REVISION]... [--inputs FILE]

Each of the first `COUNT` utterances of the LibriSpeech tarball `ARCHIVE`, or each input of `--inputs FILE` (a JSON list
of `{"id", "samples"}`, the samples as below), is processed alone, by `diarize_audios_with_nvidia_sortformer` for `KIND`
`diarize` and by `CanaryQwenASR.transcribe_with_canary_qwen` for `asr`, on `DEVICE` (`cpu` or `cuda`) with the model
`MODEL` at `REVISION`. The record holds each input's samples as the hex of little-endian float64 and the 1.x result:
the turns as `(speaker, start, end)`, or the text. 1.x runs NeMo in a subprocess env of its own, so the record names no
dtype: both sides take the library's default, which the 2.x env test reads from the loaded model.

1.x loads the Sortformer model and Canary-Qwen's tokenizer (`Qwen/Qwen3-1.7B`) by their `main` ref, offline. The run
therefore gets a job-private Hugging Face home whose `main` of `MODEL` and of each `--pin` repository is that commit and
which holds that snapshot alone; a snapshot not yet in the default cache is fetched by its commit first. The record's
`resolved` is the commit each `main` resolved to in 1.x's own resolver.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy
import torch
from golden_1x import RATE, hex_of, private_hf_home, utterances

KINDS = ("diarize", "asr")
FILES = {
    "nvidia/diar_sortformer_4spk-v1": ["*.nemo"],
    "nvidia/canary-qwen-2.5b": ["config.json", "model.safetensors"],
    "Qwen/Qwen3-1.7B": ["config.json", "merges.txt", "tokenizer.json", "tokenizer_config.json", "vocab.json"],
}
"""The files of each repository 1.x reads."""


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


def _inputs(path: Path) -> list[tuple[str, numpy.ndarray]]:
    return [
        (item["id"], numpy.frombuffer(bytes.fromhex(item["samples"]), dtype="<f8").astype(numpy.float32))
        for item in json.loads(path.read_text())
    ]


def main(  # noqa: PLR0913 - the output, the archive and count, what to run and on, the pins and the inputs
    out: Path,
    archive: Path,
    count: int,
    kind: str,
    model_id: str,
    revision: str,
    device: str,
    pins: dict[str, str],
    inputs: Path | None,
) -> None:
    """Process the inputs with 1.x and write the records to `out`."""
    resolved = _bind({model_id: revision, **pins})
    given = _inputs(inputs) if inputs else utterances(archive, count)
    from senselab.audio.data_structures import Audio  # noqa: PLC0415 - 1.x
    from senselab.utils.data_structures import DeviceType  # noqa: PLC0415 - 1.x

    items = []
    for name, samples in given:
        audio = Audio(waveform=torch.from_numpy(samples)[None, :], sampling_rate=RATE)
        run = _diarize if kind == "diarize" else _asr
        items.append({"id": name, "samples": hex_of(samples), **run(audio, model_id, revision, DeviceType(device))})
    record = {
        "kind": kind,
        "model": model_id,
        "revision": revision,
        "device": device,
        "dtype": None,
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
    parser.add_argument("--inputs", type=Path)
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
        arguments.inputs,
    )
