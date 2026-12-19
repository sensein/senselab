"""Write the 1.x SSL embeddings of LibriSpeech utterances: the goldens `audio.embeddings` (`transformers`) meets.

Usage, in the environment of a synced 1.x checkout::

    python benchmarks/ssl_embeddings_golden_1x.py OUT.json ARCHIVE COUNT MODEL REVISION DEVICE

Each of the first `COUNT` utterances of the LibriSpeech tarball `ARCHIVE` is embedded alone by
`extract_ssl_embeddings_from_audios` on `DEVICE` (`cpu` or `cuda`). The record holds its 16 kHz samples and the frame
count of the 1.x tensor `(layers, frames, hidden)` and the mean over frames of its last layer, as the hex of
little-endian float64 so every digit survives. The whole tensor is the float32 `.npy` file `states_file`, beside `OUT`.

1.x loads the model by its `main` ref. The run therefore gets a job-private Hugging Face home whose `main` of `MODEL` is
`REVISION` and which holds that snapshot alone. The model loads float32, as 2.x does, and runs with TF32 off: 1.x's
speechbrain turns it on at import unless its `allow_tf32` quirk is disabled, so the quirk is disabled before any import
and the flags are cleared after them. The record's `resolved` is the commit `main` resolved to in 1.x's own resolver,
`dtype` the loaded model's, `device` the device the run was placed on, `tf32` the flags the passes ran under and
`quirks_disabled` the speechbrain quirks switched off.
"""

import argparse
import json
import os
from pathlib import Path

QUIRKS = "SB_DISABLE_QUIRKS"
os.environ[QUIRKS] = ",".join(filter(None, [os.environ.get(QUIRKS), "allow_tf32"]))

import numpy  # noqa: E402 - after the quirk is disabled
import torch  # noqa: E402
from golden_1x import (  # noqa: E402
    RATE,
    bind_private_hf_home,
    float32_loads,
    hex_of,
    loaded_dtype,
    require_worker_device,
    utterances,
)

FILES = {
    "facebook/wav2vec2-base": ["config.json", "preprocessor_config.json", "pytorch_model.bin"],
    "openai/whisper-large-v3": ["config.json", "preprocessor_config.json", "model.safetensors"],
}
"""The files of each repository 1.x reads; another repository is fetched whole."""


def main(  # noqa: PLR0913 - the output, the archive and count, the model and its revision, and the device
    out: Path, archive: Path, count: int, model_id: str, revision: str, device: str
) -> None:
    """Embed `count` utterances of `archive` with 1.x and write the record to `out`."""
    require_worker_device(device, torch.cuda.is_available())
    resolved = bind_private_hf_home({model_id: revision}, FILES)
    from transformers import AutoModel  # noqa: PLC0415 - after the home is set

    from senselab.audio.data_structures import Audio  # noqa: PLC0415 - 1.x
    from senselab.audio.tasks.ssl_embeddings import extract_ssl_embeddings_from_audios  # noqa: PLC0415 - 1.x
    from senselab.audio.tasks.ssl_embeddings.self_supervised_features import SSLEmbeddingsFactory  # noqa: PLC0415
    from senselab.utils.data_structures import DeviceType, HFModel  # noqa: PLC0415 - 1.x

    float32_loads(AutoModel)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    spec = HFModel(path_or_uri=model_id, revision=revision)
    items = []
    for name, samples in utterances(archive, count):
        audio = Audio(waveform=torch.from_numpy(samples)[None, :], sampling_rate=RATE)
        states = extract_ssl_embeddings_from_audios([audio], spec, device=DeviceType(device))[0].detach().cpu()
        file = out.with_name(f"{out.stem}-{name}.npy")
        numpy.save(file, states.numpy())
        items.append(
            {
                "id": name,
                "samples": hex_of(samples),
                "frames": int(states.shape[1]),
                "vector": hex_of(states[-1].double().mean(dim=0)),
                "states_file": file.name,
                "states_dtype": str(states.dtype),
            }
        )
    record = {
        "model": model_id,
        "revision": revision,
        "device": device,
        "resolved": resolved,
        "dtype": loaded_dtype(SSLEmbeddingsFactory._model),
        "tf32": {"cudnn": torch.backends.cudnn.allow_tf32, "matmul": torch.backends.cuda.matmul.allow_tf32},
        "quirks_disabled": os.environ[QUIRKS],
        "items": items,
    }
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
