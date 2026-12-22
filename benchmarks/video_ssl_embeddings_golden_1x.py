"""Write the 1.x video SSL embeddings of a clip's frames: the golden `video.embeddings` (`transformers`) meets.

Usage, in the environment of a synced 1.x checkout at the head of PR #646::

    python benchmarks/video_ssl_embeddings_golden_1x.py OUT.json FRAMES.npy CLIPS MODEL REVISION DEVICE \
        RATE PER_CLIP FPS

`FRAMES.npy` holds `(T, H, W, 3)` uint8 RGB frames at `RATE` frames per second, read apart from 1.x. They are embedded
by `extract_ssl_embeddings_from_video` on `DEVICE` (`cpu` or `cuda`) in `CLIPS` consecutive clips of `PER_CLIP` frames
at `fps=FPS`. The record's `items` hold each clip's vector as the hex of little-endian float64, so every digit
survives.

1.x loads the model by its `main` ref. The run therefore gets a job-private Hugging Face home whose `main` of `MODEL` is
`REVISION` and which holds that snapshot alone. The model loads float32, as 2.x does, and the passes run with TF32 off.
The record's `resolved` is the commit `main` resolved to in 1.x's own resolver, `dtype` the loaded model's, `device`
the device the run was placed on, and `tf32` the flags the passes ran under.
"""

import argparse
import json
from pathlib import Path

import numpy
import torch
from golden_1x import bind_private_hf_home, float32_loads, hex_of, require_worker_device

FILES = {
    "facebook/vjepa2-vitl-fpc64-256": ["config.json", "video_preprocessor_config.json", "model.safetensors"],
    "facebook/vjepa2-vitg-fpc64-256": ["config.json", "video_preprocessor_config.json", "model.safetensors"],
}
"""The files of each repository 1.x reads; another repository is fetched whole."""


def main(  # noqa: PLR0913 - the output, the frames and clips, the model and its revision, the device, rate and clip
    out: Path,
    frames: Path,
    clips: int,
    model_id: str,
    revision: str,
    device: str,
    rate: float,
    per_clip: int,
    fps: float,
) -> None:
    """Embed `clips` clips of `frames` with 1.x and write the record to `out`."""
    require_worker_device(device, torch.cuda.is_available())
    resolved = bind_private_hf_home({model_id: revision}, FILES)
    from senselab.video.tasks.ssl_embeddings import extract_ssl_embeddings_from_video  # noqa: PLC0415 - 1.x
    from transformers import AutoModel  # noqa: PLC0415 - after the home is set

    from senselab.utils.data_structures import DeviceType, HFModel  # noqa: PLC0415 - 1.x
    from senselab.video.data_structures import Video  # noqa: PLC0415 - 1.x

    float32_loads(AutoModel)
    loaded: list[torch.dtype] = []
    original = AutoModel.from_pretrained

    def recording(*args, **kwargs):  # type: ignore[no-untyped-def]  # noqa: ANN002, ANN003, ANN202 - the third-party signature
        model = original(*args, **kwargs)
        loaded.append(model.dtype)
        return model

    AutoModel.from_pretrained = recording
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    video = Video(frames=torch.from_numpy(numpy.load(frames)), frame_rate=rate)
    spec = HFModel(path_or_uri=model_id, revision=revision)
    result = extract_ssl_embeddings_from_video(
        video, spec, frames_per_clip=per_clip, fps=fps, pooling="mean", device=DeviceType(device)
    )
    assert result.embeddings.shape[0] == clips, f"1.x made {result.embeddings.shape[0]} clips, not {clips}"
    record = {
        "model": model_id,
        "revision": revision,
        "device": device,
        "resolved": resolved,
        "dtype": str(loaded[0]),
        "tf32": {"cudnn": torch.backends.cudnn.allow_tf32, "matmul": torch.backends.cuda.matmul.allow_tf32},
        "provenance": result.provenance,
        "items": [{"id": f"clip{k}", "vector": hex_of(row)} for k, row in enumerate(result.embeddings)],
    }
    out.write_text(json.dumps(record, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("frames", type=Path)
    parser.add_argument("clips", type=int)
    parser.add_argument("model")
    parser.add_argument("revision")
    parser.add_argument("device", choices=("cpu", "cuda"))
    parser.add_argument("rate", type=float)
    parser.add_argument("per_clip", type=int)
    parser.add_argument("fps", type=float)
    arguments = parser.parse_args()
    main(
        arguments.out, arguments.frames, arguments.clips, arguments.model, arguments.revision, arguments.device,
        arguments.rate, arguments.per_clip, arguments.fps,
    )  # fmt: skip
