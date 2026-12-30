"""Backend `lr-asd` of `video.active_speaker`: the LR-ASD network of `pretrain_AVA.model`, in `torch-face`."""

from senselab_core.kernel.declare import Env

from senselab.video.backend import tile_backend
from senselab.video.tasks.active_speaker.lr_asd import WORKER_MODULE

_COMMIT = "1b6dcd2d8fc2895683de6508ec6294ec47d388ca"
MODEL_ID = f"https://raw.githubusercontent.com/Junhua-Liao/LR-ASD/{_COMMIT}/weight/pretrain_AVA.model"
"""The file at a URL with its commit, as `pretrain_AVA.model` is pinned there."""

SETTINGS_SOURCE = "data/active_speaker.yaml"
"""The packaged settings' path under `senselab`, as a declaration's `data_sources` names it."""


@tile_backend(
    "video.active_speaker",
    WORKER_MODULE,
    SETTINGS_SOURCE,
    imported=(
        "senselab.video.tasks.active_speaker.features",
        "senselab.video.tasks.active_speaker.network",
        "senselab.video.tasks.active_speaker.settings",
        "senselab.url_files",
        "senselab.url_weights",
    ),
    name="lr-asd",
    version="1",
    stack="torch-face",
    env=Env.isolated("torch-face"),
    models=(MODEL_ID,),
    devices=("cuda", "cpu"),
    precision={"cuda": "float32/tf32-conv", "cpu": "float32"},
)
class LrAsd:
    """LR-ASD's audio and visual network on tracked face boxes: a speaking score, a logit, for each row."""
