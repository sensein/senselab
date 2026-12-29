"""Backend `pyfeat` of `video.facial_affect`: py-feat's multitask model behind RetinaFace, in its isolated env."""

from importlib import resources

from pydantic import Field
from senselab_core.kernel.companions import Companion
from senselab_core.kernel.declare import BackendParams, Env

from senselab.device_memory import stated_bytes
from senselab.video.backend import tile_backend
from senselab.video.tasks.facial_affect.pyfeat import DETECTOR, MODEL_ID, WORKER_MODULE
from senselab.video.tasks.facial_affect.settings import SETTINGS_SOURCE, AffectSettings, packaged_settings

MEMORY_FILE = "data/device_memory/facial_affect_pyfeat.yaml"


class PyfeatParams(BackendParams):
    """Backend params of `pyfeat`: `settings`, the packaged ones unless given."""

    settings: AffectSettings = Field(default_factory=packaged_settings)


@tile_backend(
    "video.facial_affect",
    WORKER_MODULE,
    SETTINGS_SOURCE,
    MEMORY_FILE,
    imported=("senselab.stand_ins",),
    name="pyfeat",
    version="4",
    stack="pyfeat",
    env=Env.isolated("pyfeat"),
    models=(MODEL_ID,),
    companions=(Companion(role=DETECTOR, model="py-feat/retinaface_r34@15191e03665fbf49e7610a1aee8d643f8a9119ca"),),
    devices=("cuda", "cpu"),
    precision={"cuda": "float32/tf32-conv", "cpu": "float32"},
    params=PyfeatParams,
    device_memory_bytes=stated_bytes(resources.files("senselab").joinpath(MEMORY_FILE)),
)
class Pyfeat:
    """RetinaFace, then the multitask model on each face; the tiles of one item are batched, items never."""
