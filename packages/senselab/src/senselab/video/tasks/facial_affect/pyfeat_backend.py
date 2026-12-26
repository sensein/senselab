"""Backend `pyfeat` of `video.facial_affect`: py-feat's multitask model behind RetinaFace, in its isolated env."""

from pydantic import Field
from senselab_core.kernel.declare import BackendParams, Env

from senselab.video.backend import tile_backend
from senselab.video.tasks.facial_affect.pyfeat import MODEL_ID, WORKER_MODULE
from senselab.video.tasks.facial_affect.settings import SETTINGS_SOURCE, AffectSettings, packaged_settings


class PyfeatParams(BackendParams):
    """Backend params of `pyfeat`: `settings`, the packaged ones unless given."""

    settings: AffectSettings = Field(default_factory=packaged_settings)


@tile_backend(
    "video.facial_affect",
    WORKER_MODULE,
    SETTINGS_SOURCE,
    name="pyfeat",
    stack="pyfeat",
    env=Env.isolated("pyfeat"),
    models=(MODEL_ID,),
    devices=("cuda", "cpu"),
    params=PyfeatParams,
)
class Pyfeat:
    """RetinaFace, then the multitask model on each face; the tiles of one item are batched, items never."""
