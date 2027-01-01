"""Backend `transformers` of `video.track_people`: SAM 3 in the `video-transformers` env."""

from importlib import resources

from pydantic import Field
from senselab_core.kernel.declare import BackendParams, Env

from senselab.device_memory import stated_bytes
from senselab.video.backend import tile_backend
from senselab.video.tasks.track_people.settings import SETTINGS_SOURCE, TrackPeopleSettings, packaged_settings
from senselab.video.tasks.track_people.transformers import SAM3, WORKER_MODULE

MEMORY_SOURCE = "data/device_memory/track_people_transformers.yaml"


class TrackPeopleBackendParams(BackendParams):
    """Backend params of `transformers`: `settings`, the packaged ones unless given."""

    settings: TrackPeopleSettings = Field(default_factory=packaged_settings)


@tile_backend(
    "video.track_people",
    WORKER_MODULE,
    SETTINGS_SOURCE,
    MEMORY_SOURCE,
    name="transformers",
    params=TrackPeopleBackendParams,
    models=(SAM3,),
    stack="transformers",
    env=Env.isolated("video-transformers"),
    devices=("cuda",),
    precision={"cuda": "bfloat16"},
    device_memory_bytes=stated_bytes(resources.files("senselab").joinpath(MEMORY_SOURCE)),
)
class Transformers:
    """SAM 3 by transformers: it finds what the prompt names in each frame, and follows each by what it looks like."""
