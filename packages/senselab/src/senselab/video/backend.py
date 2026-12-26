"""Declaring a backend that reads the tiles of a video."""

from collections.abc import Callable
from typing import Any

from senselab_core.kernel.declare import backend

from senselab.multimodal.backend import worker_sources
from senselab.video.faces import FACES
from senselab.video.tile_frames import TILE_FRAMES


def tile_backend(task: str, worker: str, *data_sources: str, **fields: Any) -> Callable[[type], type]:  # noqa: ANN401 - the backend's other fields
    """Return the decorator that declares a backend of `task`, the module `worker`, measuring faces in tiles.

    The worker reads the tiles by `tile_frames`. `data_sources` are the packaged files it reads. Each item is run
    alone, and a clip is read from its span.
    """
    return backend(
        task=task,
        version="1",
        worker=worker,
        worker_sources=worker_sources(worker, FACES, *TILE_FRAMES),
        data_sources=data_sources,
        load_stub={"stub": True, "device": "cpu"},
        batch_invariant=True,
        reads_clips=True,
        **fields,
    )
