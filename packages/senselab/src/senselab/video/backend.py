"""Declaring a backend that reads the tiles of a video."""

from collections.abc import Callable
from typing import Any

from senselab_core.kernel.declare import backend

from senselab.multimodal.backend import worker_sources
from senselab.video.tile_frames import TILE_FRAMES


def tile_backend(task: str, worker: str, settings: str, **fields: Any) -> Callable[[type], type]:  # noqa: ANN401 - the backend's other fields
    """Return the decorator that declares a backend of `task`, the module `worker`, which reads tiles by `tile_frames`.

    `settings` is the packaged file of its settings. Each item is run alone, and a clip is read from its span.
    """
    return backend(
        task=task,
        version="1",
        worker=worker,
        worker_sources=worker_sources(worker, *TILE_FRAMES),
        data_sources=(settings,),
        load_stub={"stub": True, "device": "cpu"},
        batch_invariant=True,
        reads_clips=True,
        **fields,
    )
