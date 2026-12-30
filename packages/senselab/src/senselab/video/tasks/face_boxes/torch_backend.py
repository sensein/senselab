"""What the backends of `video.face_boxes` that run on torch declare alike."""

from typing import Any

from senselab_core.kernel.declare import Env

from senselab.video.backend import tile_backend
from senselab.video.found_faces import FOUND_FACES
from senselab.video.tasks.face_boxes.parts import PARTS


def torch_backend(
    worker: str,
    settings_source: str,
    memory_file: str,
    imported: tuple[str, ...] = (),
    **fields: Any,  # noqa: ANN401 - the backend's other fields
) -> Any:  # noqa: ANN401 - the class decorator
    """Return the decorator that declares a backend of `video.face_boxes` in the env `torch-face`.

    `memory_file` is the packaged file of the backend's `device_memory_bytes`, and `imported` are the further modules of
    senselab that the worker imports.
    """
    return tile_backend(
        "video.face_boxes",
        worker,
        settings_source,
        memory_file,
        imported=(FOUND_FACES, PARTS, *imported),
        stack="torch-face",
        env=Env.isolated("torch-face"),
        devices=("cuda", "cpu"),
        precision={"cuda": "float32/tf32-conv", "cpu": "float32"},
        **fields,
    )
