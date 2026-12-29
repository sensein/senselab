"""The `pyav` backends: PyAV in the `av` env, one declaration for each task that reads a video's streams or frames."""

import importlib.util
from collections.abc import Callable
from typing import Any

from senselab_core.kernel.declare import Env, backend

__all__ = [
    "FRAMES",
    "FRAME_NOTES",
    "ITEM_FAULTS",
    "ROWS",
    "VLLM_ENGINE",
    "WINDOWING",
    "cut_backend",
    "pyav_backend",
    "worker_sources",
]

FRAMES = "senselab.multimodal.frames"
"""The module of the frame reader, which the worker of a task over frames imports."""
FRAME_NOTES = "senselab.multimodal.frame_notes"
"""The module that counts what a choice of frames leaves out; it imports `FRAMES`."""
ITEM_FAULTS = "senselab.item_faults"
VLLM_ENGINE = "senselab.multimodal.vllm_engine"
"""The module of vLLM's offline engine, for a worker in an env that locks vLLM."""
WINDOWING = "senselab.signal.tasks.windowing"
"""The module of the window plan and the wire form of intervals."""
ROWS = "senselab.video.tasks.rows"
"""The module of the wire form of measured rows."""


def _file(module: str) -> str:
    spec = importlib.util.find_spec(module)
    if spec is None or spec.origin is None:
        raise ModuleNotFoundError(f"no source file for worker module {module!r}")
    return spec.origin


def worker_sources(worker: str, *imported: str) -> dict[str, str]:
    """Return the source file of each module in `worker`, `imported` and `senselab.item_faults`, by module name."""
    return {m: _file(m) for m in (worker, ITEM_FAULTS, *imported)}


def pyav_backend(task: str, worker: str, *imported: str, **fields: Any) -> Callable[[type], type]:  # noqa: ANN401 - the backend's other fields
    """Return the decorator that declares backend `pyav` of `task`: the module `worker`, run in the `av` env on the CPU.

    The env is given the source of `worker`, of each module in `imported` and of `senselab.item_faults`. `fields` are
    the declaration's others (`version`, `params`, `input_types`, `reads_clips`, `data_sources`); the version is "1"
    unless given.
    """
    return backend(
        task=task,
        name="pyav",
        stack="pyav",
        env=Env.isolated("av"),
        devices=("cpu",),
        batch_invariant=True,
        worker=worker,
        load_stub={"stub": True, "device": "cpu"},
        worker_sources=worker_sources(worker, *imported),
        **{"version": "1", **fields},
    )


def cut_backend(task: str, worker: str, version: str = "1") -> Callable[[type], type]:
    """Return the decorator that declares backend `pyav` of `task`, which cuts the video on its `series` port.

    It reads the frames module and the window plan, and reads clips (`BackendSpec.reads_clips`).
    """
    fields = {"version": version, "input_types": {"series": "Video"}, "reads_clips": True}
    return pyav_backend(task, worker, FRAMES, WINDOWING, **fields)
