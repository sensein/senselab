"""Backend `pyav` of `multimodal.demux`: the audio stream of a container, decoded by PyAV in its own env."""

from pathlib import Path

from senselab_core.kernel.declare import Env, backend

from senselab.multimodal.tasks.demux.pyav import WORKER_MODULE

_HERE = Path(__file__).parent
_WORKER_SOURCES = {
    WORKER_MODULE: str(_HERE / "pyav.py"),
    "senselab.item_faults": str(_HERE.parents[2] / "item_faults.py"),
}


@backend(
    task="multimodal.demux",
    name="pyav",
    version="1",
    stack="pyav",
    env=Env.isolated("av"),
    devices=("cpu",),
    batch_invariant=True,
    worker=WORKER_MODULE,
    load_stub={"stub": True, "device": "cpu"},
    worker_sources=_WORKER_SOURCES,
)
class PyAv:
    """The audio stream of a container file, decoded by PyAV over a read that checks every chunk against the stamp."""
