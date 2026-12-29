"""The declaration shared by the backends of `text.pii_spans` that load their model in the worker."""

from collections.abc import Callable
from pathlib import Path

from senselab_core.kernel.declare import BackendParams, Env, backend
from senselab_core.kernel.variations import Variation

_HERE = Path(__file__).parent


def loaded_backend(  # noqa: PLR0913 - what differs between the backends that load their model in the worker
    *,
    name: str,
    version: str,
    env: str,
    model: str,
    worker: str,
    memory_bytes: int,
    data_sources: tuple[str, ...],
    params: type[BackendParams] = BackendParams,
    varies: tuple[Variation, ...] = (),
) -> Callable[[type], type]:
    """Return the decorator that declares a backend of `text.pii_spans` that loads `model` in its worker.

    `worker` is a module of this package, run in the isolated env `env` on a GPU.
    """
    return backend(
        task="text.pii_spans",
        name=name,
        version=version,
        stack="transformers",
        env=Env.isolated(env),
        models=(model,),
        params=params,
        worker=worker,
        worker_sources={
            worker: str(_HERE / f"{worker.rpartition('.')[2]}.py"),
            "senselab.text.tasks.pii_spans.engine": str(_HERE / "engine.py"),
            "senselab.item_faults": str(_HERE.parents[2] / "item_faults.py"),
        },
        devices=("cuda",),
        precision={"cuda": "bfloat16"},
        recorded_precision=True,
        load_stub={"stub": True, "device": "cpu"},
        batch_invariant=True,
        device_memory_bytes=memory_bytes,
        data_sources=data_sources,
        varies=varies,
    )
