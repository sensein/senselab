"""The declaration shared by the backends of the text tasks that load their model in the worker."""

from collections.abc import Callable
from pathlib import Path

from senselab_core.kernel.declare import BackendParams, Env, backend
from senselab_core.kernel.variations import Variation

_HERE = Path(__file__).parent


def loaded_backend(  # noqa: PLR0913 - what differs between the backends that load their model in the worker
    *,
    task: str,
    name: str,
    version: str,
    env: str,
    model: str,
    worker: str,
    memory_bytes: int,
    data_sources: tuple[str, ...],
    params: type[BackendParams] = BackendParams,
    varies: tuple[Variation, ...] = (),
    imported: tuple[str, ...] = (),
) -> Callable[[type], type]:
    """Return the decorator that declares a backend of `task` that loads `model` in its worker.

    `worker` is a module of a package beside this one, with the task's `engine`, run in the isolated env `env` on a GPU.
    `imported` are the modules it takes of other packages beside this one.
    """

    def source(module: str) -> str:
        return str(_HERE / Path(*module.removeprefix("senselab.text.tasks.").split(".")).with_suffix(".py"))

    engine = f"{worker.rpartition('.')[0]}.engine"
    return backend(
        task=task,
        name=name,
        version=version,
        stack="transformers",
        env=Env.isolated(env),
        models=(model,),
        params=params,
        worker=worker,
        worker_sources={
            **{module: source(module) for module in (worker, engine, *imported, "senselab.text.tasks.model_code")},
            "senselab.item_faults": str(_HERE.parents[1] / "item_faults.py"),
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
