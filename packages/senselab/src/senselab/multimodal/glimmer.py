"""The declaration shared by the backends that run Muse Glimmer in vLLM's offline engine."""

from collections.abc import Callable
from typing import Any

from senselab_core.kernel.declare import Env, backend
from senselab_core.kernel.variations import Variation

from senselab.multimodal.backend import VLLM_ENGINE, worker_sources
from senselab.multimodal.vllm_settings import LAUNCH_VARIABLES


def glimmer_backend(task: str, worker: str, *imported: str, **fields: Any) -> Callable[[type], type]:  # noqa: ANN401 - the backend's other fields
    """Return the decorator that declares backend `glimmer` of `task`: the module `worker` in the `vllm-glimmer` env.

    The env is given the source of `worker`, of each module in `imported`, of `VLLM_ENGINE` and of
    `senselab.item_faults`. `fields` are the declaration's others (`models`, `params`, `data_sources`,
    `device_memory_bytes`, `batch_invariant`); the version is "1" unless given.
    """
    return backend(
        task=task,
        name="glimmer",
        stack="vllm",
        env=Env.isolated("vllm-glimmer"),
        devices=("cuda",),
        varies=(Variation(on="cuda"),),
        precision={"cuda": "bfloat16"},
        load_stub={"stub": True, "device": "cpu"},
        launch_variables=LAUNCH_VARIABLES,
        worker=worker,
        worker_sources=worker_sources(worker, VLLM_ENGINE, *imported),
        **{"version": "1", **fields},
    )
