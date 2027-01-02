"""A backend whose worker starts vLLM's engine in its own process launches it with the `spawn` start method."""

import re
from importlib import resources

import pytest
import senselab.audio.tasks.describe.vllm_backend  # noqa: F401
import senselab.video.tasks.describe_scene.vllm_backend  # noqa: F401 - declare the backends
from senselab_core.kernel.declare import REGISTRY
from senselab_core.runtime.launch import launch, worker_variables

pytestmark = pytest.mark.logic


def _pins_vllm(env: str | None) -> bool:
    if env is None:
        return False
    lock = resources.files("senselab").joinpath("data", "env_locks", f"{env}.txt")
    return lock.is_file() and re.search(r"^vllm(==| @ )", lock.read_text("utf-8"), re.MULTILINE) is not None


def test_every_worker_that_runs_vllm_in_process_launches_with_spawn() -> None:
    """A worker that runs vLLM's engine forks its engine core unless told to spawn; a CUDA it touched then fails it."""
    engines = [
        b
        for t in REGISTRY.tasks()
        for b in REGISTRY.backends(t.name)
        if b.env.kind == "isolated" and _pins_vllm(b.env.name)
    ]
    assert sorted(f"{b.task}/{b.name}" for b in engines) == [
        "audio.describe/vllm",
        "text.judge_masking/glimmer",
        "video.describe_scene/vllm",
        "video.localize_events/glimmer",
        "video.localize_events/vllm",
    ]
    for found in engines:
        assert launch("/env/bin/python", worker_variables(found, {})).variables["VLLM_WORKER_MULTIPROC_METHOD"] == (
            "spawn"
        )
