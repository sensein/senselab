"""The NeMo stack is two backends of existing tasks in one env, never a task of its own."""

import pytest
from senselab.audio.tasks.speaker_diarization import (
    sortformer_backend,  # noqa: F401 - declares the backend
)
from senselab.audio.tasks.speech_to_text import (
    canary_qwen_backend,  # noqa: F401 - declares the backend
)
from senselab_core.kernel.declare import REGISTRY

NEMO_BACKENDS = {("audio.diarize", "sortformer"), ("audio.speech_to_text", "canary-qwen")}


@pytest.mark.contract
def test_no_task_per_backend() -> None:
    """No task is named for a backend or its stack; each NeMo backend serves a task other backends serve."""
    tasks = {t.name for t in REGISTRY.tasks()}
    assert not {t for t in tasks if any(word in t for word in ("sortformer", "canary", "nemo", "qwen"))}
    served = {(t.name, b.name) for t in REGISTRY.tasks() for b in REGISTRY.backends(t.name) if b.stack == "nemo"}
    assert served == NEMO_BACKENDS
    for task, _ in NEMO_BACKENDS:
        assert len(REGISTRY.backends(task)) > 1, task


@pytest.mark.contract
def test_the_nemo_backends_share_one_isolated_env() -> None:
    """Both backends are built from the one `nemo` lock, on cuda or cpu, each item alone."""
    backends = [b for t in REGISTRY.tasks() for b in REGISTRY.backends(t.name) if b.stack == "nemo"]
    assert {(b.env.kind, b.env.name) for b in backends} == {("isolated", "nemo")}
    assert all(b.devices == ("cuda", "cpu") and b.batch_invariant for b in backends)
