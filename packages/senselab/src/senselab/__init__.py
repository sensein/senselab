"""senselab 2.x: the public package over ``senselab_core`` and ``senselab_worker``."""

from senselab_core.kernel.pipeline import Pipeline
from senselab_core.runtime.call import packaged

from senselab import audio, evaluation, labels, metrics, multimodal, signal, text, video
from senselab._api.describe import describe, models, packaged_pipelines, tasks, validate
from senselab._api.facade import (
    Dataset,
    plan,
    register_identity_policy,
    resume,
    run,
    unregister_identity_policy,
    use,
)

__all__ = [
    "Dataset",
    "Pipeline",
    "audio",
    "describe",
    "evaluation",
    "labels",
    "metrics",
    "models",
    "multimodal",
    "packaged_pipelines",
    "plan",
    "register_identity_policy",
    "resume",
    "run",
    "signal",
    "tasks",
    "text",
    "unregister_identity_policy",
    "use",
    "validate",
    "video",
]

packaged()
