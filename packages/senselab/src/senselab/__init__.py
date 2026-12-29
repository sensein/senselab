"""senselab 2.x: the public package over ``senselab_core`` and ``senselab_worker``."""

from senselab_core.kernel.pipeline import Pipeline
from senselab_core.runtime.call import RunConfig, packaged
from senselab_core.runtime.execution.pipelines import each, gather, route
from senselab_core.runtime.licenses import LicensePolicy
from senselab_core.runtime.sound_files import write_audio

from senselab import audio, evaluation, labels, metrics, multimodal, signal, text, video
from senselab._api.describe import describe, models, packaged_pipelines, tasks, validate
from senselab._api.facade import (
    Dataset,
    fetch,
    plan,
    register_identity_policy,
    resume,
    run,
    unregister_identity_policy,
    use,
)
from senselab._api.pipeline import pipeline
from senselab._api.safe_summary import safe_summary
from senselab._api.sound_files import write_audios

__all__ = [
    "Dataset",
    "LicensePolicy",
    "Pipeline",
    "RunConfig",
    "audio",
    "describe",
    "each",
    "evaluation",
    "fetch",
    "gather",
    "labels",
    "metrics",
    "models",
    "multimodal",
    "packaged_pipelines",
    "pipeline",
    "plan",
    "register_identity_policy",
    "resume",
    "route",
    "run",
    "safe_summary",
    "signal",
    "tasks",
    "text",
    "unregister_identity_policy",
    "use",
    "validate",
    "video",
    "write_audio",
    "write_audios",
]

packaged()
