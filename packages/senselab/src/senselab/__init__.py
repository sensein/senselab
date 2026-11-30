"""senselab 2.x: the public package over ``senselab_core`` and ``senselab_worker``."""

from senselab_core.runtime.call import packaged

from senselab import audio, metrics, signal, text
from senselab._api.describe import describe, models, tasks, validate
from senselab._api.facade import Dataset, plan, resume, run, use

__all__ = [
    "Dataset",
    "audio",
    "describe",
    "metrics",
    "models",
    "plan",
    "resume",
    "run",
    "signal",
    "tasks",
    "text",
    "use",
    "validate",
]

packaged()
