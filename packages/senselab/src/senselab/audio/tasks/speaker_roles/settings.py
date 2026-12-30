"""The packaged defaults of the backends of `audio.speaker_roles`."""

from importlib import resources
from typing import Any

from senselab_core.runtime.config import load_yaml

SETTINGS_FILE = "audio/data/speaker_roles.yaml"
SETTINGS: dict[str, Any] = load_yaml(resources.files("senselab").joinpath(SETTINGS_FILE), "speaker_roles.yaml")
