"""The packaged defaults of the turn-taking tasks."""

from importlib import resources
from typing import Any

from senselab_core.runtime.config import load_yaml

SETTINGS_FILE = "audio/data/turn_taking.yaml"
SETTINGS: dict[str, Any] = load_yaml(resources.files("senselab").joinpath(SETTINGS_FILE), "turn_taking.yaml")
