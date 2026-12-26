"""The packaged defaults of `labels.floor_transfers` and `labels.overlaps`."""

from importlib import resources
from typing import Any

from senselab_core.runtime.config import load_yaml

SETTINGS_FILE = "labels/data/floor_and_overlaps.yaml"
SETTINGS: dict[str, Any] = load_yaml(resources.files("senselab").joinpath(SETTINGS_FILE), "floor_and_overlaps.yaml")
