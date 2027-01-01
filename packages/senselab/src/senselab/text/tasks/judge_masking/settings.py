"""The packaged settings of `text.judge_masking`: what is looked for, and how each backend is asked."""

from functools import cache
from importlib import resources
from typing import Any

from senselab_core.runtime.config import load_yaml

SETTINGS_SOURCE = "data/task_settings/judge_masking.yaml"
SETTINGS_FORMAT = "judge-masking-settings@1.0"


@cache
def packaged() -> dict[str, Any]:
    """Return the packaged settings, by section.

    Raises:
        ValueError: the file is not a `judge-masking-settings@1.0`.
    """
    raw = load_yaml(resources.files("senselab").joinpath(SETTINGS_SOURCE), SETTINGS_SOURCE)
    if raw.get("format") != SETTINGS_FORMAT:
        raise ValueError(f"{SETTINGS_SOURCE} is tagged {raw.get('format')!r}, not {SETTINGS_FORMAT}")
    return raw
