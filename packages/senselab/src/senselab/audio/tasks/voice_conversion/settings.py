"""The packaged settings of `audio.convert_voice`."""

from functools import cache
from importlib import resources

from senselab_core.runtime.config import load_yaml

SETTINGS_SOURCE = "data/task_settings/convert_voice.yaml"
SETTINGS_FORMAT = "convert-voice-settings@1.0"


@cache
def packaged() -> dict[str, int]:
    """Return `neighbours`, `window_s`, `context_s`, and `max_reference_s` of the packaged settings.

    Raises:
        ValueError: the file is not a `convert-voice-settings@1.0`.
    """
    raw = load_yaml(resources.files("senselab").joinpath(SETTINGS_SOURCE), SETTINGS_SOURCE)
    if raw.get("format") != SETTINGS_FORMAT:
        raise ValueError(f"{SETTINGS_SOURCE} is tagged {raw.get('format')!r}, not {SETTINGS_FORMAT}")
    return {name: int(raw[name]) for name in ("neighbours", "window_s", "context_s", "max_reference_s")}
