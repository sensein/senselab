"""Backends `clef` and `clef-flash` of `text.decide`: two decision models in the locked `clairic` env."""

from functools import cache, partial
from importlib import resources

from pydantic import Field
from senselab_core.kernel.declare import BackendParams
from senselab_core.kernel.variations import Variation
from senselab_core.runtime.config import load_yaml

from senselab.device_memory import stated_bytes
from senselab.text.tasks.decide.clef import FLASH_MODEL_ID, MODEL_ID, WORKER_MODULE
from senselab.text.tasks.loaded import loaded_backend

MEMORY_FILE = "data/device_memory/decide_clef.yaml"
FLASH_MEMORY_FILE = "data/device_memory/decide_clef_flash.yaml"
SETTINGS_FILE = "data/task_settings/decide_clef.yaml"
SETTINGS_FORMAT = "decide-clef-settings@1.0"


@cache
def packaged_max_input_tokens() -> int:
    """Return `max_input_tokens` of the packaged settings.

    Raises:
        ValueError: the file is not a `decide-clef-settings@1.0`.
    """
    raw = load_yaml(resources.files("senselab").joinpath(SETTINGS_FILE), SETTINGS_FILE)
    if raw.get("format") != SETTINGS_FORMAT:
        raise ValueError(f"{SETTINGS_FILE} is tagged {raw.get('format')!r}, not {SETTINGS_FORMAT}")
    return int(raw["max_input_tokens"])


class ClefParams(BackendParams):
    """Backend params of `clef` and `clef-flash`."""

    max_input_tokens: int = Field(
        default_factory=packaged_max_input_tokens,
        ge=1,
        description="The most tokens the texts and the questions may have together. An input with more is refused, "
        "never cut. The default is the length the model's own code takes; a longer input needs more memory, and how "
        "well it is answered is not known.",
        examples=[32768],
    )


_clef = partial(
    loaded_backend,
    task="text.decide",
    version="1",
    env="clairic",
    worker=WORKER_MODULE,
    data_sources=(MEMORY_FILE, FLASH_MEMORY_FILE, SETTINGS_FILE),
    params=ClefParams,
)


@_clef(
    name="clef",
    model=MODEL_ID,
    memory_bytes=stated_bytes(resources.files("senselab").joinpath(MEMORY_FILE)),
    varies=(Variation(on="cuda"),),
)
class Clef:
    """Cloudflare's Clef (27B), asked all questions in one pass; each item alone."""


@_clef(
    name="clef-flash",
    model=FLASH_MODEL_ID,
    memory_bytes=stated_bytes(resources.files("senselab").joinpath(FLASH_MEMORY_FILE)),
    varies=(Variation(on="cuda", measured="probabilities up to 0.0009 apart in one of several runs"),),
)
class ClefFlash:
    """Cloudflare's Clef Flash (9B), asked all questions in one pass; each item alone."""
