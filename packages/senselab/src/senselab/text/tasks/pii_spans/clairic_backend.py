"""Backends `clairic` and `clairic-flash` of `text.pii_spans`: two extraction models in the locked `clairic` env."""

from collections.abc import Callable
from functools import cache
from importlib import resources

from pydantic import Field
from senselab_core.kernel.declare import BackendParams
from senselab_core.kernel.variations import Variation
from senselab_core.runtime.config import load_yaml

from senselab.device_memory import stated_bytes
from senselab.text.tasks.loaded import loaded_backend
from senselab.text.tasks.pii_spans.clairic import FLASH_MODEL_ID, MODEL_ID, WORKER_MODULE

MEMORY_FILE = "data/device_memory/pii_spans_clairic.yaml"
FLASH_MEMORY_FILE = "data/device_memory/pii_spans_clairic_flash.yaml"
SETTINGS_FILE = "data/task_settings/pii_spans_clairic.yaml"
SETTINGS_FORMAT = "pii-spans-clairic-settings@1.0"


@cache
def packaged_max_items() -> int:
    """Return `max_items` of the packaged settings.

    Raises:
        ValueError: the file is not a `pii-spans-clairic-settings@1.0`.
    """
    raw = load_yaml(resources.files("senselab").joinpath(SETTINGS_FILE), SETTINGS_FILE)
    if raw.get("format") != SETTINGS_FORMAT:
        raise ValueError(f"{SETTINGS_FILE} is tagged {raw.get('format')!r}, not {SETTINGS_FORMAT}")
    return int(raw["max_items"])


class ClairicParams(BackendParams):
    """Backend params of `clairic` and `clairic-flash`."""

    max_items: int = Field(
        default_factory=packaged_max_items,
        ge=1,
        description="The most values of one category asked of a text, repeats included. A text with as many fails; "
        "raise it then. Each category costs one query more than this, each holding the whole text.",
        examples=[100],
    )


def _clairic(name: str, model: str, memory_bytes: int) -> Callable[[type], type]:
    return loaded_backend(
        task="text.pii_spans",
        name=name,
        version="2",
        env="clairic",
        model=model,
        worker=WORKER_MODULE,
        memory_bytes=memory_bytes,
        data_sources=(MEMORY_FILE, FLASH_MEMORY_FILE, SETTINGS_FILE),
        params=ClairicParams,
        varies=(Variation(on="cuda"),),
    )


@_clairic("clairic", MODEL_ID, stated_bytes(resources.files("senselab").joinpath(MEMORY_FILE)))
class Clairic:
    """Cloudflare's Clairic (27B), asked one list of values per category; each item alone."""


@_clairic("clairic-flash", FLASH_MODEL_ID, stated_bytes(resources.files("senselab").joinpath(FLASH_MEMORY_FILE)))
class ClairicFlash:
    """Cloudflare's Clairic Flash (9B), asked one list of values per category; each item alone."""
