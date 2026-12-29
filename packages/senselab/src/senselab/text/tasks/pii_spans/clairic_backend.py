"""Backends `clairic` and `clairic-flash` of `text.pii_spans`: two extraction models in the locked `clairic` env."""

from collections.abc import Callable
from importlib import resources

from senselab.device_memory import stated_bytes
from senselab.text.tasks.pii_spans.clairic import FLASH_MODEL_ID, MODEL_ID, WORKER_MODULE
from senselab.text.tasks.pii_spans.loaded import loaded_backend

MEMORY_FILE = "data/device_memory/pii_spans_clairic.yaml"
FLASH_MEMORY_FILE = "data/device_memory/pii_spans_clairic_flash.yaml"


def _clairic(name: str, model: str, memory_bytes: int) -> Callable[[type], type]:
    return loaded_backend(
        name=name,
        version="1",
        env="clairic",
        model=model,
        worker=WORKER_MODULE,
        memory_bytes=memory_bytes,
        data_sources=(MEMORY_FILE, FLASH_MEMORY_FILE),
    )


@_clairic("clairic", MODEL_ID, stated_bytes(resources.files("senselab").joinpath(MEMORY_FILE)))
class Clairic:
    """Cloudflare's Clairic (27B), asked one list of values per category; each item alone."""


@_clairic("clairic-flash", FLASH_MODEL_ID, stated_bytes(resources.files("senselab").joinpath(FLASH_MEMORY_FILE)))
class ClairicFlash:
    """Cloudflare's Clairic Flash (9B), asked one list of values per category; each item alone."""
