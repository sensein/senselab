"""The packaged figures of the device memory a backend was measured to hold (`data/device_memory/`)."""

from importlib.resources.abc import Traversable

from senselab_core.runtime.config import load_yaml

MEMORY_FORMAT = "device-memory@1.0"


def device_memory_bytes(path: Traversable) -> int:
    """Return the device memory, in bytes, the packaged file `path` states.

    Raises:
        ValueError: if the file is not a `device-memory@1.0`; the message names the tag it has.
    """
    raw = load_yaml(path, path.name)
    if raw.get("format") != MEMORY_FORMAT:
        raise ValueError(f"{path.name} is tagged {raw.get('format')!r}, not the {MEMORY_FORMAT} this build reads")
    return int(raw["device_memory_bytes"])
