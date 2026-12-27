"""The device memory a backend needs, from its packaged `device-memory@1.0` file under `data/device_memory`."""

from importlib.resources.abc import Traversable

from senselab_core.runtime.config import load_yaml

FORMAT = "device-memory@1.0"


def stated_bytes(file: Traversable) -> int:
    """Return the bytes of device memory `file` states.

    Raises:
        ValueError: if the file is not a `device-memory@1.0` with a positive whole number of bytes.
    """
    name = file.name
    raw = load_yaml(file, name)
    if raw.get("format") != FORMAT:
        raise ValueError(f"{name} is tagged {raw.get('format')!r}, not the {FORMAT} this build reads")
    need = raw.get("device_memory_bytes")
    if type(need) is not int or need <= 0:
        raise ValueError(f"{name} states {need!r} as `device_memory_bytes`, not a positive whole number")
    return need
