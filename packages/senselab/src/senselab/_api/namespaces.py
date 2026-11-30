"""The task namespace packages (`senselab.audio`, `senselab.signal`, ...) expose their generated tasks."""

from typing import Any


def generated_attribute(path: str, name: str) -> Any:  # noqa: ANN401 - a generated class or function
    """Return `name` of the generated namespace `path` (`audio`, `audio.uncertainty`): a task class or function.

    Raises:
        AttributeError: the namespace holds no such task.
    """
    from senselab._api import generated  # noqa: PLC0415 - imported on first use, so the packages import first

    node: object = generated
    try:
        if name.startswith("__"):
            raise AttributeError(name)
        for part in [*path.split("."), name]:
            node = getattr(node, part)
    except AttributeError:
        raise AttributeError(f"module 'senselab.{path}' has no attribute {name!r}") from None
    return node
