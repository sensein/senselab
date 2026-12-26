"""The task namespace packages (`senselab.audio`, `senselab.signal`, ...) expose their generated tasks."""

import functools
import inspect
from collections.abc import Callable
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
    if inspect.isfunction(node):
        from senselab._api.information import ABOUT  # noqa: PLC0415 - as above

        about = ABOUT.get(f"{path}.{name}")
        return _with_example(node, about.example) if about is not None and about.example else node
    return node


@functools.cache
def _with_example(function: Callable[..., Any], example: str) -> Callable[..., Any]:
    """Return `function`, whose `TypeError` for arguments that do not fit it ends with `example`."""

    @functools.wraps(function)
    def call(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - as `function`
        try:
            inspect.signature(function).bind(*args, **kwargs)
        except TypeError as error:
            raise TypeError(f"{function.__qualname__}(): {error}. For example:\n\n{example}") from None
        return function(*args, **kwargs)

    return call
