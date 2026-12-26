"""Reading a packaged settings file of a video task."""

from importlib.resources.abc import Traversable
from typing import TypeVar

from senselab_core.kernel.declare import DeclaredParams
from senselab_core.runtime.config import load_yaml

S = TypeVar("S", bound=DeclaredParams)


def packaged(source: Traversable, tag: str, model: type[S]) -> S:
    """Return the packaged file `source` as a `model`.

    Raises:
        ValueError: the file's `format` is not `tag`, or the rest is not a `model`.
    """
    raw = load_yaml(source, source.name)
    if raw.get("format") != tag:
        raise ValueError(f"{source.name} is not {tag}: {raw.get('format')!r}")
    return model.model_validate({k: v for k, v in raw.items() if k != "format"})
