"""Reads the packaged settings of the `video.*` tasks (`video/data/`)."""

from importlib.resources.abc import Traversable
from typing import TypeVar

from senselab_core.kernel.declare import DeclaredParams
from senselab_core.runtime.config import load_yaml

Settings = TypeVar("Settings", bound=DeclaredParams)


def video_settings(path: Traversable, tag: str, model: type[Settings]) -> Settings:
    """Return the packaged file `path`, a document tagged `tag`, as a `model`.

    Raises:
        ValueError: if the file has another tag or another shape.
    """
    raw = load_yaml(path, path.name)
    if raw.get("format") != tag:
        raise ValueError(f"{path.name} is not {tag}: {raw.get('format')!r}")
    return model.model_validate({k: v for k, v in raw.items() if k != "format"})
