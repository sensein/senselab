"""Reads the packaged settings of the `video.*` tasks (`video/data/`)."""

from collections.abc import Callable
from importlib.resources.abc import Traversable
from typing import Any, TypeVar

from pydantic import Field
from senselab_core.kernel.declare import DeclaredParams
from senselab_core.runtime.config import load_yaml

Settings = TypeVar("Settings", bound=DeclaredParams)


class SampledSettings(DeclaredParams):
    """The settings of every task that measures tiles frame by frame."""

    max_fps: float = Field(
        gt=0,
        description="The frames analyzed per second when the call gives no `fps`; every frame of a slower video.",
    )
    tile_width: int = Field(
        ge=2,
        description="The width in pixels that the widest tile is scaled down to for the model; none is enlarged.",
    )


def packaged_defaults(path: Traversable, *within: str) -> Callable[[dict[str, Any]], None]:
    """Return what gives each property of a settings schema its value in the packaged file `path`, as its `default`.

    `within` are the keys under which the file holds the settings; none for its top level.
    """

    def add(schema: dict[str, Any]) -> None:
        held = load_yaml(path, path.name)
        for key in within:
            held = held[key]
        for name, shown in schema["properties"].items():
            shown["default"] = held[name]

    return add


def video_settings(path: Traversable, tag: str, model: type[Settings]) -> Settings:
    """Return the packaged file `path`, a document tagged `tag`, as a `model`.

    Raises:
        ValueError: if the file has another tag or another shape.
    """
    raw = load_yaml(path, path.name)
    if raw.get("format") != tag:
        raise ValueError(f"{path.name} is not {tag}: {raw.get('format')!r}")
    return model.model_validate({k: v for k, v in raw.items() if k != "format"})
