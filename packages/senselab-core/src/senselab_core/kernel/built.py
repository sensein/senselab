"""What a pipeline was built with, which its graph carries so that a run can compare it with the run config."""

from collections.abc import Mapping
from typing import Annotated, Any

from pydantic import AfterValidator, PlainSerializer
from pydantic.json_schema import SkipJsonSchema

from senselab_core.kernel._base import Frozen, FrozenMapping, NonEmptyStr, thawed

Settings = Annotated[Mapping[str, Any], AfterValidator(FrozenMapping), PlainSerializer(thawed)]
"""A read-only mapping of a pipeline's settings by name."""


class BuiltWith(Frozen):
    """What a pipeline was built from: its `name` and, when it reads a run config, its `settings` and their `defaults`.

    `settings` holds every setting the pipeline was built with, the defaults too; None when it reads no run config.
    `without` says, by the id of a node, how to run the pipeline without it and what is then not done.
    `inside` are the pipelines whose steps are among its own. A graph read from JSON, or copied, has no `BuiltWith`.
    """

    name: NonEmptyStr
    settings: Settings | None = None
    defaults: Settings = FrozenMapping({})
    without: Settings = FrozenMapping({})
    inside: "tuple[BuiltWith, ...]" = ()

    def agrees(self, section: Mapping[str, Any]) -> bool:
        """Return whether `section`, a run config's settings of the pipeline, over the defaults gives its settings."""
        return self.settings is not None and thawed({**self.defaults, **section}) == thawed(self.settings)


Built = SkipJsonSchema[BuiltWith | None]
"""The type of `Graph.built`, which the graph's published schema leaves out."""
