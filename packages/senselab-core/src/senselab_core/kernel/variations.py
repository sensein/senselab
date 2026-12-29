"""Where a backend's answers to one input may differ from run to run."""

from typing import Final, Literal

from pydantic import BaseModel

from senselab_core.kernel._base import Frozen, FrozenMapping, NonEmptyStr
from senselab_core.kernel._param_values import ParamValues, one_of

MAY_DIFFER: Final = "may not be reproducible on GPU"
"""What the record of a result says when another run may differ and nobody measured it."""

DIFFERED: Final = "not reproducible on GPU: runs were measured to differ"
"""What it says when runs were measured to differ."""

Reproducibility = Literal[
    "may not be reproducible on GPU",
    "not reproducible on GPU: runs were measured to differ",
]
"""`MAY_DIFFER` or `DIFFERED`."""


class Variation(Frozen):
    """A backend's model may answer one input differently in another run on GPUs of the kind `on`.

    `measured` says how much runs differed, None where nobody measured it. `when` maps backend params to the values it
    holds for, all of which must; it holds whatever the params when there are none.
    """

    on: Literal["cuda", "mps"]
    measured: NonEmptyStr | None = None
    when: ParamValues = FrozenMapping({})

    @property
    def said(self) -> Reproducibility:
        """What the record of a result it holds for says."""
        return MAY_DIFFER if self.measured is None else DIFFERED

    def holds(self, device_kind: str, params: BaseModel) -> bool:
        """Whether it holds for a call with the backend params `params` on a device of `device_kind`."""
        return self.on == device_kind and all(one_of(getattr(params, name), v) for name, v in self.when.items())
