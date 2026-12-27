"""Which values of a task's params a backend offers, by the value of another param, and the rule for stating it."""

from collections.abc import Mapping
from typing import TYPE_CHECKING, Annotated

from pydantic import AfterValidator, Field, PlainSerializer

from senselab_core.kernel._base import Frozen, FrozenMapping, NonEmptyStr
from senselab_core.kernel._param_values import ParamValue

if TYPE_CHECKING:
    from senselab_core.kernel.declare import BackendSpec, TaskSpec


class Fixed(Frozen):
    """The values a task param is limited to where one of `names` is chosen, and why.

    `values` are matched as `supports` values are: the same value of the same type.
    """

    names: Annotated[tuple[NonEmptyStr, ...], Field(min_length=1)]
    param: NonEmptyStr
    values: Annotated[tuple[ParamValue, ...], Field(min_length=1)]
    reason: NonEmptyStr


class Offers(Frozen):
    """The values a subset-valued task param may hold, for each value of the param that selects the list.

    `param` is a task param holding a tuple of names, or None for all of them; `by` is a task param whose value
    picks which entry of `values` those names must lie in. Each `fixed` entry limits another task param where the
    names chosen include one of its own.
    """

    param: NonEmptyStr
    by: NonEmptyStr
    values: Annotated[
        Mapping[str, tuple[NonEmptyStr, ...]],
        AfterValidator(lambda v: FrozenMapping({k: tuple(x) for k, x in v.items()})),
        PlainSerializer(dict),
    ]
    fixed: tuple[Fixed, ...] = ()


def check_offers(backend: "BackendSpec", task: "TaskSpec") -> None:
    """Refuse an `offers` whose `param` or `by` is no param of `task`."""
    if backend.offers is None:
        return
    unknown = sorted(
        {backend.offers.param, backend.offers.by, *(f.param for f in backend.offers.fixed)}
        - set(task.params.model_fields)
    )
    if unknown:
        raise ValueError(f"backend {backend.name!r} offers on {unknown}, not params of {task.name!r}")
    listed = {n for names in backend.offers.values.values() for n in names}
    stray = sorted({n for f in backend.offers.fixed for n in f.names} - listed)
    if stray:
        raise ValueError(f"backend {backend.name!r} has fixed values for {stray}, which it does not offer")
