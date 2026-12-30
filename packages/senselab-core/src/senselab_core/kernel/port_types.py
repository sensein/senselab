"""The port type names of a task class's inputs and outputs, and which inputs it declares as `T | None`."""

import typing
from collections.abc import Mapping
from types import UnionType

from senselab_core.kernel._base import FrozenMapping
from senselab_core.kernel.formats import Formatted
from senselab_core.kernel.results import Embedded, LabelScores, Timed
from senselab_core.kernel.signals import Recording, RegularSeries, Sequenced, Text

PORT_PROTOCOLS: tuple[type, ...] = (Embedded, LabelScores, RegularSeries, Sequenced, Text, Timed)
"""The protocols a port may name (ADR-005); a value of any type implementing one is accepted."""


def _port_type(t: object) -> str | None:
    """Return the port type name of `t`, a kernel value type, `bool` or `list[T]` of one, or None for anything else."""
    if t is bool:
        return "bool"
    if typing.get_origin(t) is list:
        (item,) = typing.get_args(t) or (None,)
        named = _port_type(item)
        return None if named is None or named.startswith("list[") else f"list[{named}]"
    if (
        isinstance(t, type)
        and (t in PORT_PROTOCOLS or issubclass(t, (Recording, Formatted)))
        and getattr(t, "port_value", True)
    ):
        return t.__name__
    return None


def without_none(t: object) -> object | None:
    """Return `T` of a type `T | None`, else None."""
    members = typing.get_args(t) if typing.get_origin(t) in {UnionType, typing.Union} else ()
    return members[0] if len(members) == 2 and members[1] is type(None) else None  # noqa: PLR2004 - two members


def optional_ports(cls: type) -> dict[str, object]:
    """Return the type of each input the task class `cls` declares as `T | None`, without the None."""
    declared = getattr(cls, "inputs", None)
    held = declared.items() if isinstance(declared, Mapping) else ()
    return {port: found for port, t in held if (found := without_none(t)) is not None}


def port_types(cls: type, ports: str, optional: Mapping[str, object] = FrozenMapping({})) -> dict[str, str]:
    """Return the type name of each of `cls`'s `ports`, `inputs` or `outputs`; `optional` is `optional_ports` of it.

    Raises:
        TypeError: the class maps no such ports, or one to what is no port type.
    """
    declared = getattr(cls, ports, None)
    if not isinstance(declared, Mapping):
        raise TypeError(f"task class {cls.__qualname__} must map {ports} port names to kernel value types")
    named = {p: _port_type(optional.get(p, t)) for p, t in declared.items()}
    bad = sorted(p for p, n in named.items() if n is None)
    if bad:
        raise TypeError(f"{cls.__qualname__}.{ports}: ports {bad} are not kernel value types or lists of one")
    return {p: n for p, n in named.items() if n is not None}
