"""The kernel types a task's ports may carry, by tag: what the identity policy record of its entries covers."""

import functools
import typing
from collections.abc import Collection, Iterator

from senselab_core.kernel._base import Frozen
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import PORT_PROTOCOLS, TaskSpec, kernel_types, member_type
from senselab_core.kernel.graph import _accepts
from senselab_core.kernel.wire import TYPE_TAGS, WIRE_FORMATS, type_tag


def port_tags(spec: TaskSpec, formats: Collection[str] = ()) -> frozenset[str]:
    """Return the tag of every kernel type a value of a port of `spec` may be or hold, at any depth.

    The types of the wire formats `formats`, which stored values hold, are added to those the ports declare.

    A list port counts as its items, a port of a protocol as every type that implements it, and a type as its
    subclasses and the types of its fields. Every port may carry an `Absent`.
    """
    types = kernel_types()
    stored = TYPE_TAGS.intersection(f.split(".", 1)[0] for f in formats)
    declared = {member_type(t) for t in (*spec.inputs.values(), *spec.outputs.values())}
    return _held_by(Absent).union(stored, *(_held_by(types[name]) for name in declared if name in types))


@functools.cache
def _held_by(cls: type) -> frozenset[str]:
    kinds = set(WIRE_FORMATS.values())
    pending = [k for k in kinds if _accepts(k.__name__, cls.__name__)] if cls in PORT_PROTOCOLS else [cls]
    seen: set[type] = set()
    while pending:
        held = pending.pop()
        if held in seen:
            continue
        seen.add(held)
        pending.extend(k for k in kinds if issubclass(k, held))
        fields = getattr(held, "model_fields", {}).values()
        pending.extend(t for f in fields for t in _named(f.annotation) if issubclass(t, Frozen))
    return frozenset(tag for held in seen if (tag := type_tag(held)) is not None)


def _named(annotation: object) -> Iterator[type]:
    """Yield each class `annotation` names, inside a union, a collection or an `Annotated` too."""
    args = typing.get_args(annotation)
    if isinstance(annotation, type) and not args:
        yield annotation
    for arg in args:
        yield from _named(arg)
