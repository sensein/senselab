"""A job's outputs between the backend, the store and the caller: wire forms, declared types and clocks."""

import typing
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from senselab_worker.faults import ContentFault

from senselab_core.kernel._base import Frozen
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.content import Keyed, content_identity
from senselab_core.kernel.declare import TaskSpec, kernel_types
from senselab_core.kernel.formats import readable
from senselab_core.kernel.graph import list_item
from senselab_core.kernel.identity import IdentityPolicy
from senselab_core.kernel.signals import Recording
from senselab_core.kernel.time import TimeAnchor, TimeMap, rebind
from senselab_core.kernel.wire import WIRE_FORMATS, WireFormatRetired, from_wire_form, wire_form
from senselab_core.runtime.audio_io import READER
from senselab_core.runtime.execution.absence import ABSENT_FORMAT, absences_in, check_cause

Anchors = tuple[tuple[TimeAnchor, TimeAnchor], ...]
"""Pairs of a recording's identity clock anchor and the anchor the caller's recording carries."""


class AmbiguousClock(ContentFault, ValueError):
    """Two recording inputs of one content carry different anchors: a stored output has no one clock to re-bind to."""


class OutputTypeMismatch(ContentFault, ValueError):
    """A backend's output for a kernel-typed port is not a wire form of the port's declared type."""


def anchors_of(values: Iterable[object]) -> Anchors:
    """Return, for each recording input not on the clock its identity names, that clock's anchor and its own.

    Raises:
        AmbiguousClock: two recording inputs of one content carry different anchors.
    """
    readers: dict[str, TimeAnchor] = {}
    for v in values:
        if isinstance(v, Recording) and readers.setdefault(v.identity, v.anchor) != v.anchor:
            raise AmbiguousClock(f"recording inputs of {v.identity} carry anchors on two clocks; pass one anchor")
    return tuple(
        (TimeAnchor(clock_id=identity, absolute_start_ns=None), anchor)
        for identity, anchor in readers.items()
        if anchor.clock_id != identity
    )


def rebound(outputs: dict[str, object], anchors: Anchors) -> dict[str, object]:
    """Return `outputs` re-bound from each pair's first anchor to its second, the two naming one content's start."""
    for stored, reader in anchors:
        timemap = TimeMap(source=stored.clock_id, target=reader.clock_id, offset_ns=0)
        outputs = {port: rebind(value, stored, reader, timemap) for port, value in outputs.items()}
    return outputs


def decoded(spec: TaskSpec, outputs: Mapping[str, object]) -> dict[str, object]:
    """Return `outputs` with each port declared as a kernel type read from its wire form (`from_wire_form`).

    Raises:
        OutputTypeMismatch: an output of a kernel-typed port is not a wire form of its declared type, or an absence
            anywhere in the outputs is malformed or names a cause outside the vocabulary.
        WireFormatRetired: a stored output is in a retired wire format.
    """
    out = dict(outputs)
    for port, declared in spec.outputs.items():
        if port in outputs:
            out[port] = read_port(spec.name, port, declared, outputs[port])
    try:
        for found in absences_in(out):
            check_cause(found)
    except ValueError as exc:
        raise OutputTypeMismatch(f"an output of {spec.name!r} holds an invalid absence: {exc}") from exc
    return out


def port_identities(read: Mapping[str, object], policy: IdentityPolicy) -> dict[str, Keyed]:
    """Return the content identity under `policy`, with its hasher digest, of each port of `read` (stored, `decoded`).

    Raises:
        As `content_identity`.
    """
    return {port: content_identity(value, policy) for port, value in read.items()}


PORTS = "ports"
"""The key of a `ResultIdentities` form holding each port's identity and hasher digest."""
ELEMENTS = "elements"
"""The key of a `ResultIdentities` form holding each list port's element identities and hasher digests."""
SCALARS = "scalars"
"""The key of a `ResultIdentities` form holding each `bool` port's value."""


def _keyed_form(k: Keyed) -> dict[str, str]:
    return {"identity": k.identity, "hasher": k.hasher}


def _keyed(form: Mapping[str, str]) -> Keyed:
    return Keyed(str(form["identity"]), str(form["hasher"]))


@dataclass(frozen=True)
class ResultIdentities:
    """A result's ports by content under one identity policy.

    `ports` holds each port's identity and hasher digest, `elements` those of each element of each `list[T]` port in
    item order, and `scalars` the value of each `bool` port.
    """

    ports: Mapping[str, Keyed]
    elements: Mapping[str, tuple[Keyed, ...]] = field(default_factory=dict)
    scalars: Mapping[str, bool | Absent] = field(default_factory=dict)

    def form(self) -> dict[str, dict[str, Any]]:
        """Return the identities as a record holds them: `{ports, elements, scalars}` (`ResultIdentities.of`)."""
        return {
            PORTS: {port: _keyed_form(k) for port, k in self.ports.items()},
            ELEMENTS: {port: [_keyed_form(k) for k in items] for port, items in self.elements.items()},
            SCALARS: {
                port: v if isinstance(v, bool) else v.model_dump(mode="json") for port, v in self.scalars.items()
            },
        }

    @classmethod
    def of(cls, form: Mapping[str, Any]) -> "ResultIdentities":
        """Return the identities a record holds (`form`).

        Raises:
            KeyError, ValueError: the record is not such a form.
        """
        scalars = {p: v if isinstance(v, bool) else Absent.model_validate(v) for p, v in form[SCALARS].items()}
        return cls(
            ports={port: _keyed(k) for port, k in form[PORTS].items()},
            elements={port: tuple(_keyed(k) for k in items) for port, items in form[ELEMENTS].items()},
            scalars=scalars,
        )


def result_identities(spec: TaskSpec, outputs: Mapping[str, object], policy: IdentityPolicy) -> ResultIdentities:
    """Return the identities under `policy` of stored `outputs` of `spec`: ports, list elements and `bool` values.

    Each element is read alone (`read_element`) and keyed as the same value is as a graph input.

    Raises:
        OutputTypeMismatch: as `decoded` or `read_element`.
        As `content_identity`.
    """
    read = decoded(spec, outputs)
    elements = {
        port: tuple(
            content_identity(read_element(spec.name, port, declared, outputs[port], i), policy)
            for i in range(len(typing.cast(list[object], outputs[port])))
        )
        for port, declared in spec.outputs.items()
        if list_item(declared) is not None and isinstance(outputs.get(port), list)
    }
    scalars = {
        port: typing.cast(bool | Absent, read[port]) for port, d in spec.outputs.items() if d == "bool" and port in read
    }
    return ResultIdentities(port_identities(read, policy), elements, scalars)


def read_element(task: str, port: str, declared: str, form: object, index: int) -> object:
    """Return item `index` of the stored `list[T]` output `port` of `task`, read as a `T` (`read_port`) alone.

    Raises:
        OutputTypeMismatch: `declared` is no list type, `form` holds no item `index`, or the item is not a wire form
            of `T`.
        WireFormatRetired: the item is in a retired wire format.
    """
    item = list_item(declared)
    if item is None or not isinstance(form, list) or not 0 <= index < len(form):
        raise OutputTypeMismatch(f"output {port!r} of {task!r} holds no item {index} of a {declared}")
    return read_port(task, port, item, form[index])


def read_port(task: str, port: str, declared: str, form: object) -> object:
    """Return the value of output `port` of `task`, declared `declared`: a kernel type read from its wire form.

    An `Absent` form is read at any port.

    Raises:
        OutputTypeMismatch: the port is kernel-typed and `form` is not a wire form of its declared type.
        WireFormatRetired: `form` is in a retired wire format.
    """
    types = kernel_types()
    absent = isinstance(form, Mapping) and readable(ABSENT_FORMAT, form.get("format"))
    if declared == "bool" and not absent and not isinstance(form, bool):
        raise OutputTypeMismatch(f"output {port!r} of {task!r} is declared bool, got {type(form).__name__}")
    if declared not in types and not absent:
        return form
    try:
        value = from_wire_form(form) if isinstance(form, Mapping) else form
        if isinstance(value, Absent):
            return value
    except WireFormatRetired:
        raise
    except ValueError as exc:
        raise OutputTypeMismatch(f"output {port!r} of {task!r} is not a wire form: {exc}") from exc
    if not isinstance(value, types[declared]):
        found = form.get("format") if isinstance(form, Mapping) else type(form).__name__
        raise OutputTypeMismatch(f"output {port!r} of {task!r} is declared {declared}, got {found}")
    return value


def as_wire(values: Mapping[str, object]) -> dict[str, object]:
    """Return `values` with each kernel value, and each one a list holds, as its wire form."""

    def wired(v: object) -> object:
        return wire_form(v, READER) if isinstance(v, Frozen) else v

    return {port: [wired(e) for e in v] if isinstance(v, list) else wired(v) for port, v in values.items()}


def as_stored(
    spec: TaskSpec, computed: Mapping[str, object], anchors: Anchors
) -> tuple[dict[str, object], dict[str, object]]:
    """Return computed outputs decoded, and as the store holds them.

    Stored outputs are on their identity clocks, as wire forms, without the provenance fields a kernel value leaves out
    of its digest (`Frozen.digest_excluded`), so the same value from two nodes has one output identity.
    """
    read = decoded(spec, computed)
    on_identity_clocks = rebound(read, tuple((reader, stored) for stored, reader in anchors))
    outputs = {
        p: wire_form(v, READER) if isinstance(v, Frozen) and v is not read[p] else computed[p]
        for p, v in on_identity_clocks.items()
    }
    return read, {p: _without_provenance(v) for p, v in outputs.items()}


def _without_provenance(value: object) -> object:
    if isinstance(value, Mapping):
        cls = next((c for tag, c in WIRE_FORMATS.items() if readable(tag, value.get("format"))), None)
        dropped = cls.digest_excluded if cls is not None else frozenset()
        return {k: _without_provenance(v) for k, v in value.items() if k not in dropped}
    if isinstance(value, (list, tuple)):
        return [_without_provenance(v) for v in value]
    return value
