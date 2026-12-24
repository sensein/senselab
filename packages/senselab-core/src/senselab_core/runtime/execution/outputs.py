"""A job's outputs between the backend, the store and the caller: wire forms, declared types and clocks."""

import functools
import importlib
import re
import typing
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from senselab_worker.faults import ContentFault

from senselab_core.kernel._base import Frozen
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.content import Keyed, content_identity
from senselab_core.kernel.declare import InconsistentInputs, InputsAgree, TaskSpec, kernel_types, list_item
from senselab_core.kernel.formats import FORMAT_PATTERN, readable
from senselab_core.kernel.identity import IdentityPolicy
from senselab_core.kernel.media import Video
from senselab_core.kernel.signals import Recording
from senselab_core.kernel.time import ClockFrame, TimeAnchor, clocks_in, relabelled
from senselab_core.kernel.wire import WIRE_FORMATS, WireFormatRetired, from_wire_form, wire_form
from senselab_core.runtime.audio_io import READER
from senselab_core.runtime.execution.absence import ABSENT_FORMAT, absences_in, check_cause
from senselab_core.runtime.execution.executor import ValueClocks, scalars_form


class OutputTypeMismatch(ContentFault, ValueError):
    """A backend's output for a kernel-typed port is not a wire form of the port's declared type."""


class IdentitiesMismatch(ValueError):
    """A value read from the store whose content identity is not the one its reference names."""


def value_clocks(value: object) -> ValueClocks:
    """Return the clocks a stored value carries, and its identity when it is a recording or video."""
    recording = value.identity if isinstance(value, Recording | Video) else None
    return ValueClocks(names=tuple(sorted(clocks_in(value))), recording=recording)


@dataclass(frozen=True)
class InputClocks:
    """One value a job reads, by reference alone: the clocks it carries as stored and their live anchors in the run."""

    clocks: ValueClocks
    frame: ClockFrame = ClockFrame()

    @classmethod
    def held(cls, value: object) -> "InputClocks":
        """Return a graph input's: a recording or video on its identity, bound to the anchor it is given with."""
        if isinstance(value, Recording | Video):
            return cls(
                ValueClocks(names=(value.identity,), recording=value.identity),
                ClockFrame.of({value.identity: value.anchor}),
            )
        return cls(value_clocks(value))

    def as_read(self) -> tuple[tuple[str, ...], ClockFrame]:
        """Return the clocks the worker sees this value on (a recording on its identity) and their live anchors."""
        recording, names = self.clocks.recording, self.clocks.names
        if recording is None:
            return names, self.frame.restricted(names)
        live = self.frame.anchors.get(names[0]) if names else None
        own = ClockFrame() if live is None else ClockFrame.of({recording: live})
        return (recording,), own.joined(self.frame.restricted(names))


@dataclass(frozen=True)
class JobClocks:
    """A job's clocks in one run: its frame, and the names each input port's values are relabelled onto."""

    frame: ClockFrame = ClockFrame()
    relabel: Mapping[str, Mapping[str, str]] = field(default_factory=dict)


def job_clocks(spec: TaskSpec, inputs: Mapping[str, Sequence[InputClocks]]) -> JobClocks:
    """Return the clocks of a job of `spec` reading `inputs`, each port's values by reference.

    The frame joins every value's live anchors. Each `InputsAgree(..., "clock_id")` group must sit on one live clock;
    its values that are not recordings are relabelled onto the group's canonical clock: the first recording's identity,
    else the first port's first clock.

    Raises:
        AmbiguousClock: one clock is bound to two live anchors.
        InconsistentInputs: an agreeing group's values sit on two live clocks.
    """
    read = {port: [value.as_read() for value in values] for port, values in inputs.items()}
    frame = ClockFrame()
    for values in read.values():
        for _, own in values:
            frame = frame.joined(own)
    relabel: dict[str, dict[str, str]] = {}
    for c in spec.constraints:
        if not isinstance(c, InputsAgree) or c.property != "clock_id":
            continue
        members = [
            (port, names, held.clocks.recording)
            for port in dict.fromkeys(c.ports)
            for (names, _), held in zip(read.get(port, ()), inputs.get(port, ()), strict=True)
            if names
        ]
        live = {frame.live_clock(n) for _, names, _ in members for n in names}
        if len(live) > 1:
            raise InconsistentInputs(
                f"inputs {c.ports[0]!r} and {c.ports[1]!r} of {spec.name!r} are on different clocks: {sorted(live)}"
            )
        if not members:
            continue
        recordings = [r for _, _, r in members if r is not None]
        canonical = recordings[0] if recordings else min(members[0][1])
        for port, names, recording in members:
            if recording is None:
                relabel.setdefault(port, {}).update({n: canonical for n in names if n != canonical})
    return JobClocks(frame, {p: dict(m) for p, m in relabel.items() if m})


def presented(value: object, frame: ClockFrame, names: Mapping[str, str]) -> object:
    """Return a value as a worker reads it: a recording or video on its identity, any other relabelled by `names`.

    A recording keeps the absolute start of its live anchor (`frame`), or of its own anchor when the frame binds none.
    """
    if isinstance(value, list):
        return [presented(v, frame, names) for v in value]
    if isinstance(value, Recording | Video):
        start = frame.anchors.get(value.identity, value.anchor).absolute_start_ns
        own = TimeAnchor(clock_id=value.identity, absolute_start_ns=start)
        return value if value.anchor == own else value.model_copy(update={"anchor": own})
    return relabelled(value, names)


def served(spec: TaskSpec, stored: Mapping[str, object], frame: ClockFrame) -> dict[str, object]:
    """Return stored outputs of `spec` decoded and on the run's live clocks (`ClockFrame.to_live`).

    Raises:
        As `decoded`.
    """
    return {port: frame.to_live(value) for port, value in decoded(spec, stored).items()}


def served_form(task: str, port: str, declared: str, form: object, frame: ClockFrame) -> object:
    """Return the stored form of output `port` of `task` on the run's live clocks, decoded only when it moves.

    Raises:
        As `read_port`.
    """
    if not frame.pairs:
        return form
    value = read_port(task, port, declared, form)
    live = frame.to_live(value)
    return form if live is value else _without_provenance(as_wire({port: live})[port])


def decoded(spec: TaskSpec, outputs: Mapping[str, object]) -> dict[str, object]:
    """Return `outputs` with each port declared as a kernel type, or a list of one, read from its wire form.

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


def wire_formats_in(outputs: object) -> list[str]:
    """Return the sorted wire format tags of the forms held anywhere in `outputs`, once each."""
    found: set[str] = set()
    pending = [outputs]
    while pending:
        node = pending.pop()
        if isinstance(node, Mapping):
            tag = node.get("format")
            if isinstance(tag, str) and re.fullmatch(FORMAT_PATTERN, tag):
                found.add(tag)
            pending.extend(node.values())
        elif isinstance(node, list | tuple):
            pending.extend(node)
    return sorted(found)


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
            SCALARS: scalars_form(self.scalars),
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

    Each element is keyed as the same value is as a graph input.

    Raises:
        OutputTypeMismatch: as `decoded`, or a declared `bool` port is missing.
        As `content_identity`.
    """
    read = decoded(spec, outputs)
    elements = {
        port: tuple(content_identity(item, policy) for item in typing.cast(list[object], read[port]))
        for port, declared in spec.outputs.items()
        if list_item(declared) is not None and isinstance(read.get(port), list)
    }
    bools = [port for port, declared in spec.outputs.items() if declared == "bool"]
    if missing := sorted(set(bools) - set(read)):
        raise OutputTypeMismatch(f"the outputs of {spec.name!r} lack the bool ports {missing}")
    scalars = {port: typing.cast(bool | Absent, read[port]) for port in bools}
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

    A `list[T]` of a kernel type `T` is read item by item; an `Absent` form is read at any port.

    Raises:
        OutputTypeMismatch: the port is kernel-typed and `form` is not a wire form of its declared type.
        WireFormatRetired: `form` is in a retired wire format.
    """
    types = kernel_types()
    absent = isinstance(form, Mapping) and readable(ABSENT_FORMAT, form.get("format"))
    if declared == "bool" and not absent and not isinstance(form, bool):
        raise OutputTypeMismatch(f"output {port!r} of {task!r} is declared bool, got {type(form).__name__}")
    item = list_item(declared)
    if item in types and isinstance(form, list):
        return [read_port(task, port, item, f) for f in form]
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


HELD_VALUE = "value.json"
"""The file of a held graph input (`runner.HeldInputs`), beside its arrays."""


def held_form(value: object) -> dict[str, object]:
    """Return a graph input as its held file holds it: a `Frozen` value's class and fields, else it under `json`.

    Mappings and sequences are plain `dict`s and `list`s, arrays stay arrays and a file-backed group keeps its source
    and stamp; `held_value` reads it.
    """
    if isinstance(value, Frozen):
        kind = type(value)
        return {"frozen": f"{kind.__module__}:{kind.__qualname__}", "fields": _plain(value.model_dump())}
    return {"json": _plain(value)}


def _plain(value: object) -> object:
    if isinstance(value, Mapping):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def held_value(form: Mapping[str, object]) -> object:
    """Return the graph input `held_form` gave `form` for.

    Raises:
        ValueError: `form` is no such form, names no `Frozen` class, or its fields do not validate.
    """
    if "json" in form:
        return form["json"]
    module, _, qualname = str(form.get("frozen", "")).partition(":")
    try:
        kind = functools.reduce(getattr, qualname.split("."), importlib.import_module(module))
    except (ImportError, AttributeError, ValueError) as err:
        raise ValueError(f"a held graph input names no class: {err}") from err
    if not (isinstance(kind, type) and issubclass(kind, Frozen)):
        raise ValueError(f"a held graph input names {form.get('frozen')!r}, which is no Frozen value type")
    return kind.model_validate(form["fields"])


def as_wire(values: Mapping[str, object]) -> dict[str, object]:
    """Return `values` with each kernel value, and each one a list holds, as its wire form."""

    def wired(v: object) -> object:
        return wire_form(v, READER) if isinstance(v, Frozen) else v

    return {port: [wired(e) for e in v] if isinstance(v, list) else wired(v) for port, v in values.items()}


def as_stored(
    spec: TaskSpec, computed: Mapping[str, object], frame: ClockFrame
) -> tuple[dict[str, object], dict[str, object]]:
    """Return computed outputs decoded, and as the store holds them.

    Stored outputs keep the worker's canonical clocks, with no absolute start on a clock `frame` binds, as wire forms
    without the provenance fields a kernel value leaves out of its digest (`Frozen.digest_excluded`), so the same value
    from two nodes has one output identity.
    """
    read = decoded(spec, computed)
    bare = ClockFrame.of({c: TimeAnchor(clock_id=c, absolute_start_ns=None) for c, _ in frame.pairs})
    canonical = {p: bare.to_live(v) for p, v in read.items()}
    outputs = {p: _stored_form(v, read[p], computed[p]) for p, v in canonical.items()}
    return canonical, {p: _without_provenance(v) for p, v in outputs.items()}


def _stored_form(value: object, read: object, computed: object) -> object:
    """Return the form `value`, moved from `read`, is stored as: `computed` where the move left it as it was."""
    if isinstance(value, list) and isinstance(read, list) and isinstance(computed, list):
        return [_stored_form(v, r, c) for v, r, c in zip(value, read, computed, strict=True)]
    return wire_form(value, READER) if isinstance(value, Frozen) and value is not read else computed


def _without_provenance(value: object) -> object:
    if isinstance(value, Mapping):
        cls = next((c for tag, c in WIRE_FORMATS.items() if readable(tag, value.get("format"))), None)
        dropped = cls.digest_excluded if cls is not None else frozenset()
        return {k: _without_provenance(v) for k, v in value.items() if k not in dropped}
    if isinstance(value, (list, tuple)):
        return [_without_provenance(v) for v in value]
    return value
