"""A job's outputs between the backend, the store and the caller: wire forms, declared types and clocks."""

import functools
import importlib
import re
import typing
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

import numpy
from senselab_worker.faults import ContentFault
from senselab_worker.units import NS_PER_S

from senselab_core.kernel._base import Frozen
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.content import Keyed, content_identity
from senselab_core.kernel.declare import InconsistentInputs, InputsAgree, TaskSpec, kernel_types, list_item
from senselab_core.kernel.formats import FORMAT_PATTERN, readable
from senselab_core.kernel.identity import IdentityPolicy
from senselab_core.kernel.media import Video
from senselab_core.kernel.signals import Audio, Recording, RegularGroup, RegularRecording
from senselab_core.kernel.time import AmbiguousClock, ClockFrame, TimeAnchor, TimeMap, clocks_in, relabelled
from senselab_core.kernel.wire import WIRE_FORMATS, WireFormatRetired, from_wire_form, wire_form
from senselab_core.runtime import pcm
from senselab_core.runtime.audio_io import READER
from senselab_core.runtime.execution.absence import ABSENT_FORMAT, absences_in, check_cause, check_rows, check_same_rows
from senselab_core.runtime.execution.executor import ResultRef, Rounding, ValueClocks, scalars_form


class OutputTypeMismatch(ContentFault, ValueError):
    """A backend's output for a kernel-typed port is not a wire form of the port's declared type."""

    refusal = False


class IdentitiesMismatch(ValueError):
    """A value read from the store whose content identity is not the one its reference names."""


def value_clocks(value: object, sources: frozenset[str] = frozenset()) -> ValueClocks:
    """Return the clocks a value carries, and its identity when it is a recording or video.

    A recording on a clock other than `sources` (the job's input recordings) with an absolute start, which a job
    reads as the offset from its one input's zero, records that input and offset as its `origin`.
    """
    if not isinstance(value, Recording | Video):
        return ValueClocks(names=tuple(sorted(clocks_in(value))))
    clock, start = value.anchor.clock_id, value.anchor.absolute_start_ns
    origin = (next(iter(sources)), start) if start is not None and clock not in sources and len(sources) == 1 else None
    return ValueClocks(names=(clock,), recording=value.identity, origin=origin, step_ns=_step_ns(value))


def _step_ns(value: Recording | Video) -> int | None:
    if not isinstance(value, RegularRecording):
        return None
    return max(1, round(Fraction(NS_PER_S) / Fraction(value.sampling_rate)))


def recordings_in(values: Iterable[object]) -> frozenset[str]:
    """Return the identities of the recordings and videos among `values` and the members of a list among them."""
    members = (m for v in values for m in (v if isinstance(v, list) else [v]))
    return frozenset(m.identity for m in members if isinstance(m, Recording | Video))


@dataclass(frozen=True)
class InputClocks:
    """One value a job reads, by reference alone: the clocks it carries as stored and their live anchors in the run."""

    clocks: ValueClocks
    frame: ClockFrame = ClockFrame()
    unbound: frozenset[str] = frozenset()

    @classmethod
    def held(cls, value: object) -> "InputClocks":
        """Return a graph input's: a recording or video on its identity, bound to the anchor it is given with."""
        if not isinstance(value, Recording | Video):
            return cls(value_clocks(value))
        own = ValueClocks(names=(value.identity,), recording=value.identity, step_ns=_step_ns(value))
        return cls(own, ClockFrame.of({value.identity: value.anchor}))

    @classmethod
    def of_port(cls, value: object) -> list["InputClocks"]:
        """Return a graph input port's values (each member of a list) as `held` gives them."""
        return [cls.held(v) for v in (value if isinstance(value, list) else [value])]

    def read_unbound(self) -> frozenset[str]:
        """Return the clocks the worker sees this value on that its givers left unbound."""
        recording, names = self.clocks.recording, self.clocks.names
        own = {recording} if recording is not None and names and names[0] in self.unbound else set()
        return self.unbound | own

    def as_read(self) -> tuple[tuple[str, ...], ClockFrame]:
        """Return the clocks the worker sees this value on (a recording on its identity) and their live anchors.

        A recording on a clock no anchor binds, such as the envelope of a clip of unknown start, is bound to that clock
        without a start, unless its givers left the clock unbound.
        """
        recording, names = self.clocks.recording, self.clocks.names
        if recording is None:
            return names, self.frame.restricted(names)
        live = self.frame.anchors.get(names[0])
        if live is None and recording != names[0] not in self.unbound:
            live = TimeAnchor(clock_id=names[0], absolute_start_ns=None)
        return (recording,), ClockFrame() if live is None else ClockFrame.of({recording: live})

    def start_ns(self) -> int | None:
        """Return the absolute start of a recording in the run, None for one that is not known or another value."""
        _, frame = self.as_read()
        live = None if self.clocks.recording is None else frame.anchors.get(self.clocks.recording)
        return None if live is None else live.absolute_start_ns


@dataclass(frozen=True)
class JobClocks:
    """A job's clocks in one run: its frame, the names each port's values are relabelled onto, the clocks left unbound.

    A clock is unbound when values under no declared agreement bind it to two anchors; it is served canonical.
    """

    frame: ClockFrame = ClockFrame()
    relabel: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    unbound: frozenset[str] = frozenset()


def _agreements(spec: TaskSpec, on: str = "clock_id") -> list[InputsAgree]:
    return [c for c in spec.constraints if isinstance(c, InputsAgree) and c.property == on]


def _require_one_start(spec: TaskSpec, agree: InputsAgree, inputs: Mapping[str, Sequence[InputClocks]]) -> None:
    """Raise unless the recordings on `agree`'s ports whose start is known start at most half a sample apart.

    Raises:
        InconsistentInputs: two of them start further apart.
    """
    known = [
        (f"value {i} of input {port!r}", start, held.clocks.step_ns or 0)
        for port in dict.fromkeys(agree.ports)
        for i, held in enumerate(inputs.get(port, ()))
        if (start := held.start_ns()) is not None
    ]
    for name, start, step in known[1:]:
        first, origin, _ = known[0]
        if 2 * abs(start - origin) > step:
            late, early, by = (name, first, start - origin) if start > origin else (first, name, origin - start)
            raise InconsistentInputs(
                f"{spec.name!r} takes the first samples of its inputs as one instant, but {late} starts "
                f"{by / NS_PER_S:g} s after {early}. Cut them to one start with `signal.crop`, or give them without "
                "an absolute start when the times they were recorded at do not matter"
            )


_Member = tuple[str, tuple[str, ...], ClockFrame, str | None]
"""One value of an agreeing group: its port, the clocks its worker sees, their anchors, and its recording if it is one.
"""
_CONTENT, _SHOWN = "content:", 8
"""How a clock named by a content starts, and how many of its hexadecimal digits a message shows."""


def _joined(spec: TaskSpec, agree: InputsAgree, members: Sequence[_Member]) -> ClockFrame:
    """Return the anchors of `members`, which sit on one live clock at one start.

    A value that names a clock no anchor binds has no start to compare, and agrees by the clock's name.

    Raises:
        AmbiguousClock: two of them bind one clock to two anchors.
        InconsistentInputs: they are on two live clocks, or on one at two starts, of which one may be unknown.
    """
    group = ClockFrame()
    try:
        for _, _, own, _ in members:
            group = group.joined(own)
    except AmbiguousClock as exc:
        bound = {own.anchors.get(n, n) for _, names, own, _ in members for n in names}
        raise AmbiguousClock(_no_shared_time(spec, agree, members, bound)) from exc
    live = {group.anchors.get(n, n) for _, names, _, _ in members for n in names}
    anchors = {a for a in live if isinstance(a, TimeAnchor)}
    if len(anchors) > 1 or len({group.live_clock(n) for _, names, _, _ in members for n in names}) > 1:
        raise InconsistentInputs(_no_shared_time(spec, agree, members, live))
    return group


def _no_shared_time(
    spec: TaskSpec, agree: InputsAgree, members: Sequence[_Member], live: Iterable[TimeAnchor | str]
) -> str:
    """Return what keeps `members` apart, the clocks `live` they are on, and what to do."""
    named = {(c.clock_id, c.absolute_start_ns) if isinstance(c, TimeAnchor) else (c, None) for c in live}
    timed = any(start is not None for _, start in named)
    shown = sorted(
        (f"{clock[: len(_CONTENT) + _SHOWN]}..." if clock.startswith(_CONTENT) else clock)
        + (f" from {'an unknown start' if start is None else f'{start} ns'}" if timed else "")
        for clock, start in named
    )
    ports = " and ".join(repr(p) for p in dict.fromkeys(agree.ports))
    place = "; times found in clips of it are first moved to it with `signal.place`"
    return (
        f"input {ports} of {spec.name!r}: the values are of two recordings or clips, on different clocks "
        f"({', '.join(shown)}). Give values of one recording at a time"
        f"{place if any(recording is None for _, _, _, recording in members) else ''}"
    )


def job_clocks(spec: TaskSpec, inputs: Mapping[str, Sequence[InputClocks]]) -> JobClocks:
    """Return the clocks of a job of `spec` reading `inputs`, each port's values by reference.

    The values of each `InputsAgree(..., "clock_id")` group must sit on one live clock at one start (`_joined`); their
    values that are not recordings are relabelled onto the group's canonical clock: the first recording's identity,
    else the first port's first clock. Every other value's anchors are merged: a clock two of them bind differently
    is left unbound. The known starts of each `InputsAgree(..., "start")` group must be one (`_require_one_start`).

    Raises:
        AmbiguousClock: an agreeing group binds one clock to two anchors, or one another value binds otherwise.
        InconsistentInputs: an agreeing group's values sit on two live clocks, or on one at two starts, or
            the known starts of a group that starts together are apart.
    """
    for agree in _agreements(spec, "start"):
        _require_one_start(spec, agree, inputs)
    read = {port: [value.as_read() for value in values] for port, values in inputs.items()}
    agreeing = {p for c in _agreements(spec) for p in c.ports}
    strict = ClockFrame()
    relabel: dict[str, dict[str, str]] = {}
    for c in _agreements(spec):
        members = [
            (port, names, own, held.clocks.recording)
            for port in dict.fromkeys(c.ports)
            for (names, own), held in zip(read.get(port, ()), inputs.get(port, ()), strict=True)
            if names
        ]
        strict = strict.joined(_joined(spec, c, members))
        if not members:
            continue
        recordings = [r for _, _, _, r in members if r is not None]
        canonical = recordings[0] if recordings else min(members[0][1])
        for port, names, _, recording in members:
            if recording is None:
                relabel.setdefault(port, {}).update({n: canonical for n in names if n != canonical})
    loose = [own for port, values in read.items() if port not in agreeing for _, own in values]
    for own in loose:
        strict.joined(own.restricted(strict.anchors))
    merged, dropped = ClockFrame.merged(loose)
    frame = ClockFrame.of({**merged.anchors, **strict.anchors})
    unbound = dropped.union(*(v.read_unbound() for values in inputs.values() for v in values)) - set(frame.anchors)
    return JobClocks(frame, {p: dict(m) for p, m in relabel.items() if m}, unbound)


def value_frames(
    frame: ClockFrame, ports: Mapping[str, ValueClocks], elements: Mapping[str, Sequence[ValueClocks]]
) -> tuple[dict[str, ClockFrame], dict[str, tuple[ClockFrame, ...]]]:
    """Return the frame each port and each list item of a result is served on, from its job's `frame`.

    A value gets the job's anchors of its clocks; a value with an `origin` also binds its own clock to its origin's
    live absolute start plus its offset, so two items of one identity each keep their own start.
    """
    return (
        {port: _value_frame(frame, c) for port, c in ports.items()},
        {port: tuple(_value_frame(frame, c) for c in items) for port, items in elements.items()},
    )


def _value_frame(frame: ClockFrame, clocks: ValueClocks) -> ClockFrame:
    own = frame.restricted(clocks.names)
    if clocks.origin is None or clocks.recording is None:
        return own
    source, offset = clocks.origin
    start = frame.anchors.get(source)
    if start is None or start.absolute_start_ns is None:
        return own
    anchor = TimeAnchor(clock_id=clocks.recording, absolute_start_ns=start.absolute_start_ns + offset)
    return ClockFrame.of({**own.anchors, clocks.recording: anchor})


def framed(ref: ResultRef, clocks: JobClocks) -> ResultRef:
    """Return `ref` served on `clocks`, its job's in the run: each port's and item's frame and the unbound clocks."""
    ports, elements = value_frames(clocks.frame, ref.port_clocks, ref.element_clocks)
    update = {"port_frames": ports, "element_frames": elements, "unbound_clocks": tuple(sorted(clocks.unbound))}
    return ref.model_copy(update=update)


def presented(value: object, names: Mapping[str, str]) -> object:
    """Return a value as a worker reads it: a recording or video on its identity at time 0, any other relabelled.

    A recording's absolute start is 0, so a result on a clock of its own carries its offset from the input's zero; no
    live time reaches a worker. `names` relabels a value that is not a recording.
    """
    if isinstance(value, list):
        return [presented(v, names) for v in value]
    if isinstance(value, Recording | Video):
        own = TimeAnchor(clock_id=value.identity, absolute_start_ns=0)
        return value if value.anchor == own else value.model_copy(update={"anchor": own})
    return relabelled(value, names)


def served(
    spec: TaskSpec,
    stored: Mapping[str, object],
    ports: Mapping[str, ClockFrame],
    elements: Mapping[str, Sequence[ClockFrame]],
) -> dict[str, object]:
    """Return stored outputs of `spec` decoded, each port and each list item on its own frame in the run.

    Raises:
        As `decoded`.
    """
    return {
        port: _live(value, ports.get(port, ClockFrame()), elements.get(port, ()))
        for port, value in decoded(spec, stored).items()
    }


def _live(value: object, frame: ClockFrame, items: Sequence[ClockFrame]) -> object:
    if isinstance(value, list) and items:
        return [f.to_live(v) for v, f in zip(value, items, strict=True)]
    return frame.to_live(value)


@dataclass(frozen=True)
class StoredPort:
    """The stored `form` of output `port` of `task`, with its frames in the run and what it is `of`, such as a record.

    The form names its own type, so the task need not be declared.
    """

    task: str
    port: str
    form: object
    frame: ClockFrame = ClockFrame()
    items: Sequence[ClockFrame] = ()
    of: str = ""

    def served(self) -> object:
        """Return the value, as `served` gives it.

        Raises:
            OutputTypeMismatch: no wire format this process has reads the form; the message says what it is of.
            WireFormatRetired: the form is in a retired wire format; a note says what it is of.
        """
        name = f"output {self.port!r} of {self.task!r}{self.of and f' for {self.of}'}"
        try:
            return _live(_read_form(self.form), self.frame, self.items)
        except WireFormatRetired as exc:
            exc.add_note(f"It is {name}.")
            raise
        except ValueError as exc:
            raise OutputTypeMismatch(f"{name} cannot be read: {exc}") from exc


def _read_form(form: object) -> object:
    """Return the value `form` is stored as: each wire form in it, alone or in a list, by the type it names."""
    if isinstance(form, list):
        return [_read_form(f) for f in form]
    return from_wire_form(form) if isinstance(form, Mapping) and "format" in form else form


def decoded(spec: TaskSpec, outputs: Mapping[str, object]) -> dict[str, object]:
    """Return `outputs` with each port declared as a kernel type, or a list of one, read from its wire form.

    Raises:
        OutputTypeMismatch: an output of a kernel-typed port is not a wire form of its declared type, or an absence
            anywhere in the outputs is malformed, or it or a row of embeddings has a cause outside the vocabulary,
            or outputs declared of the same rows (`TaskSpec.same_rows`) differ in their number.
        WireFormatRetired: a stored output is in a retired wire format.
    """
    out = dict(outputs)
    for port, declared in spec.outputs.items():
        if port in outputs:
            out[port] = read_port(spec.name, port, declared, outputs[port])
    try:
        for found in absences_in(out):
            check_cause(found)
        for value in out.values():
            check_rows(value)
    except ValueError as exc:
        raise OutputTypeMismatch(f"an output of {spec.name!r} holds an invalid absence: {exc}") from exc
    try:
        check_same_rows(spec, out)
    except ValueError as exc:
        raise OutputTypeMismatch(str(exc)) from exc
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

    A list with a `Frozen` member holds each member's form under `members`.

    Mappings and sequences are plain `dict`s and `list`s, arrays stay arrays and a file-backed group keeps its source
    and stamp; `held_value` reads it.
    """
    if isinstance(value, Frozen):
        kind = type(value)
        return {"frozen": f"{kind.__module__}:{kind.__qualname__}", "fields": _plain(value.model_dump())}
    if isinstance(value, list) and any(isinstance(v, Frozen) for v in value):
        return {"members": [held_form(v) for v in value]}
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
    if "members" in form:
        return [held_value(m) for m in typing.cast(list[Mapping[str, object]], form["members"])]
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
    spec: TaskSpec, computed: Mapping[str, object], sources: frozenset[str]
) -> tuple[dict[str, object], dict[str, object], list[Rounding]]:
    """Return computed outputs decoded, and as the store holds them, and how their sound was rounded (`pcm.held`).

    `sources` are the identities of the job's input recordings. Both forms hold the rounded sound: a sound on a clock
    of its own, named by its identity, is on the clock its rounded identity names, as is all else on that clock.
    Stored outputs keep the worker's canonical clocks with no absolute start on any anchor, as wire forms without the
    provenance fields a kernel value leaves out of its digest (`Frozen.digest_excluded`), so the same value from two
    nodes has one output identity. The decoded outputs keep the worker's anchors, for `value_clocks`.
    """
    given = decoded(spec, computed)
    read, roundings = _rounded(given, sources)
    canonical = {p: _without_starts(v) for p, v in read.items()}
    outputs = {p: _stored_form(v, given[p], computed[p]) for p, v in canonical.items()}
    return read, {p: _without_provenance(v) for p, v in outputs.items()}, roundings


def _rounded(given: Mapping[str, object], sources: frozenset[str]) -> tuple[dict[str, object], list[Rounding]]:
    read, anchors, roundings = dict(given), dict[str, TimeAnchor](), []
    for port, value in given.items():
        items, sounds = list(value) if isinstance(value, list) else [value], []
        for i, item in enumerate(items):
            if isinstance(item, Audio):
                held = pcm.held(item.read(reader=READER))
                sounds.append(held)
                items[i] = sound = _with_samples(item, held.samples, sources) if held.changed else item
                if sound.anchor != item.anchor:
                    anchors[item.anchor.clock_id] = sound.anchor
        if sounds:
            read[port] = items if isinstance(value, list) else items[0]
            exponents = tuple(sound.exponent for sound in sounds)
            roundings.append(Rounding(port=port, exponents=exponents, moved=max(sound.moved for sound in sounds)))
    return {port: _on_clocks(value, anchors) for port, value in read.items()}, roundings


def _with_samples(sound: Audio, samples: numpy.ndarray, sources: frozenset[str]) -> Audio:
    """Return `sound` with `samples`; on a clock of its own, none of `sources`, it is on the one its identity names."""
    group = RegularGroup(channels=sound.channels, sampling_rate=sound.sampling_rate, data=samples)
    anchor, identity = sound.anchor, Audio.identity_of({Audio.GROUP: group})
    if anchor.clock_id == sound.identity and sound.identity not in sources:
        anchor = TimeAnchor(clock_id=identity, absolute_start_ns=anchor.absolute_start_ns)
    return Audio(groups={Audio.GROUP: group}, anchor=anchor, identity=identity)


def _on_clocks(value: object, anchors: Mapping[str, TimeAnchor]) -> object:
    """Return `value` with each clock of `anchors` moved to its anchor's, the ends of a `TimeMap` too."""
    frame = ClockFrame.of(anchors)
    if isinstance(value, TimeMap):
        return value.model_copy(
            update={"source": frame.live_clock(value.source), "target": frame.live_clock(value.target)}
        )
    return frame.to_live(value)


def _without_starts(value: object) -> object:
    starts = {c: TimeAnchor(clock_id=c, absolute_start_ns=None) for c in clocks_in(value)}
    return ClockFrame.of(starts).to_live(value)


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
