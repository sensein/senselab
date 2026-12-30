"""A record input that is an output of a stored result: opened at planning, then read from the store by the worker."""

from collections.abc import Mapping
from functools import cached_property
from pathlib import Path
from typing import Any, NamedTuple

from senselab_core.kernel._base import Frozen
from senselab_core.kernel.content import Keyed, content_identity
from senselab_core.kernel.dataset import StoredInput
from senselab_core.kernel.declare import kernel_types, list_item
from senselab_core.kernel.graph import INPUT, node_splits
from senselab_core.kernel.identity import IdentityPolicy
from senselab_core.kernel.media import clip_span
from senselab_core.kernel.rounds import round_of
from senselab_core.kernel.signals import Audio, RegularSeries, Sequenced
from senselab_core.runtime.call import InputMismatch, InputUnreadable, packaged
from senselab_core.runtime.datasets import Opened
from senselab_core.runtime.execution.executor import CutFile, EntryAddress, Hex64, InputRef, UpstreamRef, ValueClocks
from senselab_core.runtime.execution.job import Upstream, recording_span_ns
from senselab_core.runtime.execution.outputs import PORTS, read_port, value_clocks
from senselab_core.runtime.planner import Plan

STORED = "stored"
"""The key of an input source that is a `StoredRead`."""
_SOUND = "audio"
_RECORDINGS = frozenset({_SOUND, "recording", "regular-recording", "accelerometry", "video", "video-blob"})
"""The names of the wire formats whose values have a recording's clock (`ValueClocks.recording`)."""


class StoredRead(Frozen):
    """Where a graph input is stored: the read `ref` of an output of task `task`, declared `declared`, and its key.

    `port_type` is the type of the input it was opened for, and `policy` the digest of the identity policy it was
    opened under. `cut` is each file the job that made it read that ends too early.
    """

    ref: UpstreamRef
    task: str
    declared: str
    key: InputRef
    port_type: str
    policy: Hex64
    cut: tuple[CutFile, ...] = ()

    @property
    def upstream(self) -> Upstream:
        """What a job reads of it, as of a result of its own run."""
        return Upstream((self.ref,), self.task, self.declared, outside={self.ref: (self.task, self.declared)})


class _Part(NamedTuple):
    """An output port or an item of one, as a plan needs it: `value` is None for a `sound`, whose samples it drops."""

    keyed: Keyed
    length_ns: int | None
    clocks: ValueClocks
    sound: bool
    value: object = None


class StoredInputs:
    """Opens outputs of stored results for one plan, whose identity policy is `policy`.

    `store` is where the results are, None the store of the cache. The context of an entry is read once. The value of a
    sound, or of an item that is one, is not read when its entry records its identity under `policy`'s rules; any other
    port is read once for all of its items, and a whole list each time a record names it. A job's worker reads the
    value itself, and checks its identity.
    """

    def __init__(self, store: Path | None, policy: IdentityPolicy) -> None:
        """Open nothing yet."""
        self._root, self._policy = store, policy
        self._contexts: dict[EntryAddress, Mapping[str, Any]] = {}
        self._parts: dict[tuple[EntryAddress, str], list[_Part]] = {}

    @cached_property
    def _store(self) -> Any:  # noqa: ANN401 - pydra's `PortableStore`
        from senselab_core.runtime.execution import portable  # noqa: PLC0415 - imports nodes
        from senselab_core.runtime.execution.run import results_root  # noqa: PLC0415 - as above

        return portable.reading_store(self._root or results_root())

    def open(self, given: StoredInput, port_type: str) -> Opened:
        """Open the output `given` names for a port of `port_type`.

        Raises:
            InputUnreadable: the store has no such entry, or it has no such output or item.
            InputMismatch: the output is absent, or is a sound and `port_type` takes none.
        """
        from senselab_core.runtime.execution import portable  # noqa: PLC0415 - imports nodes

        address = EntryAddress(checksum=given.checksum, fingerprint=given.fingerprint)
        named = f"output {given.port!r} of the stored result {given.checksum}"
        try:
            if address not in self._contexts:
                self._contexts[address] = portable.read_context(self._store, address)
        except (OSError, ValueError) as err:
            raise InputUnreadable(f"{named} is not in the store: {err}") from err
        context = self._contexts[address]
        section = context[portable.JOB]
        if portable.recorded_output(context) != given.outputs or given.port not in section[PORTS]:
            raise InputUnreadable(f"{named} is not in the store")
        if given.port in section[portable.ABSENT_PORTS]:
            raise InputMismatch(f"{named} is absent; a stored absence cannot be given as an input yet")
        task = section[portable.CALL]["task"]
        declared = packaged().registry.spec(task).outputs[given.port]
        try:
            part = self._part(address, given, context, declared)
        except (OSError, LookupError, ValueError) as err:
            raise InputUnreadable(f"{named} cannot be read: {err}") from err
        if part is None:
            raise InputUnreadable(f"{named} has no item {given.item}")
        if part.sound and not _takes_sound(port_type):
            raise InputMismatch(f"{named} is a sound, and the input takes a {port_type}")
        ref = UpstreamRef(
            entry=address,
            outputs=given.outputs,
            lineage=section[portable.LINEAGE],
            port=given.port,
            item=given.item,
            port_identity=part.keyed.identity,
            port_hasher=part.keyed.hasher,
            length_ns=part.length_ns,
            clocks=part.clocks,
            frame=given.frame,
            item_clocks=tuple(value_clocks(v) for v in part.value) if isinstance(part.value, list) else (),
            item_frames=given.item_frames,
        )
        key = InputRef(
            input_identity=part.keyed.identity,
            input_hasher=part.keyed.hasher,
            input_span_ns=clip_span(part.value),
            span_recorded=True,
        )
        policy = self._policy.digest()
        cut = tuple(CutFile.model_validate(c) for c in portable.recorded_cuts(context))
        read = StoredRead(ref=ref, task=task, declared=declared, key=key, port_type=port_type, policy=policy, cut=cut)
        source = {STORED: read.model_dump(mode="json")}
        if part.sound:
            return Opened(source, identity=part.keyed.identity)
        return Opened(source, given.frame.to_live(part.value))

    def _part(
        self, address: EntryAddress, given: StoredInput, context: Mapping[str, Any], declared: str
    ) -> _Part | None:
        """Return the output or item `given` names; None when a list has no such item, or the output is no list."""
        listed = list_item(declared) is not None
        if listed and given.item is None:
            return self._described(self._value(address, given.port, context, declared))
        if given.item is not None and not listed:
            return None
        key, index = (address, given.port), given.item or 0
        if key not in self._parts:
            recorded = self._recorded(address, given.port, context, listed)
            if recorded is None:
                value = self._value(address, given.port, context, declared)
                recorded = [self._described(v) for v in (value if isinstance(value, list) else [value])]
            self._parts[key] = recorded
        return self._parts[key][index] if index < len(self._parts[key]) else None

    def _recorded(
        self, address: EntryAddress, port: str, context: Mapping[str, Any], listed: bool
    ) -> list[_Part] | None:
        """Return what the entry records of the sound `port`, or of each item of its list.

        None when one is no sound, or the entry was recorded under other rules than the plan's.
        """
        from senselab_core.runtime.execution import portable  # noqa: PLC0415 - imports nodes
        from senselab_core.runtime.execution.nodes import ELEMENTS  # noqa: PLC0415 - as above

        section, name = context[portable.JOB], f"{ELEMENTS}{port}"
        kinds = {tag.split("@", 1)[0] for tag in portable.recorded_formats(context)} & _RECORDINGS
        clocks = section[portable.ELEMENT_CLOCKS].get(port, []) if listed else [section[portable.PORT_CLOCKS][port]]
        sounds = bool(clocks) and kinds == {_SOUND} and all(c["recording"] is not None for c in clocks)
        if not sounds or portable.other_slice(context, self._policy):
            return None
        if listed:
            entry = portable.entry_ref(self._store, address)
            keyed = self._store.read(entry, None, outputs=(name,)).outputs[name]
            lengths = section[portable.ELEMENT_LENGTHS].get(port, [])
        else:
            keyed, lengths = [section[PORTS][port]], [section[portable.LENGTHS][port]]
        return [
            _Part(Keyed(**k), length, ValueClocks.model_validate(c), sound=True)
            for k, length, c in zip(keyed, lengths, clocks, strict=True)
        ]

    def _value(self, address: EntryAddress, port: str, context: Mapping[str, Any], declared: str) -> object:
        from senselab_core.runtime.execution import portable  # noqa: PLC0415 - imports nodes

        task = context[portable.JOB][portable.CALL]["task"]
        return read_port(task, port, declared, portable.stored_port(self._store, address, port))

    def _described(self, value: object) -> _Part:
        sound = isinstance(value, Audio)
        found = content_identity(value, self._policy), recording_span_ns(value), value_clocks(value)
        return _Part(*found, sound=sound, value=None if sound else value)


def _takes_sound(port_type: str) -> bool:
    """Whether a port of `port_type` takes an `Audio`: it is of one of its types, or of none the kernel checks."""
    wanted = kernel_types().get(port_type)
    return list_item(port_type) is None and (wanted is None or wanted in (*Audio.__mro__, RegularSeries, Sequenced))


def reread(placed: Plan, store: Path | None, policy: IdentityPolicy) -> dict[str, Any]:
    """Return the input sources of `placed`, each stored output that was opened under another policy opened again.

    Raises:
        InputUnreadable: as `StoredInputs.open`.
    """
    stored = StoredInputs(store, policy)

    def under(source: object) -> object:
        read = stored_read(source)
        if read is None or read.policy == policy.digest():
            return source
        ref = read.ref
        address = {"checksum": ref.entry.checksum, "fingerprint": ref.entry.fingerprint}
        given = StoredInput(
            **address, outputs=ref.outputs, port=ref.port, item=ref.item, frame=ref.frame, item_frames=ref.item_frames
        )
        return stored.open(given, read.port_type).source

    rows: Any = placed.sources.get("rows", ())
    return {**placed.sources, "rows": [{port: under(source) for port, source in row.items()} for row in rows]}


def stored_read(source: object) -> StoredRead | None:
    """Return the read an input `source` of a plan names, None for one that is a path, a JSON value or held."""
    if isinstance(source, Mapping) and set(source) == {STORED}:
        return StoredRead.model_validate(source[STORED])
    return None


def record_of(placed: Plan, node: str, element: tuple[int, ...]) -> int:
    """Return the manifest row whose graph inputs the job of `node` at `element` reads."""
    per_record = node_splits(placed.graph)[round_of(placed.graph, node)[0]][:1] == (INPUT,)
    return element[0] if per_record else 0


def read_by(placed: Plan, node: str, element: tuple[int, ...], name: str) -> StoredRead | None:
    """Return the read of graph input `name` by the job of `node` at `element`, None when it is no stored output."""
    rows: Any = placed.sources.get("rows", ())
    row = record_of(placed, node, element)
    return stored_read(rows[row].get(name)) if row < len(rows) else None
