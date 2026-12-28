"""A record input that is an output of a stored result: opened at planning, then read from the store by the worker."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from senselab_core.kernel._base import Frozen
from senselab_core.kernel.content import Keyed, content_identity
from senselab_core.kernel.dataset import StoredInput
from senselab_core.kernel.declare import kernel_types
from senselab_core.kernel.graph import INPUT, node_splits
from senselab_core.kernel.identity import IdentityPolicy
from senselab_core.kernel.media import clip_span
from senselab_core.kernel.rounds import round_of
from senselab_core.kernel.signals import Audio, RegularSeries, Sequenced
from senselab_core.kernel.wire import type_tag
from senselab_core.runtime.call import InputMismatch, InputUnreadable, packaged
from senselab_core.runtime.datasets import Opened
from senselab_core.runtime.execution.executor import EntryAddress, Hex64, InputRef, UpstreamRef, ValueClocks
from senselab_core.runtime.execution.job import Upstream, recording_span_ns
from senselab_core.runtime.execution.outputs import PORTS, read_element, read_port, value_clocks
from senselab_core.runtime.planner import Plan

STORED = "stored"
"""The key of an input source that is a `StoredRead`."""


class StoredRead(Frozen):
    """Where a graph input is stored: the read `ref` of an output of task `task`, declared `declared`, and its key.

    `port_type` is the type of the input it was opened for, and `policy` the digest of the identity policy it was
    opened under.
    """

    ref: UpstreamRef
    task: str
    declared: str
    key: InputRef
    port_type: str
    policy: Hex64

    @property
    def upstream(self) -> Upstream:
        """What a job reads of it, as of a result of its own run."""
        return Upstream((self.ref,), self.task, self.declared, outside=True)


def read_stored(given: StoredInput, port_type: str, store: Path | None, policy: IdentityPolicy) -> Opened:
    """Open the output `given` names in the store at `store`, None the store of the cache, for a port of `port_type`.

    The samples of an audio are not read when its entry records its identity under `policy`'s rules; any other output is
    read, for the checks of a plan. A job's worker reads the value itself, and checks its identity.

    Raises:
        InputUnreadable: the store has no such entry, or it has no such output.
        InputMismatch: the output is absent.
    """
    from senselab_core.runtime.execution import portable  # noqa: PLC0415 - imports nodes
    from senselab_core.runtime.execution.run import results_root  # noqa: PLC0415 - as above

    address = EntryAddress(checksum=given.checksum, fingerprint=given.fingerprint)
    named = f"output {given.port!r} of the stored result {given.checksum}"
    try:
        opened = portable.reading_store(store or results_root())
        context = portable.read_context(opened, address)
    except (OSError, ValueError) as err:
        raise InputUnreadable(f"{named} is not in the store: {err}") from err
    section = context[portable.JOB]
    if portable.recorded_output(context) != given.outputs or given.port not in section[PORTS]:
        raise InputUnreadable(f"{named} is not in the store")
    if given.port in section[portable.ABSENT_PORTS]:
        raise InputMismatch(f"{named} is absent; a stored absence cannot be given as an input yet")
    task = section[portable.CALL]["task"]
    declared = packaged().registry.spec(task).outputs[given.port]
    clocks = ValueClocks.model_validate(section[portable.PORT_CLOCKS].get(given.port) or {})
    described = (
        kernel_types().get(port_type) in (*Audio.__mro__, RegularSeries, Sequenced)
        and [tag.split(".", 1)[0] for tag in portable.recorded_formats(context)] == [type_tag(Audio)]
        and clocks.recording is not None
        and given.item is None
        and not portable.other_slice(context, policy)
    )
    if described:
        value, keyed = None, Keyed(**section[PORTS][given.port])
        length = section[portable.LENGTHS][given.port]
    else:
        held = portable.read_entry(opened, address, given.outputs)
        if held is None:
            raise InputUnreadable(f"{named} cannot be read")
        wire = held.outputs[given.port]
        value = (
            read_port(task, given.port, declared, wire)
            if given.item is None
            else read_element(task, given.port, declared, wire, given.item)
        )
        keyed, length, clocks = content_identity(value, policy), recording_span_ns(value), value_clocks(value)
    ref = UpstreamRef(
        entry=address,
        outputs=given.outputs,
        lineage=section[portable.LINEAGE],
        port=given.port,
        item=given.item,
        port_identity=keyed.identity,
        port_hasher=keyed.hasher,
        length_ns=length,
        clocks=clocks,
        frame=given.frame,
    )
    key = InputRef(
        input_identity=keyed.identity, input_hasher=keyed.hasher, input_span_ns=clip_span(value), span_recorded=True
    )
    read = StoredRead(ref=ref, task=task, declared=declared, key=key, port_type=port_type, policy=policy.digest())
    source = {STORED: read.model_dump(mode="json")}
    if value is None:
        return Opened(source, identity=keyed.identity)
    return Opened(source, given.frame.to_live(value))


def reread(placed: Plan, store: Path | None, policy: IdentityPolicy) -> dict[str, Any]:
    """Return the input sources of `placed`, each stored output that was opened under another policy opened again.

    Raises:
        InputUnreadable: as `read_stored`.
    """

    def under(source: object) -> object:
        read = stored_read(source)
        if read is None or read.policy == policy.digest():
            return source
        ref = read.ref
        address = {"checksum": ref.entry.checksum, "fingerprint": ref.entry.fingerprint}
        given = StoredInput(**address, outputs=ref.outputs, port=ref.port, item=ref.item, frame=ref.frame)
        return read_stored(given, read.port_type, store, policy).source

    rows: Any = placed.sources.get("rows", ())
    return {**placed.sources, "rows": [{port: under(source) for port, source in row.items()} for row in rows]}


def stored_read(source: object) -> StoredRead | None:
    """Return the read an input `source` of a plan names, None for one that is a path, a JSON value or held."""
    if isinstance(source, Mapping) and set(source) == {STORED}:
        return StoredRead.model_validate(source[STORED])
    return None


def read_by(placed: Plan, node: str, element: tuple[int, ...], name: str) -> StoredRead | None:
    """Return the read of graph input `name` by the job of `node` at `element`, None when it is no stored output."""
    rows: Any = placed.sources.get("rows", ())
    per_record = node_splits(placed.graph)[round_of(placed.graph, node)[0]][:1] == (INPUT,)
    row = element[0] if per_record else 0
    return stored_read(rows[row].get(name)) if row < len(rows) else None
