"""A record input that is an output of a stored result: opened at planning, then read from the store by the worker."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from senselab_core.kernel._base import Frozen
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.content import content_identity
from senselab_core.kernel.dataset import StoredInput
from senselab_core.kernel.graph import INPUT, node_splits
from senselab_core.kernel.identity import IdentityPolicy
from senselab_core.kernel.media import clip_span
from senselab_core.kernel.rounds import round_of
from senselab_core.runtime.call import InputMismatch, InputUnreadable, packaged
from senselab_core.runtime.execution.batching import recording_span_ns
from senselab_core.runtime.execution.executor import EntryAddress, InputRef, UpstreamRef
from senselab_core.runtime.execution.job import Upstream
from senselab_core.runtime.execution.outputs import read_element, read_port, value_clocks
from senselab_core.runtime.planner import Plan

STORED = "stored"
"""The key of an input source that is a `StoredRead`."""


class StoredRead(Frozen):
    """Where a graph input is stored: the read `ref` of an output of task `task`, declared `declared`, and its key."""

    ref: UpstreamRef
    task: str
    declared: str
    key: InputRef

    @property
    def upstream(self) -> Upstream:
        """What a job reads of it, as of a result of its own run."""
        return Upstream((self.ref,), self.task, self.declared, outside=True)


def read_stored(given: StoredInput, store: Path | None, policy: IdentityPolicy) -> tuple[object, dict[str, object]]:
    """Return the value of the output `given` names in the store at `store`, and its source in a plan.

    None is the store of the cache. The value is for the checks of a plan; a job's worker reads it again.

    Raises:
        InputUnreadable: the store has no such entry, or it has no such output.
        InputMismatch: the output is absent.
    """
    from senselab_core.runtime.execution.portable import (  # noqa: PLC0415 - imports nodes
        CALL,
        JOB,
        read_context,
        read_entry,
        reading_store,
    )
    from senselab_core.runtime.execution.run import results_root  # noqa: PLC0415 - as above

    address = EntryAddress(checksum=given.checksum, fingerprint=given.fingerprint)
    try:
        opened = reading_store(store or results_root())
    except FileNotFoundError as err:
        raise InputUnreadable(str(err)) from err
    found = read_entry(opened, address, given.outputs)
    if found is None or given.port not in found.outputs:
        raise InputUnreadable(f"output {given.port!r} of the stored result {given.checksum} is not in the store")
    task = read_context(opened, address)[JOB][CALL]["task"]
    declared = packaged().registry.spec(task).outputs[given.port]
    form = found.outputs[given.port]
    value = (
        read_port(task, given.port, declared, form)
        if given.item is None
        else read_element(task, given.port, declared, form, given.item)
    )
    if isinstance(value, Absent):
        raise InputMismatch(f"the stored output {given.port!r} is absent ({value.cause}); leave its record out")
    keyed = content_identity(value, policy)
    ref = UpstreamRef(
        entry=address,
        outputs=given.outputs,
        lineage=found.lineage,
        port=given.port,
        item=given.item,
        port_identity=keyed.identity,
        port_hasher=keyed.hasher,
        length_ns=recording_span_ns(value),
        clocks=value_clocks(value),
        frame=given.frame,
    )
    key = InputRef(
        input_identity=keyed.identity, input_hasher=keyed.hasher, input_span_ns=clip_span(value), span_recorded=True
    )
    read = StoredRead(ref=ref, task=task, declared=declared, key=key)
    return given.frame.to_live(value), {STORED: read.model_dump(mode="json")}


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
