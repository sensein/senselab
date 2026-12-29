"""The values calls gave: each known by the object itself while it lives, so the next call names where it came from."""

import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from senselab_core.kernel.absent import Absent
from senselab_core.kernel.content import input_identity
from senselab_core.kernel.dataset import StoredInput
from senselab_core.kernel.identity import IdentityPolicy, InputIdentity
from senselab_core.kernel.time import ClockFrame
from senselab_core.runtime.call import InputMismatch, InputUnreadable
from senselab_core.runtime.execution.ancestry import GivenToCall
from senselab_core.runtime.execution.executor import Stored, UpstreamRef
from senselab_core.runtime.execution.stored_inputs import StoredInputs, stored_read
from senselab_core.runtime.keys import graph_input_identity


@dataclass(frozen=True, eq=False)
class Handed:
    """An output a call gave: where it is stored, the lineage digest of its entry and what the call read."""

    where: StoredInput
    lineage: str
    step: GivenToCall


HANDED: dict[int, tuple[weakref.ref[object], Handed | None]] = {}
"""What is known of each value given out that still lives, by its `id`: None for one that two outputs are."""


def give_out(
    outputs: Mapping[str, object],
    stored: Stored,
    step: GivenToCall,
    ports: Mapping[str, ClockFrame],
    elements: Mapping[str, Sequence[ClockFrame]],
) -> None:
    """Remember each value of `outputs`, or item of a list, as an output of `stored` on its frame."""
    for port, value in outputs.items():
        items = value if isinstance(value, list) else None
        frames = elements.get(port, ())
        for i, member in enumerate([value] if items is None else items):
            frame = ports.get(port, ClockFrame()) if items is None or not frames else frames[i]
            where = StoredInput(
                checksum=stored.entry.checksum,
                fingerprint=stored.entry.fingerprint,
                outputs=stored.outputs,
                port=port,
                item=None if items is None else i,
                frame=frame,
            )
            _remember(member, Handed(where, stored.lineage, step))


def _remember(value: object, handed: Handed) -> None:
    """Hold `handed` for `value`; a value of a type that cannot be referred to weakly, such as text, is not known."""
    at = id(value)

    def forget(gone: weakref.ref[object]) -> None:
        if at in HANDED and HANDED[at][0] is gone:
            del HANDED[at]

    try:
        ref = weakref.ref(value, forget)
    except TypeError:
        return
    held = HANDED.get(at)
    HANDED[at] = (ref, handed if held is None or held[0]() is not value else None)


def came_from(
    value: object, identity: InputIdentity, port_type: str, stored: StoredInputs, policy: IdentityPolicy
) -> tuple[UpstreamRef, GivenToCall] | None:
    """Return the stored output `value` is, bound as `identity`, and what the call that gave it read.

    None when it is not known: the object was given out by no call or by two; it is no longer what its entry gives on
    the clocks it was given out on, where of a sound the samples are compared, under `policy`; or `stored` has not that
    entry or cannot give it to a `port_type`.
    """
    ref, handed = HANDED.get(id(value), (None, None))
    if ref is None or ref() is not value or handed is None or isinstance(value, Absent):
        return None
    try:
        opened = stored.open(handed.where, port_type)
    except (InputUnreadable, InputMismatch):
        return None
    read = stored_read(opened.source)
    if read is None or read.ref.lineage != handed.lineage:
        return None
    if opened.identity is None:
        same = identity == input_identity(opened.value)
    else:
        same = graph_input_identity(identity, value, policy) == read.key
    return (read.ref, handed.step) if same else None
