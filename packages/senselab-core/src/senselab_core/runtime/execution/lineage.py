"""What a job read, as its entry and its activities record it: `read_records`, and the `lineage` digest over it."""

from collections.abc import Iterator, Mapping, Sequence
from typing import Annotated, Literal

from pydantic import Field, TypeAdapter
from senselab_worker.digest import identity_digest

from senselab_core.kernel._base import Frozen, NonEmptyStr
from senselab_core.kernel.absent import AbsentClass
from senselab_core.kernel.identity import ContentIdentity, InputIdentity
from senselab_core.runtime.execution.executor import AbsentRead, EntryAddress, Hex64, Producer, Read
from senselab_core.runtime.execution.job import Job

LINEAGE_TAG = "lineage@1"
"""The identity tag of an entry's lineage: its address and its `reads`."""


class InputRead(Frozen):
    """A graph input read on input port `port`: the identity it was bound under."""

    kind: Literal["input"] = "input"
    port: NonEmptyStr
    port_identity: InputIdentity


class ValueRead(Frozen):
    """An upstream value read on input port `port`: the stored output it is, its content identity and hasher digest."""

    kind: Literal["value"] = "value"
    port: NonEmptyStr
    producer: Producer
    port_identity: ContentIdentity
    port_hasher: Hex64


class AbsentValueRead(Frozen):
    """An accepted `Absent` read on input port `port`: its class and cause, content identity and hasher digest.

    `producer` is the output port that stored it, None when no job did; `unnamed` as `AbsentRead`'s.
    """

    kind: Literal["absent"] = "absent"
    port: NonEmptyStr
    cause_class: AbsentClass
    cause: NonEmptyStr
    port_identity: ContentIdentity
    port_hasher: Hex64
    producer: Producer | None = None
    unnamed: bool = False


class DroppedRead(Frozen):
    """The positions of the absent members input port `port` dropped from its list; none when the whole list was one."""

    kind: Literal["dropped"] = "dropped"
    port: NonEmptyStr
    positions: tuple[Annotated[int, Field(ge=0)], ...]


ReadRecord = Annotated[InputRead | ValueRead | AbsentValueRead | DroppedRead, Field(discriminator="kind")]
"""One value a job read, or the members a port dropped."""
READS_FORM: TypeAdapter[tuple[ReadRecord, ...]] = TypeAdapter(tuple[ReadRecord, ...])
"""The `reads` of an entry's recorded context."""
READS_ATTRIBUTE = "senselab:reads"
"""The attribute of every execution and reuse listing what its job read."""


def read_records(job: Job, dropped: Mapping[str, tuple[int, ...]]) -> tuple[ReadRecord, ...]:
    """Return what `job` reads, in port and position order; `dropped` holds each port's dropped positions."""
    found: list[ReadRecord] = []
    for port, identity in sorted(job.call.inputs.items()):
        if port in job.upstream:
            found += [_record(port, ref) for ref in job.upstream[port].refs]
        else:
            found.append(InputRead(port=port, port_identity=identity))
        if port in dropped:
            found.append(DroppedRead(port=port, positions=dropped[port]))
    return tuple(found)


def _record(port: str, ref: Read) -> ReadRecord:
    if isinstance(ref, AbsentRead):
        return AbsentValueRead(
            port=port,
            cause_class=ref.absent.cause_class,
            cause=ref.absent.cause,
            port_identity=ref.port_identity,
            port_hasher=ref.port_hasher,
            producer=ref.producer,
            unnamed=ref.unnamed,
        )
    return ValueRead(port=port, producer=ref.producer, port_identity=ref.port_identity, port_hasher=ref.port_hasher)


def used(reads: Sequence[ReadRecord]) -> Iterator[tuple[str, str]]:
    """Yield the entity each of `reads` uses, by port: a graph input, the output read, an `Absent` no job stored."""
    for read in reads:
        if isinstance(read, DroppedRead):
            continue
        producer = None if isinstance(read, InputRead) else read.producer
        yield read.port, read.port_identity if producer is None else producer.outputs


def lineage_digest(entry: EntryAddress, reads: Sequence[ReadRecord]) -> str:
    """Return the lineage digest of `entry`: over its address and `reads`, each holding its own entry's digest."""
    form = {"entry": entry.model_dump(mode="json"), "reads": READS_FORM.dump_python(tuple(reads), mode="json")}
    return identity_digest(LINEAGE_TAG, form)
