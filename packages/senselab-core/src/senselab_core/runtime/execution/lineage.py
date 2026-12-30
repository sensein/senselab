"""What a job read, as its entry and its activities record it: `read_records`, and the `lineage` digest over it."""

import itertools
from collections.abc import Iterator, Mapping, Sequence
from typing import Annotated, Literal, cast

from pydantic import Field, TypeAdapter
from senselab_worker.digest import identity_digest

from senselab_core.kernel._base import Frozen, NonEmptyStr
from senselab_core.kernel.absent import Absent, AbsentClass
from senselab_core.kernel.content import input_identity
from senselab_core.kernel.identity import ContentIdentity, IdentityPolicy, InputIdentity, is_gather
from senselab_core.runtime.execution.absence import absent_read, to_pydra
from senselab_core.runtime.execution.executor import AbsentRead, EntryAddress, GivenRead, Hex64, Producer, Read
from senselab_core.runtime.execution.job import Job

LINEAGE_TAG = "lineage@1"
"""The identity tag of an entry's lineage: its address and its `reads`."""


class InputRead(Frozen):
    """A graph input read on input port `port`: the identity it was bound under.

    `position` is that of a member of a list given as the input, None for an input that is one value.
    """

    kind: Literal["input"] = "input"
    port: NonEmptyStr
    port_identity: InputIdentity
    position: Annotated[int, Field(ge=0)] | None = None


class ValueRead(Frozen):
    """An upstream value read on input port `port`: the stored output it is, its content identity and hasher digest."""

    kind: Literal["value"] = "value"
    port: NonEmptyStr
    producer: Producer
    port_identity: ContentIdentity
    port_hasher: Hex64


class AbsentValueRead(Frozen):
    """An accepted `Absent` read on input port `port`: its class and cause, content identity and hasher digest.

    `producer` is the output port that stored it, None when no job did; `unnamed` as `AbsentRead`'s. `position` is that
    of a member of a list given as a graph input, None for any other.
    """

    kind: Literal["absent"] = "absent"
    port: NonEmptyStr
    cause_class: AbsentClass
    cause: NonEmptyStr
    port_identity: ContentIdentity
    port_hasher: Hex64
    producer: Producer | None = None
    unnamed: bool = False
    position: Annotated[int, Field(ge=0)] | None = None


class DroppedRead(Frozen):
    """An absent member input port `port` dropped from its list: its position there, its class and its cause.

    `position` is None when one `Absent` stood for the whole list. `producer` is the output port that stored it, None
    when no job did; `unnamed` is true when it cannot be known whether one did.
    """

    kind: Literal["dropped"] = "dropped"
    port: NonEmptyStr
    position: Annotated[int, Field(ge=0)] | None
    cause_class: AbsentClass
    cause: NonEmptyStr
    producer: Producer | None = None
    unnamed: bool = False


ReadRecord = Annotated[InputRead | ValueRead | AbsentValueRead | DroppedRead, Field(discriminator="kind")]
"""One value a job read, or one absent member a port dropped."""
READS_FORM: TypeAdapter[tuple[ReadRecord, ...]] = TypeAdapter(tuple[ReadRecord, ...])
"""The `reads` of an entry's recorded context."""
NOT_GIVEN = "not_given"
"""The key of an entry's `senselab` section naming the optional inputs the job was not given (`TaskSpec.optional`)."""
NOT_GIVEN_ATTRIBUTE = "senselab:notGiven"
"""The attribute of an execution or a reuse naming the optional inputs its job was not given."""
READS_ATTRIBUTE = "senselab:reads"
"""The attribute of every execution and reuse listing what its job read."""


def read_records(job: Job, dropped: Sequence[DroppedRead], policy: IdentityPolicy) -> tuple[ReadRecord, ...]:
    """Return what `job` reads, by port, in position order, and after them the members of `dropped` the port dropped.

    `job.values` holds the value of each graph input.
    """
    found: list[ReadRecord] = []
    for port, identity in sorted(job.call.inputs.items()):
        if port in job.upstream:
            gone = {read.position for read in dropped if read.port == port}
            places = (place for place in itertools.count() if place not in gone)
            found += [_record(port, ref, place) for ref, place in zip(job.upstream[port].refs, places, strict=False)]
        elif port in job.origins:
            found.append(_record(port, job.origins[port]))
        else:
            found += given_records({port: (identity, job.values[port])}, policy)
        found += [read for read in dropped if read.port == port]
    return tuple(found)


def given_records(given: Mapping[str, tuple[InputIdentity, object]], policy: IdentityPolicy) -> tuple[ReadRecord, ...]:
    """Return the records of values given on ports, each with the identity it was bound under, in port order.

    A list bound member by member has one for each member, and an `Absent` one of its class and cause.
    """
    found: list[ReadRecord] = []
    for port, (identity, value) in sorted(given.items()):
        members = enumerate(cast("list[object]", value)) if is_gather(identity) else [(None, value)]
        for position, member in members:
            if isinstance(member, Absent):
                absent = _record(port, absent_read(to_pydra(member), None, policy))
                found.append(absent.model_copy(update={"unnamed": False, "position": position}))
            else:
                own = identity if position is None else input_identity(member)
                found.append(InputRead(port=port, port_identity=own, position=position))
    return tuple(found)


def _record(port: str, ref: Read, position: int | None = None) -> ReadRecord:
    if isinstance(ref, GivenRead):
        return InputRead(port=port, port_identity=ref.port_identity, position=position)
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
    """Yield the entity each of `reads` uses, by port: a graph input, the output read, an accepted `Absent`.

    An `Absent` no job stored is used by its own identity when it was accepted, and is no entity when it was dropped.
    """
    for read in reads:
        producer = None if isinstance(read, InputRead) else read.producer
        if producer is not None:
            yield read.port, producer.outputs
        elif not isinstance(read, DroppedRead):
            yield read.port, read.port_identity


def lineage_digest(entry: EntryAddress, reads: Sequence[ReadRecord]) -> str:
    """Return the lineage digest of `entry`: over its address and `reads`, each holding its own entry's digest."""
    form = {"entry": entry.model_dump(mode="json"), "reads": READS_FORM.dump_python(tuple(reads), mode="json")}
    return identity_digest(LINEAGE_TAG, form)
