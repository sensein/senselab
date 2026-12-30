"""`Absent` at the runtime's edges: the cause vocabulary, pydra's `Absent`, and the classes a job's outputs hold.

`check_cause` refuses a cause outside `data/absent_causes.yaml` where an absence enters the runtime (a backend's
output, a pydra `Absent`), and `check_rows` that of a row of `EmbeddingRows` or of a value that
`EmbeddingGroups` or `WordAgreement` names as absent. `to_pydra` and `from_pydra` map a kernel
`Absent` to pydra's, whose free-text cause is `<class>:<cause>`. `absences_in` finds every absence in a job's outputs
and `classes_in` their classes, which the job's recorded context notes so that an environment absence is not served.
`check_accepted` refuses an absence inside a value read for a port that does not accept one, which pydra, reading
references, does not see, and `absent_read` gives an accepted `Absent` as the value a job reads. `refuse_absent_nodes`
refuses a node pydra found absent as a whole.
"""

from collections.abc import Iterator, Mapping
from functools import cache
from typing import Any, NamedTuple, Self, get_args

from pydantic import model_validator
from senselab_worker.faults import ContentFault

from senselab_core.kernel._base import Frozen, NonEmptyStr
from senselab_core.kernel.absent import Absent, AbsentClass
from senselab_core.kernel.content import content_identity
from senselab_core.kernel.declare import TaskSpec
from senselab_core.kernel.embedding_groups import EmbeddingGroups
from senselab_core.kernel.formats import ABSENT_CAUSES_FORMAT, readable
from senselab_core.kernel.identity import IdentityPolicy
from senselab_core.kernel.reduced_embeddings import ReducedEmbeddings
from senselab_core.kernel.results import EmbeddingRows, Intervals
from senselab_core.kernel.wire import from_wire_form
from senselab_core.kernel.word_agreement import WordAgreement
from senselab_core.runtime.execution.executor import AbsentRead, Producer
from senselab_core.runtime.storage import load_policy_values
from senselab_core.vendor.pydra.engine.absent import NOT_ROUTED
from senselab_core.vendor.pydra.engine.absent import Absent as PydraAbsent
from senselab_core.vendor.pydra.engine.absent import AbsentNotAccepted as PydraAbsentNotAccepted
from senselab_core.vendor.pydra.engine.runner import Round

ABSENT_FORMAT = str(Absent.model_fields["format"].default)
"""The format tag of an `Absent`'s wire form."""
ENVIRONMENT: AbsentClass = "environment"
UNREADABLE = "unreadable"
"""The `content` cause of an input file that is not what its port reads: the file is at fault, not the recording."""


class UnknownCause(ValueError):
    """An absence names a cause or class outside the vocabulary."""


class AbsentNotAccepted(PydraAbsentNotAccepted, ContentFault):  # type: ignore[misc]  # pydra is untyped
    """A value read for an input port holds an `Absent`, and the port's task does not accept one there."""


class AbsentCauses(Frozen):
    """The causes of an `Absent` by class: a cause belongs to one class."""

    content: tuple[NonEmptyStr, ...]
    environment: tuple[NonEmptyStr, ...]

    @model_validator(mode="after")
    def _causes_are_distinct_words(self) -> Self:
        every = (*self.content, *self.environment)
        if len(set(every)) != len(every) or any(":" in c for c in every):
            raise ValueError("an absent cause is listed once, in one class, and holds no ':'")
        return self

    def of(self, cause_class: str) -> tuple[str, ...]:
        """Return the causes of `cause_class`."""
        return {"content": self.content, "environment": self.environment}.get(cause_class, ())

    @classmethod
    def load_default(cls) -> Self:
        """Return the vocabulary in `data/absent_causes.yaml`.

        Raises:
            ValueError: if the file lacks the format or a class.
        """
        return cls.model_validate(
            load_policy_values("senselab_core.runtime", "absent_causes.yaml", ABSENT_CAUSES_FORMAT)
        )


@cache
def vocabulary() -> AbsentCauses:
    """Return the packaged vocabulary of causes."""
    return AbsentCauses.load_default()


def _unknown(what: str) -> UnknownCause:
    v = vocabulary()
    return UnknownCause(f"{what}; causes: content {list(v.content)}, environment {list(v.environment)}")


def check_cause(absent: Absent) -> Absent:
    """Return `absent` when its cause is in the vocabulary of its class.

    Raises:
        UnknownCause: naming the cause and the vocabulary.
    """
    if absent.cause not in vocabulary().of(absent.cause_class):
        raise _unknown(f"{absent.cause!r} is not a {absent.cause_class} cause")
    return absent


def check_rows(value: object) -> None:
    """Return when what `value`, or each member of a list, says to be missing has content causes.

    That is the rows without an embedding of `EmbeddingRows` and `ReducedEmbeddings`, and the absent values of
    `EmbeddingGroups`, `ReducedEmbeddings` and `WordAgreement`.

    Raises:
        UnknownCause: naming the cause and the vocabulary.
    """
    for held in value if isinstance(value, list) else [value]:
        causes: tuple[str | None, ...] = ()
        if isinstance(held, EmbeddingRows):
            causes = held.missing
        elif isinstance(held, ReducedEmbeddings):
            causes = (*held.missing, *held.absent_cause)
        elif isinstance(held, EmbeddingGroups | WordAgreement):
            causes = held.absent_cause
        for cause in sorted({cause for cause in causes if cause is not None}):
            check_cause(Absent(cause_class="content", cause=cause))


def check_same_rows(spec: TaskSpec, outputs: Mapping[str, object]) -> None:
    """Return when the outputs `spec` declares of the same rows (`same_rows`), the absent ones aside, have as many.

    Raises:
        ValueError: naming each output and its number of rows.
    """
    held = {port: outputs.get(port) for port in spec.same_rows or ()}
    counts = {
        port: len(value.missing if isinstance(value, EmbeddingRows) else value.start_ns)
        for port, value in held.items()
        if isinstance(value, EmbeddingRows | Intervals)
    }
    if len(set(counts.values())) > 1:
        raise ValueError(f"{spec.name!r} gives different numbers of rows for the same things: {counts}")


def to_pydra(absent: Absent) -> PydraAbsent:
    """Return pydra's `Absent` for `absent`: cause `<class>:<cause>` (`not-routed` as pydra spells it), same source.

    Raises:
        UnknownCause: the cause is not in the vocabulary.
    """
    checked = check_cause(absent)
    cause = NOT_ROUTED if (checked.cause_class, checked.cause) == ("content", NOT_ROUTED) else None
    return PydraAbsent(cause=cause or f"{checked.cause_class}:{checked.cause}", source=checked.source)


def from_pydra(absent: PydraAbsent) -> Absent:
    """Return the kernel `Absent` of pydra's: `<class>:<cause>` split, pydra's own `not-routed` a content cause.

    Raises:
        UnknownCause: the cause is not `<class>:<cause>` of the vocabulary.
    """
    cause_class, _, cause = absent.cause.partition(":")
    if absent.cause == NOT_ROUTED:
        cause_class, cause = "content", NOT_ROUTED
    elif cause_class not in get_args(AbsentClass) or not cause:
        raise _unknown(f"{absent.cause!r} is not '<class>:<cause>'")
    return check_cause(Absent.model_validate({"cause_class": cause_class, "cause": cause, "source": absent.source}))


def absences_in(outputs: object) -> Iterator[Absent]:
    """Yield each absence held in `outputs`, a value or wire form, however deeply nested.

    Raises:
        ValueError: a form of the absent format does not validate.
    """
    pending: list[Any] = [outputs]
    while pending:
        item = pending.pop()
        if isinstance(item, Mapping) and readable(ABSENT_FORMAT, item.get("format")):
            item = from_wire_form(item)
        if isinstance(item, Absent):
            yield item
        elif isinstance(item, Mapping):
            pending.extend(item.values())
        elif isinstance(item, (list, tuple)):
            pending.extend(item)


class Absences(NamedTuple):
    """What an entry records of its absences: whether one is of the environment, and each port that is wholly one."""

    environment: bool
    ports: Mapping[str, Absent]


def absent_read(value: PydraAbsent, producer: Producer | None, policy: IdentityPolicy) -> AbsentRead:
    """Return the read of the accepted pydra `Absent` `value`: its kernel `Absent` and content identity under `policy`.

    The identity is of its class and cause alone, whichever job gave it.

    `producer` is the output port that stored it, None when no job did. Every `Absent` in a graph names its source: the
    job and port that gave it, the gate or merge that made it, or its node when absent at plan time. One that names none
    is read as `unnamed`.

    Raises:
        UnknownCause: as `from_pydra`.
    """
    absent = from_pydra(value)
    identity, hasher = content_identity(absent.model_copy(update={"source": None}), policy)
    unnamed = producer is None and value.source is None
    return AbsentRead(absent=absent, port_identity=identity, port_hasher=hasher, producer=producer, unnamed=unnamed)


ABSENT_SETTLED = ("gated", "absent")
"""How pydra settles a job it completes absent: a gate's, or one reading an `Absent` it propagates."""


class AbsentNodeFound(RuntimeError):
    """pydra found a node absent as a whole; senselab compiles no node pydra reports so, and records none."""


def refuse_absent_nodes(rnd: Round) -> None:
    """Return when pydra found no node of round `rnd` absent as a whole.

    Raises:
        AbsentNodeFound: naming the nodes.
    """
    if rnd.absent_nodes:
        raise AbsentNodeFound(f"pydra found {[n.node for n in rnd.absent_nodes]} absent as a whole")


def check_accepted(spec: TaskSpec, port: str, value: object) -> None:
    """Return when `value`, read for input `port` of task `spec`, holds no `Absent` or the port accepts one.

    Raises:
        AbsentNotAccepted: naming the task, the port and the cause.
    """
    if port in spec.accepting:
        return
    found = next(absences_in(value), None)
    if found is not None:
        raise AbsentNotAccepted(
            f"{spec.name} input {port!r} holds Absent({found.cause_class}:{found.cause}); declare absent accept on it"
        )


def classes_in(outputs: object) -> tuple[AbsentClass, ...]:
    """Return the sorted classes of the absences held in `outputs` (`absences_in`)."""
    return tuple(sorted({a.cause_class for a in absences_in(outputs)}))
