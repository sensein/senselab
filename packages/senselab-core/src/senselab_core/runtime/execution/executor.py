"""The documents of a run's jobs: plan fragments of a node's jobs, result references and fault records."""

import logging
import os
import pwd
import re
import socket
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Any, ClassVar, Literal, TypeVar

from pydantic import (
    AfterValidator,
    BeforeValidator,
    Field,
    PlainSerializer,
    SerializerFunctionWrapHandler,
    StrictBool,
    StringConstraints,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_serializer,
    model_validator,
)
from senselab_worker.faults import FaultClass, error_record, item_error_record, wire_text, without_queries

from senselab_core.kernel._base import Frozen, FrozenMapping, NonEmptyStr, thawed
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.formats import PLAN_FRAGMENT_FORMAT, RETIRED_PLAN_FRAGMENT_FORMATS, FormatTag, Formatted
from senselab_core.kernel.graph import NodePath
from senselab_core.kernel.identity import (
    ContentIdentity,
    InputIdentity,
    ModelIdentity,
    OutputIdentity,
    gather_identity,
    is_gather,
)
from senselab_core.kernel.placement import NodePlacement
from senselab_core.kernel.plan import ReuseName
from senselab_core.kernel.refused import Refused
from senselab_core.kernel.time import ClockFrame

logger = logging.getLogger("senselab")

_PATH = re.compile(r"(?:file://|(?<![\w.:/~-])(?:~|/)|(?<=:)/(?!/))[^\s'\"`,;)\]}>]*")
_OWNER = re.compile(r"owned by \S+ \(uid (\d+)\); as \S+,")
_SECRET_NAME = r"\w*(?:TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|KEY)S?"
_SECRET = re.compile(rf"\b({_SECRET_NAME}['\"]?\s*[=:]\s*)(?:'[^'\n]*'|\"[^\"\n]*\"|[^\s'\",;)\]}}]+)")
_USERINFO = re.compile(r"(?<=://)[^\s/@'\"]+@")
_HUB_TOKEN = re.compile(r"(?<![A-Za-z0-9])hf_[A-Za-z0-9]{20,}")
"""A token of the Hugging Face Hub, `hf_` and 34 letters and digits; a package such as `hf_transfer` is shorter."""
_SWITCH_CHARS = 5
"""The longest value of a switch, `false`: what a variable named for a secret holds when it holds none."""


def _without_secrets(message: str) -> str:
    """Return `message` less the secrets in it.

    They are the login and the query of a web address, a Hub token, and the value given to a variable named for a
    secret, or that such a variable has here.
    """
    shown = _USERINFO.sub("<secret>@", without_queries(message))
    shown = _HUB_TOKEN.sub("<secret>", _SECRET.sub(r"\1<secret>", shown))
    ours = {v for n, v in os.environ.items() if re.fullmatch(_SECRET_NAME, n) and len(v) > _SWITCH_CHARS}
    for value in sorted(ours, key=len, reverse=True):
        shown = shown.replace(value, "<secret>")
    return shown


def _token(name: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![\w-]){re.escape(name)}(?![\w-])")


def stored_message(message: str) -> str:
    """Return `message` for a record other users read: secrets, paths, account and host names rendered to labels.

    The log says that a text was changed and not which. An account is the running user's or the owner `owner_remedy`
    names; a host is this one's name or its first label; a path is any absolute one. A name is matched as a whole token.
    """
    kept = _OWNER.sub(r"owned by uid \1; as its owner,", _without_secrets(message))
    shown = _token(pwd.getpwuid(os.getuid()).pw_name).sub("<account>", _PATH.sub("<path>", kept))
    host = socket.gethostname()
    for name in sorted({host, host.split(".")[0]} - {""}, key=len, reverse=True):
        shown = _token(name).sub("<host>", shown)
    if shown != message:
        logger.info("a secret, path, account or host name in a fault message is a label in its record")
    return shown


Hex64 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Checksum = Annotated[str, StringConstraints(pattern=r"^[a-z]+-[0-9a-f]{64}(-absent-[0-9a-f]{64})?$")]
"""A job's checksum: pydra's digest of its identity record, `<kind>-<64 hex>`, and its absence suffix if any."""


def _frozen(v: Mapping[str, InputIdentity]) -> Mapping[str, InputIdentity]:
    return FrozenMapping(v)


JobInputs = Annotated[Mapping[str, InputIdentity], AfterValidator(_frozen), PlainSerializer(thawed)]
"""One job's input identities by port."""


class JobRef(Frozen):
    """One job of a plan: the plan hash, the node, and the node's map indices (`()` for an unmapped node)."""

    plan_hash: Hex64
    node: NodePath
    element: tuple[Annotated[int, Field(ge=0)], ...] = ()


def _fault_name(v: object) -> object:
    return v.value if isinstance(v, FaultClass) else v


FaultName = Annotated[Literal["content", "resource", "infrastructure"], BeforeValidator(_fault_name)]
"""A `FaultClass` by its value; given a `FaultClass`, its value is held."""


class Unplaced(Frozen):
    """Why one segment of a job's item was left without spans: its index, the backend, and the typed reason.

    `fault` is the class of the fault that kept the backend from placing the segment, `message` its text.
    """

    segment: Annotated[int, Field(ge=0)]
    backend: NonEmptyStr
    fault: FaultName
    message: str

    @field_validator("message")
    @classmethod
    def _render_message(cls, v: str) -> str:
        return stored_message(v)


class EncodeMode(Frozen):
    """How a video encoder produced its output: its `mode` (`remux`, `audio-only`, `encode`) and the `encoder`."""

    mode: Literal["remux", "audio-only", "encode"]
    encoder: NonEmptyStr


def _ordered(span: tuple[int, int]) -> tuple[int, int]:
    if span[1] <= span[0]:
        raise ValueError(f"a span ends after it starts, got {list(span)}")
    return span


class Validation(Frozen):
    """What a backend counted while validating an item's model reply: each count by name (dropped, repaired).

    `spans_ns` holds the `[start, end)` spans of a count, in ns from the item's start; it is serialized only when it
    holds one.
    """

    backend: NonEmptyStr
    counts: Annotated[
        Mapping[NonEmptyStr, Annotated[int, Field(ge=0)]], AfterValidator(FrozenMapping), PlainSerializer(dict)
    ]
    spans_ns: Annotated[
        Mapping[NonEmptyStr, tuple[Annotated[tuple[int, int], AfterValidator(_ordered)], ...]],
        AfterValidator(FrozenMapping),
        PlainSerializer(dict),
    ] = FrozenMapping({})

    @model_serializer(mode="wrap")
    def _omit_no_spans(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        if not data.get("spans_ns"):
            data.pop("spans_ns", None)
        return data

    def above_zero(self) -> "Validation":
        """Return its counts above zero, without their spans."""
        return Validation(backend=self.backend, counts={name: n for name, n in self.counts.items() if n})


class LanguageNote(Frozen):
    """How the language of a job's item came about when its call named none: `detected` by a model, or `assumed`.

    It is `not-stated` when the languages of the model that read the item are not known.

    `languages` holds the ISO 639 codes a model detected, more than one when its language could not be told, or the
    one that was assumed, or that of the item, `und` when nobody said. `probabilities` holds the greatest one each was
    detected at in a part of the recording; it is
    serialized only when the backend gives them. `backend` is who detected or assumed the language.
    """

    backend: NonEmptyStr
    language_from: Literal["detected", "assumed", "not-stated"]
    languages: Annotated[tuple[NonEmptyStr, ...], Field(min_length=1)]
    probabilities: tuple[Annotated[float, Field(ge=0, le=1)], ...] = ()

    @model_validator(mode="after")
    def _one_probability_each(self) -> "LanguageNote":
        if self.probabilities and len(self.probabilities) != len(self.languages):
            raise ValueError(f"{len(self.languages)} languages have {len(self.probabilities)} probabilities")
        return self

    @model_serializer(mode="wrap")
    def _omit_no_probabilities(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        if not data.get("probabilities"):
            data.pop("probabilities", None)
        return data


class Rounding(Frozen):
    """How the sound of output `port` was rounded for the store (`pcm.held`).

    `exponents` holds the exponent of each sound of the port, in order, and `moved` the most a sample of them moved.
    """

    port: NonEmptyStr
    exponents: Annotated[tuple[int, ...], Field(min_length=1)]
    moved: Annotated[float, Field(ge=0, allow_inf_nan=False)]


class CutFile(Frozen):
    """A file of the graph input `input` that ends before its header says it does: `stated` and `held` bytes."""

    input: InputIdentity
    stated: Annotated[int, Field(gt=0)]
    held: Annotated[int, Field(ge=0)]


class DecodedStream(Frozen):
    """The sound of a container that was read: stream `stream`, by `version` of `decoder`.

    `picture` is whether the container has a moving picture too; a cover is none.
    """

    stream: Annotated[int, Field(ge=0)]
    picture: bool
    decoder: NonEmptyStr
    version: NonEmptyStr


NOTE: TypeAdapter[Unplaced | EncodeMode | Validation | LanguageNote | DecodedStream] = TypeAdapter(
    Unplaced | EncodeMode | Validation | LanguageNote | DecodedStream
)
"""A note an item's result may carry: a segment left unplaced, the mode a video encoder ran in, reply counts, how the
language of an item came about, or which stream of a container was read."""

NOTED: Mapping[str, type[Frozen]] = {
    "encoding": EncodeMode,
    "validation": Validation,
    "language": LanguageNote,
    "decoded": DecodedStream,
}
"""The class of the notes a stored entry lists under each key of its `senselab` section."""


REFUSED_ITEM = "refused-item"
"""The `reason` senselab's classifier gives the pool's record of an item its backend refused."""

TIMED_OUT = "Timeout"
"""The `type` of the failure record of a job whose call passed the pool's time limit (the profile's `request_s`)."""


_ASCII_NAME = r"[A-Za-z0-9][A-Za-z0-9.-]*/[A-Za-z_][A-Za-z0-9_.]*"
CodeName = Annotated[str, StringConstraints(pattern=rf"^(own|{_ASCII_NAME})$")]
"""The class of an exception as `<distribution>/<module>.<class>`, `own` for one of no installed distribution."""
CodePlace = Annotated[str, StringConstraints(pattern=rf"^(own|{_ASCII_NAME}:[A-Za-z0-9_<>]+:[0-9]+)$")]
"""A place in code as `<distribution>/<module>:<function>:<line>`, `own` for one of no installed distribution."""
_RAISED = re.compile(r"\n\[raised (\S+) at ([^\]\n]*)\]\Z")
"""How a message that passes through the pool ends (`with_raised`)."""
POOL_KINDS = frozenset({"JobCrashedWorker", "ResourceExhausted", TIMED_OUT, "Unplaceable"})
"""The types the pool itself gives a fault."""


class Raised(Frozen):
    """The class of a fault and where it was raised, innermost first (`senselab_worker.raised`)."""

    error: CodeName
    at: tuple[CodePlace, ...] = ()

    @classmethod
    def of(cls, given: object) -> "Raised | None":
        """Return what a worker's error object gives as `raised`, None when it is not of this form."""
        try:
            return cls.model_validate(given)
        except ValidationError:
            return None


def with_raised(message: str, exc: BaseException) -> str:
    """Return `message` with the class and the place of `exc` as its last line, for a record that has only a text."""
    raised = Raised.of(error_record(exc)["raised"])
    error, at = ("-", ()) if raised is None else (raised.error, raised.at)
    return f"{message}\n[raised {error} at {', '.join(at)}]"


def without_raised(message: str) -> tuple[str, Raised | None]:
    """Return `message` less the last line `with_raised` gives it, and what that line states."""
    found = _RAISED.search(message)
    if found is None:
        return message, None
    at = tuple(found[2].split(", ")) if found[2] else ()
    return message[: found.start()], Raised.of({"error": found[1], "at": at})


class FaultRecord(Frozen):
    """A job's failure: its fault class, the exception's type and message, whether it is a gap, whether it is charged.

    Only a content fault that is not a gap is charged against the item's retry budget; a resource or infrastructure
    fault re-places the job, and a gap fault, one the fallback table classified, is never charged. `load` is true for a
    fault stated while the job's env was built, or while a worker started, loaded or reloaded its model: it is the
    environment's, not an item's.
    `refusal` is true for a content fault a backend raised about its item, or senselab before it gave the item to one;
    no failure of the pool, of a worker or of an output is one.
    `raised` is the class of the exception and the code that raised it, None where neither was stated.
    """

    fault: FaultName
    type: NonEmptyStr
    message: str
    gap: bool
    charged: bool
    load: bool = False
    refusal: bool = False
    raised: Raised | None = None

    @model_serializer(mode="wrap")
    def _omit_what_is_false(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """Serialise `load`, `refusal` and `raised` only when set, so another record reads as before the field."""
        data: dict[str, Any] = handler(self)
        return {k: v for k, v in data.items() if v or k not in ("load", "refusal", "raised")}

    @field_validator("message")
    @classmethod
    def _render_message(cls, v: str) -> str:
        return stored_message(v)

    @model_validator(mode="after")
    def _check_charged(self) -> "FaultRecord":
        if self.charged and (self.gap or self.fault != FaultClass.CONTENT.value):
            raise ValueError("only a content fault that is not a gap is charged")
        if self.refusal and (self.gap or self.fault != FaultClass.CONTENT.value):
            raise ValueError("only a content fault that is not a gap is a refusal")
        return self

    @property
    def counts_against_env(self) -> bool:
        """Whether the failure is its environment's: infrastructure, a gap that is not resource, or a load's fault."""
        return self.fault == "infrastructure" or (self.gap and self.fault != "resource") or self.load

    @property
    def fault_class(self) -> FaultClass:
        """The fault class, as a `FaultClass`."""
        return FaultClass(self.fault)

    @classmethod
    def from_exception(cls, exc: BaseException, *, item: bool = False) -> "FaultRecord":
        """Return the record of `exc` as a worker classifies it (`error_record`), its notes after its message.

        With `item`, `exc` is what a tool, or senselab in its place, raised about its item (`item_error_record`).
        """
        error = (item_error_record if item else error_record)(exc)
        notes = [str(n) for n in getattr(exc, "__notes__", ())]
        message = wire_text("\n".join([error["message"], *notes]))
        return cls.of({**error, "message": message, "load": bool(getattr(exc, "from_load", False))})

    @classmethod
    def gap_of(cls, kind: str, message: str) -> "FaultRecord":
        """Return the infrastructure gap `kind`, a name written in senselab's code, with `message`; never charged."""
        gap = {"type": kind, "message": message, "fault": FaultClass.INFRASTRUCTURE.value, "gap": True}
        return cls.of({**gap, "raised": {"error": f"senselab/{kind}"}})

    @classmethod
    def from_pool(cls, fault: Mapping[str, Any], name: str) -> "FaultRecord":
        """Return the record of a pydra pool fault (`kind`, `type`, `message`, `gap`, `phase`).

        A `policy` fault is content, or infrastructure when it is a gap. `name` is the type when the fault names none,
        a call that passed its time limit is `TIMED_OUT`, and a refusal has the reason `REFUSED_ITEM`.
        """
        gap = bool(fault.get("gap", False))
        policy = FaultClass.INFRASTRUCTURE.value if gap else FaultClass.CONTENT.value
        message, raised = str(fault.get("message", "")), None
        if "phase" in fault:  # the pool's own record, whose message `warm.classify` ends
            message, raised = without_raised(message)
        named = fault.get("type")
        if raised is None and named in POOL_KINDS:
            raised = Raised(error=f"senselab/{named}")
        kind = {"content": "content", "resource": "resource", "policy": policy}.get(str(fault.get("kind")))
        return cls.of(
            {
                "type": TIMED_OUT if fault.get("reason") == "timeout" else named or name,
                "message": wire_text(message),
                "raised": raised,
                "fault": kind or FaultClass.INFRASTRUCTURE.value,
                "gap": gap,
                "load": fault.get("phase") == "load",
                "refusal": fault.get("reason") == REFUSED_ITEM,
            }
        )

    @classmethod
    def of(cls, error: Mapping[str, Any]) -> "FaultRecord":
        """Return the record of a worker's error object (`error_record`): charged for a content fault, not a gap.

        The one place a `FaultRecord` is built from its parts; every other site calls it, `from_exception` or `gap_of`.
        """
        gap = bool(error.get("gap", True))
        fault = FaultClass(error["fault"])
        return cls(
            fault=fault.value,
            type=str(error["type"]),
            message=str(error.get("message", "")),
            gap=gap,
            charged=fault is FaultClass.CONTENT and not gap,
            load=bool(error.get("load", False)),
            refusal=bool(error.get("refusal", False)),
            raised=Raised.of(error.get("raised")),
        )


SpanNs = Annotated[int, Field(strict=True, ge=0)]
"""A recording's span in ns."""
ClipSpanNs = tuple[SpanNs, SpanNs] | tuple[SpanNs, SpanNs, Hex64]
"""A clip's span on its source's clock, its start and end in ns, and the content root of its source file.

A result of an earlier senselab may lack the last.
"""


def source_of(span: ClipSpanNs) -> str:
    """Return the content root of the source file `span` holds.

    Raises:
        ValueError: it holds none.
    """
    if len(span) != 3:  # noqa: PLR2004 - the length mypy tells the two forms by
        raise ValueError(f"the clip's span {span} was recorded without its source file")
    return span[2]


class EntryAddress(Frozen):
    """Where a result is stored: pydra's address of its entry, the job's checksum and its context's fingerprint."""

    checksum: Checksum
    fingerprint: Hex64


class ValueClocks(Frozen):
    """The clocks a stored value carries: their ids (`clocks_in`), and its identity when it is a recording or video.

    `origin` is, for a recording on a clock of its own (a clip), the input recording's identity and the offset in ns
    of its zero from that recording's: a fact of content, from which a run re-applies its absolute start. `step_ns` is
    the time between two samples of a recording sampled at one rate.
    """

    names: tuple[NonEmptyStr, ...] = ()
    recording: NonEmptyStr | None = None
    origin: tuple[NonEmptyStr, int] | None = None
    step_ns: Annotated[int, Field(ge=1)] | None = None


class Producer(Frozen):
    """The stored output a value was read from: its entry, that entry's output identity and `lineage`, port and item.

    `lineage` is the entry's lineage digest (`lineage.lineage_digest`); `item` is None for the whole port.
    """

    entry: EntryAddress
    outputs: OutputIdentity
    lineage: Hex64
    port: NonEmptyStr
    item: Annotated[int, Field(ge=0)] | None = None


@dataclass(frozen=True)
class Stored:
    """An entry as a reader names it: its address, and the output identity and lineage digest it must record."""

    entry: EntryAddress
    outputs: str
    lineage: str

    @classmethod
    def of(cls, producer: Producer) -> "Stored":
        """Return the entry `producer` is an output of."""
        return cls(producer.entry, producer.outputs, producer.lineage)


class UpstreamRef(Frozen):
    """Where an upstream input is stored: the upstream result's entry, its output identity and lineage, and the port.

    `item` is the index of the element read from a list port, None for the whole port. `port_identity` is the content
    identity of what is read and `port_hasher` the digest of the hashers it was taken under (`ResultRef.port_identities`
    and `port_hashers`, or `element_identities` and `element_hashers` for an item); `length_ns` is the span of the
    port's value when it is a recording (`ResultRef.lengths_ns`), else None. `clocks` are the clocks the stored value
    carries and `frame` the producing job's live anchor of each of them in this run, unkeyed; `unbound` the clocks
    the jobs that gave the value bind differently, served canonical. For a list read whole, `item_clocks` and
    `item_frames` are those of each of its members, which has a start of its own in the run.
    """

    entry: EntryAddress
    outputs: OutputIdentity
    lineage: Hex64
    port: NonEmptyStr
    item: Annotated[int, Field(ge=0)] | None = None
    port_identity: ContentIdentity
    port_hasher: Hex64
    length_ns: SpanNs | None = None
    clocks: ValueClocks = ValueClocks()
    frame: ClockFrame = ClockFrame()
    unbound: tuple[NonEmptyStr, ...] = ()
    item_clocks: tuple[ValueClocks, ...] = ()
    item_frames: tuple[ClockFrame, ...] = ()

    @property
    def producer(self) -> Producer:
        """The stored output it reads."""
        return Producer(entry=self.entry, outputs=self.outputs, lineage=self.lineage, port=self.port, item=self.item)


class AbsentRead(Frozen):
    """An accepted `Absent` read as its value, from no entry: its content identity and the hasher digest it is under.

    `producer` is the output port that stored it, None when no job did; `unnamed` is true when pydra named no source of
    it, so whether a job stored it is unknown.
    """

    absent: Absent
    port_identity: ContentIdentity
    port_hasher: Hex64
    producer: Producer | None = None
    unnamed: bool = False

    @model_validator(mode="after")
    def _check_unnamed(self) -> "AbsentRead":
        if self.unnamed and self.producer is not None:
            raise ValueError("a read of an unnamed producer names none")
        return self


class GivenRead(Frozen):
    """A graph input read as one member of a list: the identity the plan's manifest gives it."""

    port_identity: InputIdentity


Read = UpstreamRef | AbsentRead | GivenRead
"""What a job reads for one value: a stored port or item, an accepted `Absent` itself, or a graph input in a list."""


class ElementRef(Frozen):
    """One element of a list output port: the result's entry, the port, the item index, its identity and hasher.

    `element_identity` and `element_hasher` are the item's `ResultRef.element_identities` and `element_hashers`;
    `element_span_ns` is a clip's span on its source's clock (`ResultRef.element_spans_ns`), None for any other item,
    and `span_recorded` whether the result recorded it. `span_keyed` is set where a port keys the span
    (`TaskSpec.span_keyed`), and `source_keyed` where one keys the source file too (`TaskSpec.source_keyed`): its digest
    then names them as well. `clocks` is the item's frame in the run
    (`ResultRef.element_frames`), unkeyed.
    """

    entry: EntryAddress
    port: NonEmptyStr
    index: Annotated[int, Field(ge=0)]
    element_identity: ContentIdentity
    element_hasher: Hex64
    element_span_ns: ClipSpanNs | None = None
    span_recorded: bool = False
    span_keyed: bool = False
    source_keyed: bool = False
    clocks: ClockFrame = ClockFrame()


class PortRef(Frozen):
    """One output port of a result as a compiled node's output: the result's entry, the port, its identity, hasher.

    `port_identity` and `port_hasher` are the port's `ResultRef.port_identities` and `port_hashers`; `port_span_ns`,
    `span_recorded`, `span_keyed` and `source_keyed` as `ElementRef`'s, from `ResultRef.port_spans_ns`; `clocks` is the
    port's frame in the run (`ResultRef.port_frames`), unkeyed.
    """

    entry: EntryAddress
    port: NonEmptyStr
    port_identity: ContentIdentity
    port_hasher: Hex64
    port_span_ns: ClipSpanNs | None = None
    span_recorded: bool = False
    span_keyed: bool = False
    source_keyed: bool = False
    clocks: ClockFrame = ClockFrame()


class WorkerSpec(Frozen):
    """The worker a node's job needs: the backend, its model, and the env and device it is loaded in.

    Its registered digest is its key projection (`key_projection`): the env and the device are never keyed.
    """

    backend: NonEmptyStr
    backend_version: NonEmptyStr
    model: ModelIdentity | None
    env: NonEmptyStr
    device: NonEmptyStr

    def key_projection(self) -> dict[str, object]:
        """Return the fields its digest takes: the backend, its version and the model."""
        return self.model_dump(mode="json", include={"backend", "backend_version", "model"})


class Carried(Frozen):
    """The placement fields a job carries unkeyed (ADR-002): device, env, reason, class, batch, partition."""

    device: NonEmptyStr
    env: NonEmptyStr
    why: str
    resource_class: NonEmptyStr
    batch_size: int
    partition: NonEmptyStr | None

    @classmethod
    def of(cls, placement: NodePlacement) -> "Carried":
        """Return the fields of `placement` that are never keyed."""
        return cls.model_validate(placement.model_dump(include=set(cls.model_fields)))


class GraphScope(Frozen):
    """The workflow a records node or plan workflow belongs to: the plan's hash and the branch path within it."""

    plan_hash: Hex64
    path: str = ""


class InputRef(Frozen):
    """A graph input as a compiled node's input: its content identity and the hasher digest it was taken under.

    `input_span_ns` is a clip's span on its source's clock, None for any other value; `span_recorded`, `span_keyed` and
    `source_keyed` as `ElementRef`'s.
    """

    input_identity: ContentIdentity
    input_hasher: Hex64
    input_span_ns: ClipSpanNs | None = None
    span_recorded: bool = False
    span_keyed: bool = False
    source_keyed: bool = False


def _reads(v: Mapping[str, tuple[Read, ...]]) -> Mapping[str, tuple[Read, ...]]:
    return FrozenMapping(v)


def _reads_form(v: Mapping[str, tuple[Read, ...]]) -> dict[str, object]:
    return {port: [ref.model_dump(mode="json") for ref in refs] for port, refs in v.items()}


JobReads = Annotated[Mapping[str, tuple[Read, ...]], AfterValidator(_reads), PlainSerializer(_reads_form)]
"""One job's upstream inputs by port: where each value it reads is stored, or the accepted `Absent` it is, in position
order for a gather."""


class PlanFragment(Formatted):
    """A `plan-fragment@12.2` document: jobs of one node of one plan, their input identities, the placement.

    `inputs` holds one mapping per job, in the order of `jobs`; every job names `plan_hash` and `node`. `reads` holds,
    per job in the same order, where each upstream input's value is stored, by its producer's entry, or the accepted
    `Absent` it is (`AbsentRead`), or the graph input it is in a list (`GivenRead`): one read for a plain edge or for
    an element of a list port (with its `item`), whose
    `port_identity` is the input's identity, and the gathered reads in position order for a `gather:` input, whose
    identity is `gather_identity` over theirs; `reads` is empty when no job reads an upstream node
    or has graph inputs in a list. A `gather:` input
    with no reads is a graph input given as a list.
    """

    format: FormatTag = PLAN_FRAGMENT_FORMAT
    port_value: ClassVar[bool] = False
    retired: ClassVar[frozenset[str]] = RETIRED_PLAN_FRAGMENT_FORMATS
    plan_hash: Hex64
    node: NodePath
    jobs: Annotated[tuple[JobRef, ...], Field(min_length=1)]
    inputs: tuple[JobInputs, ...]
    reads: tuple[JobReads, ...] = ()
    placement: NodePlacement

    @model_validator(mode="after")
    def _check_jobs(self) -> "PlanFragment":
        if len(self.inputs) != len(self.jobs):
            raise ValueError(f"a fragment of {len(self.jobs)} jobs holds {len(self.inputs)} input mappings")
        if len(set(self.jobs)) != len(self.jobs):
            raise ValueError("a fragment names each job once")
        if any((j.plan_hash, j.node) != (self.plan_hash, self.node) for j in self.jobs):
            raise ValueError(f"every job of the fragment is of plan {self.plan_hash} node {self.node!r}")
        if self.reads and len(self.reads) != len(self.jobs):
            raise ValueError(f"a fragment of {len(self.jobs)} jobs holds {len(self.reads)} read mappings")
        for index, (job, inputs) in enumerate(zip(self.jobs, self.inputs, strict=True)):
            read = self.job_reads(index)
            if not set(read) <= set(inputs):
                raise ValueError(f"{job} reads ports {sorted(read)}; its inputs are {sorted(inputs)}")
            for port, refs in read.items():
                held = [r.port_identity for r in refs]
                if inputs[port] != (
                    gather_identity(held) if is_gather(inputs[port]) else (held[0] if len(held) == 1 else None)
                ):
                    raise ValueError(f"{job} input {port!r} is not the identity of the values it reads")
        return self

    def job_reads(self, index: int) -> Mapping[str, tuple[Read, ...]]:
        """Return where the job at `index` reads each upstream input; none for a fragment fed by graph inputs."""
        return self.reads[index] if self.reads else FrozenMapping({})


def _elements_form(v: Mapping[str, tuple[object, ...]]) -> dict[str, list[object]]:
    return {port: list(items) for port, items in v.items()}


def scalars_form(v: Mapping[str, "bool | Absent"]) -> dict[str, object]:
    """Return port values as a record holds them: each a bool, or an absence's form."""
    return {port: s if isinstance(s, bool) else s.model_dump(mode="json") for port, s in v.items()}


PerElement = Annotated[Mapping[str, tuple[str, ...]], AfterValidator(FrozenMapping), PlainSerializer(_elements_form)]
"""A value of each element of each list port, in item order."""


class ResultRef(Frozen):
    """What one job gave: its checksum (`key_digest`) and either its output identity and entry, or its failure.

    `entry` is where its outputs are stored: the entry its job committed or was served; `lineage` is the lineage digest
    that entry records, unkeyed. `served` is the reuse policy under which a stored result gave it, None when the job
    executed. `port_identities` holds the content identity of each output port under the run's identity policy and
    `port_hashers` the digest of the hashers each was taken under (`content_identity`); `element_identities` and
    `element_hashers` hold the same of each element of each `list[T]` port, in item order, and `element_lengths_ns` the
    span of each item of a port of recordings, `element_spans_ns` the span on its source's clock of each item of a list
    port (None for an item that is not a clip), and `port_spans_ns` that of each other port's value; `scalars` holds the
    value of each `bool` port; `lengths_ns` holds the span of each recording output, by port; `absent` holds the
    `Absent` of each port whose whole value is one, `notes` each segment its item left unplaced, and `language` how the
    language of its item came about, None when the call named it or none matters; `cut` holds each cut file it read;
    `validation` the counts above zero its backend noted, without their spans.
    `port_clocks` and `element_clocks` hold the clocks each stored port and item carries. All are taken when the result
    was given.
    `port_frames` and `element_frames` are the live anchors each port and each item is served on in this run, and
    `unbound_clocks` the clocks the job's inputs bound to two anchors, served canonical: unkeyed, never stored, and a
    twin's own. `other_rules` is whether the identity rules alone kept a stored result from the job, which ran.
    """

    job: JobRef
    key_digest: Checksum
    entry: EntryAddress | None = None
    output_identity: OutputIdentity | None = None
    lineage: Hex64 | None = None
    failure: FaultRecord | None = None
    served: ReuseName | None = None
    other_rules: bool = False
    port_identities: Annotated[Mapping[str, ContentIdentity], AfterValidator(FrozenMapping), PlainSerializer(dict)] = (
        FrozenMapping({})
    )
    port_hashers: Annotated[Mapping[str, Hex64], AfterValidator(FrozenMapping), PlainSerializer(dict)] = FrozenMapping(
        {}
    )
    lengths_ns: Annotated[Mapping[str, SpanNs], AfterValidator(FrozenMapping), PlainSerializer(dict)] = FrozenMapping(
        {}
    )
    element_identities: PerElement = FrozenMapping({})
    element_hashers: PerElement = FrozenMapping({})
    element_lengths_ns: Annotated[
        Mapping[str, tuple[SpanNs, ...]], AfterValidator(FrozenMapping), PlainSerializer(_elements_form)
    ] = FrozenMapping({})
    element_spans_ns: Annotated[
        Mapping[str, tuple[ClipSpanNs | None, ...]], AfterValidator(FrozenMapping), PlainSerializer(_elements_form)
    ] = FrozenMapping({})
    port_spans_ns: Annotated[Mapping[str, ClipSpanNs | None], AfterValidator(FrozenMapping), PlainSerializer(dict)] = (
        FrozenMapping({})
    )
    scalars: Annotated[
        Mapping[str, StrictBool | Absent], AfterValidator(FrozenMapping), PlainSerializer(scalars_form)
    ] = FrozenMapping({})
    absent: Annotated[Mapping[str, Absent], AfterValidator(FrozenMapping), PlainSerializer(scalars_form)] = (
        FrozenMapping({})
    )
    notes: tuple[Unplaced, ...] = ()
    language: tuple[LanguageNote, ...] = ()
    cut: tuple[CutFile, ...] = ()
    validation: tuple[Validation, ...] = ()
    port_clocks: Annotated[Mapping[str, ValueClocks], AfterValidator(FrozenMapping), PlainSerializer(dict)] = (
        FrozenMapping({})
    )
    element_clocks: Annotated[
        Mapping[str, tuple[ValueClocks, ...]], AfterValidator(FrozenMapping), PlainSerializer(_elements_form)
    ] = FrozenMapping({})
    port_frames: Annotated[Mapping[str, ClockFrame], AfterValidator(FrozenMapping), PlainSerializer(dict)] = (
        FrozenMapping({})
    )
    element_frames: Annotated[
        Mapping[str, tuple[ClockFrame, ...]], AfterValidator(FrozenMapping), PlainSerializer(_elements_form)
    ] = FrozenMapping({})
    unbound_clocks: tuple[NonEmptyStr, ...] = ()

    @model_validator(mode="after")
    def _check_one(self) -> "ResultRef":
        if self.served is not None and self.output_identity is None:
            raise ValueError("only a result that was given can have been served from the store")
        if (self.output_identity is None) == (self.failure is None):
            raise ValueError("a result names exactly one of an output identity and a failure")
        if len({v is None for v in (self.entry, self.output_identity, self.lineage)}) != 1:
            raise ValueError("a result names its entry, output identity and lineage together or not at all")
        if self.entry is not None and self.entry.checksum != self.key_digest:
            raise ValueError(f"result {self.key_digest} names the entry of {self.entry.checksum}")
        if set(self.port_hashers) != set(self.port_identities):
            raise ValueError("a result names a hasher digest for each port identity, and no other")
        if {p: len(i) for p, i in self.element_identities.items()} != {
            p: len(h) for p, h in self.element_hashers.items()
        }:
            raise ValueError("a result names a hasher digest for each element identity, and no other")
        if not set(self.absent) <= set(self.port_identities):
            raise ValueError("a result names an absent port only among the ports it names an identity of")
        if any(len(n) != len(self.element_identities.get(p, ())) for p, n in self.element_lengths_ns.items()):
            raise ValueError("a result names a length for each element of a port it records lengths of")
        if any(len(n) != len(self.element_identities.get(p, ())) for p, n in self.element_spans_ns.items()):
            raise ValueError("a result names a span for each element of a port it records spans of")
        return self

    def port(self, port: str) -> PortRef:
        """Return output port `port`.

        Raises:
            ValueError: the result records no identity of that port.
        """
        if port not in self.port_identities or self.entry is None:
            raise ValueError(f"result {self.key_digest} records no identity of port {port!r}")
        return PortRef(
            entry=self.entry,
            port=port,
            port_identity=self.port_identities[port],
            port_hasher=self.port_hashers[port],
            port_span_ns=self.port_spans_ns.get(port),
            span_recorded=port in self.port_spans_ns,
            clocks=self.port_frames.get(port, ClockFrame()),
        )

    def element(self, port: str, index: int) -> ElementRef:
        """Return element `index` of list port `port`.

        Raises:
            ValueError: the result records no such element.
        """
        items = self.element_identities.get(port, ())
        if not 0 <= index < len(items) or self.entry is None:
            raise ValueError(f"result {self.key_digest} records {len(items)} elements of port {port!r}, not {index}")
        return ElementRef(
            entry=self.entry,
            port=port,
            index=index,
            element_identity=items[index],
            element_hasher=self.element_hashers[port][index],
            element_span_ns=spans[index] if (spans := self.element_spans_ns.get(port)) is not None else None,
            span_recorded=spans is not None,
            clocks=_item(self.element_frames.get(port, ()), index, ClockFrame()),
        )

    def clocks_of(self, port: str, item: int | None) -> ValueClocks:
        """Return the clocks the stored port `port`, or its element `item`, carries; none when not recorded."""
        if item is None:
            return self.port_clocks.get(port, ValueClocks())
        return _item(self.element_clocks.get(port, ()), item, ValueClocks())


V = TypeVar("V")


def _item(items: tuple[V, ...], index: int, default: V) -> V:
    return items[index] if index < len(items) else default


_LATEST = re.compile(r"; the latest, at (\w+): ([^:]+): (.*)", re.DOTALL)
"""Where the pool's reason for holding a residency names the phase, type and message of the latest error."""
_BROKEN = re.compile(r"worker class '[^']*' is broken: ")
"""How the pool's reason begins when no worker of a class started."""


class QueueHeld(RuntimeError, Refused):
    """The pool held `jobs` of a run's jobs placed on `resource_class`; they have no terminal event.

    The pool holds a job when its residency failed past the infrastructure budget, or when its worker class broke
    because no worker of it became ready; `reason` is the pool's, naming the latest load or start error. The jobs
    are not failed: a later run, or a retry once the cause is fixed, runs them.

    `of_call` is whether the latest error was of a call, whose jobs may be the cause, and not of a load or a start.
    `own` is false for a call, or for a reason that cannot be read, not known to be of this run alone: `reason` then has
    at most the type of its error and not its message.
    """

    def __init__(self, resource_class: str, jobs: int, reason: str, *, own: bool = True) -> None:
        """Name the class, how many jobs were held, the pool's reason and whether its latest error was the run's own."""
        reason = stored_message(reason)
        latest = _LATEST.search(reason)
        self.of_call = latest is not None and latest[1] == "call"
        self.own = own or (latest[1] != "call" if latest else _BROKEN.match(reason) is not None)
        kind, message = latest.groups()[1:] if latest else (type(self).__name__, reason)
        message, raised = without_raised(message) if latest else (message, None)
        if not self.own:
            said = f"{reason[: latest.start()]}; the latest error, {kind}," if latest else "the latest error"
            reason = message = f"{said} may come from another run of the same model; run it by itself to see the error"
        gap = FaultClass.INFRASTRUCTURE.value
        self.cause = FaultRecord.of({"type": kind, "message": message, "fault": gap, "gap": True, "raised": raised})
        """The latest error that made the pool hold the jobs, as its reason names it, else the reason."""
        super().__init__(f"the pool held {jobs} job(s) on resource class {resource_class!r}: {reason}")
        self.resource_class, self.jobs, self.reason = resource_class, jobs, reason


class NoProgress(RuntimeError):
    """A run's pool jobs made no progress for `bound_s` (`pool.no_progress_s`).

    No outcome came back, no job was sent, no worker of their classes was listed by the substrate and no claim lease
    on their queues beat. `classes` are the resource classes of the jobs still waiting. A class whose workers fail
    to start is held by the pool with the start error (`QueueHeld`) before this bound.
    """

    def __init__(self, bound_s: float, classes: tuple[str, ...]) -> None:
        """Name the bound and the waiting classes."""
        super().__init__(
            f"no outcome and no ready, starting or beating worker for {bound_s:g} s (pool.no_progress_s) while jobs"
            f" wait on resource classes {', '.join(classes)}"
        )
        self.bound_s, self.classes = bound_s, classes


class AllocationTooShort(RuntimeError, Refused):
    """The Slurm job this process runs in has less time left than a worker needs to take work, so none is started.

    What the run finished is kept. `why` is the reason without what to do about it, which depends on the caller.
    """

    def __init__(self, left_s: float, need_s: float, setting: str, died: Sequence[str] = (), unread: int = 0) -> None:
        """Name the time left, the time needed, the setting that asks for it and the way on.

        `died` says how each of the run's workers that ended in the middle of a call did,
        `unread` how many outcomes that a worker left did not reach the run.
        """
        self.left_s, self.need_s, self.setting, self.died = left_s, need_s, setting, tuple(died)
        self.why = (
            f"this Slurm job has {max(left_s, 0):.0f} s left and a worker takes work only with {need_s:.0f} s left"
            f" ({setting}), so no worker is started"
        )
        if died:
            workers = "1 worker" if len(died) == 1 else f"{len(died)} workers"
            self.why += f"; {workers} died in the middle of a call before that ({'; '.join(sorted(set(died)))})"
        if unread:
            self.why += f"; {unread} outcome(s) that a worker left did not reach this run"
        super().__init__(
            f"{self.why}; what is finished is kept: resume the run in a job with more time, or lower {setting}"
        )


class RunCancelled(RuntimeError):
    """The run was cancelled: a job not yet sent to the executor was not sent."""
