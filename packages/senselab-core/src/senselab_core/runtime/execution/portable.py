"""senselab's results on a pydra `PortableStore`: the job a store entry is of, its identity, reuse rule and records.

`open_store` opens a fresh store at a root every node sees: entries keyed by the checksum pydra gives the job's
compiled node (`record_checksum` of its record), slotted by the execution context's fingerprint (`context@5`), the
`pool` and `senselab` sections of a context recorded and never fingerprinted. `SenselabReuse` admits stored entries
by the run's reuse policy and measured equivalence classes, refuses a result whose env license the run's policy
refuses, and samples cross-context hits for verification. Each executed entry's activity is written to its run's
provenance before the entry is renamed into place (`record_execution`, the store's `on_commit`), and each reuse when
it is served.
"""

import functools
import json
import logging
import threading
import typing
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar

import attrs
from senselab_worker.canonical import jcs_dumps

from senselab_core.kernel import prov as kprov
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.identity import (
    NO_EQUIVALENCE,
    Attestation,
    CallIdentity,
    EnvLock,
    Equivalence,
    ExecutionContext,
    IdentityPolicy,
    InputIdentity,
    ModelIdentity,
    ReusePolicy,
    acceptable,
)
from senselab_core.kernel.license import License
from senselab_core.kernel.wire import RETIRED_WIRE_FORMATS
from senselab_core.runtime import blobs, flac_entries
from senselab_core.runtime.call import RunConfig
from senselab_core.runtime.compare import compare
from senselab_core.runtime.envs import EnvHandle
from senselab_core.runtime.equivalence import (
    EquivalenceEvidence,
    EvidenceSide,
    equivalence_digest,
    read_evidence,
)
from senselab_core.runtime.equivalence import split as split_class
from senselab_core.runtime.execution.absence import ENVIRONMENT, Absences
from senselab_core.runtime.execution.events import run_dir_of
from senselab_core.runtime.execution.executor import NOTED, EntryAddress, JobRef, Stored, UpstreamRef
from senselab_core.runtime.execution.job import Job, job_context
from senselab_core.runtime.execution.lineage import (
    NOT_GIVEN,
    NOT_GIVEN_ATTRIBUTE,
    READS_ATTRIBUTE,
    READS_FORM,
    ReadRecord,
    lineage_digest,
    used,
)
from senselab_core.runtime.execution.nodes import ENVIRONMENT as KEYED_ENV
from senselab_core.runtime.execution.nodes import PORT, port_references
from senselab_core.runtime.execution.outputs import PORTS
from senselab_core.runtime.execution.port_tags import port_tags
from senselab_core.runtime.execution.records import (
    CALL_ATTRIBUTE,
    CHECKSUM_ATTRIBUTE,
    ELEMENT_ATTRIBUTE,
    INPUTS_ATTRIBUTE,
    POLICY_ATTRIBUTE,
    execution_records,
    plan_link,
    policy_record,
    slice_of,
    verify_attributes,
)
from senselab_core.runtime.keys import Placement
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.runtime.provenance import ProvStore
from senselab_core.runtime.servable import Servable, StoredContext, servable
from senselab_core.runtime.store import agent_record, context_record
from senselab_core.runtime.vocabulary import core_vocabulary
from senselab_core.vendor.pydra.engine.job import Job as PydraJob
from senselab_core.vendor.pydra.engine.lease import LeaseSettings
from senselab_core.vendor.pydra.engine.portable.entry import EntryRef
from senselab_core.vendor.pydra.engine.portable.errors import CorruptEntry
from senselab_core.vendor.pydra.engine.portable.identity import PydraIdentityV2
from senselab_core.vendor.pydra.engine.portable.layout import (
    HEADER_NAME,
    LayoutHeader,
    StoreLayoutMismatch,
    StoreLayoutUnknown,
    cdir_for,
)
from senselab_core.vendor.pydra.engine.portable.reuse import Candidate, Verdict
from senselab_core.vendor.pydra.engine.portable.store import PortableStore

if TYPE_CHECKING:
    from senselab_core.vendor.pydra.engine.portable.entry import StoredEntry
    from senselab_core.vendor.pydra.engine.result import Result
    from senselab_core.vendor.pydra.utils.storagedir import StorageDir

logger = logging.getLogger("senselab")

JOB = "senselab"
"""The recorded-only context section naming the run job a context is of: plan, node, element, attempt, what it read."""
ABSENT_SECTION = "absent"
"""The key of `JOB`'s section listing the absence classes a job's outputs hold (`absence.classes_in`)."""
ABSENT_PORTS = "absent_ports"
"""The key of `JOB`'s section holding the `Absent` form of each output port whose whole value is one."""
NOTES = "notes"
"""The key of `JOB`'s section listing the segments the job's item left unplaced, as `Unplaced` records."""
VALIDATION = "validation"
"""The key of `JOB`'s section listing what the job's backend counted validating a model reply, as `Validation`."""
LANGUAGE = "language"
"""The key of `JOB`'s section listing how the language of the job's item came about, as `LanguageNote` records."""
DECODED = "decoded"
"""The key of `JOB`'s section naming the stream of its container the job's sound was, as `DecodedStream` records."""
ROUNDING = "rounding"
"""The key of `JOB`'s section listing how the sound of each output was rounded, as `Rounding` records."""
CUT = "cut"
"""The key of `JOB`'s section listing the files the job read that end too early, as `CutFile` records."""
FORMATS = "formats"
"""The key of `JOB`'s section listing the wire format tags the job's outputs hold (`outputs.wire_formats_in`)."""
BLOBS = "blobs"
"""The key of `JOB`'s section listing the blobs the job's entry names, each `{blob, size}` (`blobs.listed`)."""
_REPORTED = (*NOTED, ROUNDING)
"""The keys whose records are an attribute of the execution too, `senselab:<key>`."""
LENGTHS = "lengths_ns"
"""The key of `JOB`'s section holding the span of each recording output, by port (`ResultRef.lengths_ns`)."""
ELEMENT_LENGTHS = "element_lengths_ns"
"""The key of `JOB`'s section holding the span of each item of each list port of recordings (`ResultRef`)."""
ELEMENT_SPANS = "element_spans_ns"
"""The key of `JOB`'s section holding the span on its source's clock of each item of each list port, None for one
that is not a clip (`ResultRef.element_spans_ns`)."""
PORT_SPANS = "port_spans_ns"
"""The key of `JOB`'s section holding the span on its source's clock of each other port's value, None for one that is
not a clip (`ResultRef.port_spans_ns`)."""
PORT_CLOCKS = "port_clocks"
"""The key of `JOB`'s section holding the clocks each stored output port carries (`ResultRef.port_clocks`)."""
ELEMENT_CLOCKS = "element_clocks"
"""The key of `JOB`'s section holding the clocks each item of each list port carries (`ResultRef.element_clocks`)."""
READS = "reads"
"""The key of `JOB`'s section listing what the job read (`lineage.READS_FORM`)."""
LINEAGE = "lineage"
"""The key of `JOB`'s section holding the entry's lineage digest (`lineage.lineage_digest`)."""
LINEAGE_ATTRIBUTE = "senselab:lineage"
"""The attribute of every execution and reuse holding the lineage digest of the entry it made or served."""
EXTERNAL_ATTRIBUTE = "senselab:externalReads"
"""The attribute of an activity listing the entries its job read that an earlier run stored."""
STORED_RUN_ATTRIBUTE = "senselab:storedRun"
"""The attribute of a reuse naming the run whose execution made the entry served, as `plan:<hash>`."""
UNPLACED_ATTRIBUTE = "senselab:unplaced"
"""The attribute of an execution whose item left segments unplaced, listing each with the reason."""
OTHER_RULES = "other_rules"
"""The key of `JOB`'s section, true when the identity rules alone kept a stored result from the job (`ruled_out`)."""
IDENTITY_POLICY = "identity_policy"
"""The key of `JOB`'s section naming the run's identity policy (`policy_record`)."""
MODEL = "model"
"""The key of `JOB`'s section naming the job's model identity, null for a call without one."""
CALL = "call"
"""The key of `JOB`'s section holding the job's call identity, its fields as the record's `call` digests them."""
INPUTS = "inputs"
"""The key of `JOB`'s section holding each port's reference, `{identity, hasher}` or a list of them for a gather."""
RECORDED_ONLY = frozenset({"pool", JOB})
"""The context sections an entry records and its slot never splits on."""
EVIDENCE = "equivalence-evidence"
"""The store sidecar holding one verify-sampling comparison per file, named by its digest."""


class KeyedLockMismatch(RuntimeError):
    """A job keyed by one env lock is run in an env of another lock."""


def keyed_mismatch(job: JobRef, keyed: str, opened: str) -> str:
    """Return the message of `KeyedLockMismatch` for `job`, keyed by lock `keyed` and opened at lock `opened`."""
    return (
        f"job {job} is keyed by env lock {keyed} and its env is at lock {opened}: rebuild the env from the lock the "
        f"plan was compiled with, or plan the run again"
    )


@dataclass(frozen=True)
class JobCarry:
    """What a pool job carries beside its node's inputs, unkeyed (`Carried.job`): no value of any input.

    `job` is the senselab job, its upstream inputs as refs and no graph-input value; `inputs` locates each graph input
    by port (a file `held_form` wrote), and `members` each one in a list by its identity (`Job.members`).
    `placement` holds the batch formation the job is keyed by; `context` is the
    lookup context, built where the job is submitted, and `lookup` whether entries are ranked in it rather than in the
    execute context (`lookup_context`). `decoder` reads the job's file-backed inputs. `reads` is what the job reads
    (`read_records`); `attempt` is the run attempt that submitted the job; `store` and `work` open the store its worker
    reads upstream entries from (`open_store`). `units` is the job's size (`fragments.job_units`): recording seconds,
    else held characters; None when unknown.
    """

    job: Job
    key_digest: str
    placement: Placement
    env: EnvHandle
    expected: Attestation | None
    profile: ExecutionProfile
    code_license: License | None
    context: ExecutionContext
    run: RunConfig
    attempt: str
    decoder: str | None
    store: Path
    work: Path
    inputs: Mapping[str, Path] = field(default_factory=dict)
    members: Mapping[InputIdentity, Path] = field(default_factory=dict)
    equivalence: Equivalence = field(default_factory=lambda: NO_EQUIVALENCE)
    lookup: bool = False
    units: float | None = None
    reads: tuple[ReadRecord, ...] = ()


@dataclass(frozen=True)
class CarriedJob:
    """A pool job's task read with what it carries (`doc_of`): its node's call, port references and env lock."""

    task: Any
    carry: JobCarry

    @property
    def ref(self) -> JobRef:
        """The job's reference in its plan."""
        return self.carry.job.ref

    @property
    def job(self) -> Job:
        """The senselab job."""
        return self.carry.job

    @property
    def run(self) -> RunConfig:
        """The run's config."""
        return self.carry.run

    @property
    def checksum(self) -> str:
        """The checksum of the job's compiled node: its entry's key."""
        return self.carry.key_digest

    @property
    def backend(self) -> str:
        """The name of the backend the job runs on."""
        return self.carry.placement.backend.name

    @property
    def model(self) -> ModelIdentity | None:
        """The identity of the job's model, None for a call without one."""
        model = self.job.call.model
        return None if model is None else model.key_identity()

    @property
    def call(self) -> CallIdentity:
        """The node's call identity."""
        return typing.cast(CallIdentity, self.task.call)

    @property
    def inputs(self) -> dict[str, object]:
        """Each port's reference as the record reads it (`nodes.port_references`)."""
        return port_references(self.task)

    @property
    def not_given(self) -> list[str]:
        """The optional input ports of its task the job was not given."""
        return [p for p in self.job.call.task.optional if p not in self.inputs]

    @property
    def outside(self) -> list[dict[str, object]]:
        """The address of each entry the job reads that an earlier run stored, as `senselab:externalReads` lists it."""
        reads = [r for up in self.job.upstream.values() for r in up.outside if isinstance(r, UpstreamRef)]
        return [r.entry.model_dump(mode="json") for r in (*reads, *self.job.origins.values())]

    @property
    def environment(self) -> str | None:
        """The digest of the keyed env lock, None under `context`."""
        keyed = getattr(self.task, KEYED_ENV, None)
        return keyed.digest if isinstance(keyed, EnvLock) else None

    @property
    def equivalence(self) -> Equivalence:
        """The measured equivalence classes the job is looked up under."""
        return self.carry.equivalence

    @property
    def reads(self) -> tuple[ReadRecord, ...]:
        """What the job reads (`read_records`)."""
        return self.carry.reads

    def execute_context(self) -> ExecutionContext:
        """Return the context of running the job in this process: its env, host, numerics and decoder.

        Raises:
            KeyedLockMismatch: the job is keyed by an env lock, and the env here has another.
        """
        c = self.carry
        here = job_context(
            c.placement,
            c.env,
            c.expected,
            c.profile,
            self.job.call,
            c.decoder,
            c.code_license,
            accepted=c.context.accepted_licenses,
        )
        keyed = self.environment
        if keyed is not None and here.env_lock != keyed:
            raise KeyedLockMismatch(keyed_mismatch(self.ref, keyed, here.env_lock))
        return here

    def lookup_context(self) -> ExecutionContext:
        """Return the context the job's entries are ranked in: `context` when `lookup`, else `execute_context`."""
        return self.carry.context if self.carry.lookup else self.execute_context()

    def section(self) -> dict[str, Any]:
        """Return the recorded-only `senselab` section: plan, node, element, attempt, what it read, policy, model.

        It also holds `call`, the call identity, `inputs`, each port's reference, and `not_given`, those without one.
        """
        ref = self.ref
        return {
            "plan": ref.plan_hash,
            "node": ref.node,
            "element": list(ref.element),
            "attempt": self.carry.attempt,
            READS: READS_FORM.dump_python(self.reads, mode="json"),
            IDENTITY_POLICY: policy_record(self.run.identity_policy, self.backend, port_tags(self.job.call.task)),
            MODEL: None if self.model is None else self.model.model_dump(mode="json"),
            CALL: self.call.model_dump(mode="json"),
            INPUTS: self.inputs,
            NOT_GIVEN: self.not_given,
        }


def doc_of(task: object) -> CarriedJob:
    """Return a pool task read with the `JobCarry` its `carried` input holds.

    Raises:
        TypeError: the task is no senselab pool job.
    """
    carry = getattr(task, "carried", None)
    if not isinstance(carry, JobCarry):
        raise TypeError(f"a senselab store holds senselab pool jobs only, got {type(task).__name__}")
    return CarriedJob(task, carry)


def stored_context(context: Mapping[str, Any]) -> ExecutionContext:
    """Return a stored or carried context as an `ExecutionContext`, its recorded-only sections left out."""
    return ExecutionContext.model_validate({k: v for k, v in context.items() if k not in RECORDED_ONLY})


_RAN: dict[str, dict[str, Any]] = {}
_VERIFIED: dict[str, str] = {}
_OUTSIDE: dict[str, list[dict[str, object]]] = {}
_RULED_OUT: set[tuple[str, str]] = set()
_RAN_LOCK = threading.Lock()


def ran(  # noqa: PLR0913 - the job and what its call gave
    checksum: str,
    started: datetime,
    output: str,
    ports: Mapping[str, object],
    lengths: Mapping[str, Mapping[str, object]],
    absent: Sequence[str] = (),
    absent_ports: Mapping[str, object] | None = None,
    notes: Sequence[Mapping[str, object]] = (),
    *,
    reported: Mapping[str, Sequence[Mapping[str, object]]] = MappingProxyType({}),
    cut: Sequence[Mapping[str, object]] = (),
    blobs: Sequence[Mapping[str, object]] = (),
    formats: Sequence[str] = (),
    outside: Sequence[dict[str, object]] = (),
) -> None:
    """Note, where job `checksum` ran, its call's start and end, output identity, port identities, lengths, absences.

    `ports` is each port's `{identity, hasher}`; `lengths` holds `LENGTHS`, `ELEMENT_LENGTHS`, `PORT_CLOCKS` and
    `ELEMENT_CLOCKS`; `absent` the absence classes its outputs hold and `absent_ports` the `Absent` form of each port
    whose whole value is one; `notes` the segments its item left unplaced, as `Unplaced` records; `reported`
    the records of each key of `_REPORTED` that has any; `cut` the files it read that end too early, as `CutFile`
    records; `blobs` the files its entry names, which reuse checks are still there; `formats` the wire formats its
    outputs hold, which reuse refuses once one is retired; `outside` the entries of earlier runs it read, for its
    activity alone.
    """
    with _RAN_LOCK:
        _RAN[checksum] = {
            "started": started.isoformat(),
            "ended": _now(),
            "output": output,
            PORTS: dict(ports),
            **lengths,
            ABSENT_SECTION: list(absent),
            ABSENT_PORTS: dict(absent_ports or {}),
            NOTES: [dict(n) for n in notes],
            **{key: [dict(n) for n in reported.get(key, ())] for key in _REPORTED},
            CUT: [dict(c) for c in cut],
            BLOBS: [dict(b) for b in blobs],
            FORMATS: list(formats),
        }
        _VERIFIED.pop(checksum, None)
        _OUTSIDE[checksum] = list(outside)


def _verified(checksum: str, evidence: str) -> None:
    with _RAN_LOCK:
        _VERIFIED[checksum] = evidence


def _verifies(checksum: str) -> str | None:
    with _RAN_LOCK:
        return _VERIFIED.pop(checksum, None)


def _note_ruled_out(doc: CarriedJob, found: bool) -> None:
    with _RAN_LOCK:
        (_RULED_OUT.add if found else _RULED_OUT.discard)((doc.carry.attempt, doc.checksum))


def ruled_out(task: object) -> bool:
    """Return, and forget, whether the last lookup of `task`'s job here met a result the identity rules alone kept out.

    The note is of the job's run attempt, so two runs in one process do not share it.
    """
    doc = doc_of(task)
    with _RAN_LOCK:
        found = (doc.carry.attempt, doc.checksum) in _RULED_OUT
        _RULED_OUT.discard((doc.carry.attempt, doc.checksum))
    return found


def noted(checksum: str) -> dict[str, Any]:
    """Return, and forget, what `ran` noted for job `checksum` here; a job that noted nothing has no output."""
    with _RAN_LOCK:
        found = _RAN.pop(checksum, None)
    nothing: dict[str, Any] = {"started": _now(), "ended": _now(), "output": None, ABSENT_SECTION: []}
    nothing.update({PORTS: {}, LENGTHS: {}, ELEMENT_LENGTHS: {}, ELEMENT_SPANS: {}, PORT_SPANS: {}})
    nothing.update({PORT_CLOCKS: {}, ELEMENT_CLOCKS: {}})
    nothing.update({ABSENT_PORTS: {}, NOTES: []})
    return found if found is not None else nothing


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


_PYDRA = PydraIdentityV2()
"""pydra's store identity, whose key and key check senselab's identity takes."""


IDENTITY = "senselab-identity@10"
"""The store identity senselab writes and reads; a store of any other is refused (`StoreIdentityMismatch`)."""


class StoreIdentityMismatch(StoreLayoutMismatch):  # type: ignore[misc]  # pydra is untyped
    """A results root written under another store identity than `IDENTITY`."""


@dataclass(frozen=True)
class SenselabIdentity:
    """`senselab-identity@10`: the key is the compiled node job's record, the slot its `context@5` fingerprint.

    The record is pydra's key of the job (`PydraIdentityV2.key`): its compiled node's record, plus `absent`, its
    absence triples in pydra's form, when it has any; its checksum is pydra's `record_checksum` of the record plus the
    absence suffix of those triples.
    """

    recorded_only: frozenset[str] = RECORDED_ONLY
    name: ClassVar[str] = IDENTITY
    fingerprint_name: ClassVar[str] = "context@5"
    scheme: ClassVar[int | None] = None

    def key(self, job: "PydraJob") -> dict[str, Any]:
        """Return the record the job's checksum digests: pydra's key of the job."""
        return dict(_PYDRA.key(job))

    def supplied_key(self, checksum: str) -> None:
        """Return None: senselab holds no supplied checksum, and `check_key` refuses a key-less publish."""
        return None

    def check_key(self, checksum: str, key: Mapping[str, Any]) -> bool:
        """Whether `key` is a `pydra-identity@2` record, never a supplied one, that pydra checks against `checksum`."""
        return isinstance(key, Mapping) and "supplied" not in key and bool(_PYDRA.check_key(checksum, key))

    def context(self, job: "PydraJob", phase: str) -> dict[str, Any]:
        """Return the lookup context the job carries, or the context of running it here, with its `senselab` section.

        The execute context also records when the call ran and its output identity (`ran`), and the entry's lineage
        digest.
        """
        doc = doc_of(job.task)
        section = doc.section()
        if phase == "lookup":
            return {**doc.carry.context.model_dump(mode="json"), JOB: section}
        section.update(noted(job.checksum), profile=doc.carry.profile.identity_digest())
        section[OTHER_RULES] = ruled_out(job.task)
        here = doc.execute_context()
        entry = EntryAddress(checksum=job.checksum, fingerprint=here.fingerprint())
        section[LINEAGE] = lineage_digest(entry, doc.reads)
        return {**here.model_dump(mode="json"), JOB: section}

    def fingerprint(self, context: Mapping[str, Any]) -> str:
        """Return the context's `context@5` fingerprint, its recorded-only sections left out."""
        return stored_context(context).fingerprint()


def _member_name(evidence: EquivalenceEvidence) -> str:
    return f"{evidence.canonical_digest()}.json"


def record_evidence(store: PortableStore, evidence: EquivalenceEvidence) -> None:
    """Write one verify-sampling comparison to the store's sidecar, named by its digest."""
    store.write_sidecar(EVIDENCE, _member_name(evidence), jcs_dumps(evidence.model_dump(mode="json")))


def stored_evidence(store: PortableStore) -> list[EquivalenceEvidence]:
    """Return every verify-sampling comparison the store holds, by digest; an unreadable one is logged and skipped."""
    found = []
    with store.sidecar(EVIDENCE) as side:
        for name in sorted(side.names()):
            try:
                with side.open_read(name) as member:
                    found.append(read_evidence(name, member.read()))
            except (OSError, ValueError) as err:
                logger.warning("an equivalence record was skipped: %s", err)
    return found


def ranked(
    stored: Sequence[tuple[Any, Mapping[str, Any], str]],
    here: ExecutionContext,
    policy: ReusePolicy,
    backend: str,
    equivalence: Equivalence,
) -> list[Candidate]:
    """Return the stored entries admitted for `here`: the equal fingerprint first, then those `policy` accepts."""
    mine = here.fingerprint()
    found: list[Candidate] = []
    for entry, context, digest in stored:
        try:
            theirs = stored_context(context)
        except ValueError as err:
            logger.warning("a stored context of backend %s was skipped: %s", backend, err)
            continue
        if entry.fingerprint == mine:
            found.insert(0, Candidate(entry, context, digest, 0, ReusePolicy.EXACT.value))
        elif acceptable(theirs, here, policy, backend=backend, equivalence=equivalence):
            found.append(Candidate(entry, context, digest, 1, policy.value))
    return found


def refuses(context: Mapping[str, Any]) -> bool:
    """Whether the recorded `context` of an entry says its outputs hold an environment absence, so it is never served.

    A context whose absence record is not a list of classes is refused as well.
    """
    section = context.get(JOB, {})
    classes = section.get(ABSENT_SECTION, []) if isinstance(section, Mapping) else None
    return not isinstance(classes, list) or ENVIRONMENT in classes


REQUIRED = (
    PORTS,
    LENGTHS,
    ELEMENT_LENGTHS,
    ELEMENT_SPANS,
    PORT_SPANS,
    ABSENT_PORTS,
    PORT_CLOCKS,
    ELEMENT_CLOCKS,
    READS,
    LINEAGE,
)
"""The sections an entry's recorded context must hold for the entry to be served (`recorded_sections`)."""


def recorded_sections(context: Mapping[str, Any]) -> dict[str, Any]:
    """Return each of the `REQUIRED` sections of an entry's recorded `context`.

    Raises:
        ValueError: the context records no `senselab` section, or one without them.
    """
    if unrecorded(context):
        raise ValueError(f"the entry's context does not record each of {', '.join(REQUIRED)}")
    return {k: context[JOB][k] for k in REQUIRED}


def unrecorded(context: Mapping[str, Any]) -> bool:
    """Whether an entry's recorded `context` lacks a section of `REQUIRED`: its job runs again."""
    section = context.get(JOB)
    return not isinstance(section, Mapping) or not all(k in section for k in REQUIRED)


def sourceless(context: Mapping[str, Any]) -> bool:
    """Whether an entry's recorded `context` has the span of a clip without the content of its source file."""
    section = context[JOB]
    held = [*section[PORT_SPANS].values(), *(s for spans in section[ELEMENT_SPANS].values() for s in spans)]
    return any(span is not None and len(span) < 3 for span in held)  # noqa: PLR2004 - a `ClipSpanNs`


def other_slice(context: Mapping[str, Any], policy: IdentityPolicy) -> bool:
    """Whether `policy` has another rule for a type an entry uses than its recorded `context` was taken under.

    An entry uses the types it records; one that records none is of other rules.
    """
    section = context.get(JOB)
    record = section.get(IDENTITY_POLICY) if isinstance(section, Mapping) else None
    if not isinstance(record, Mapping) or not isinstance(types := record.get("types"), list):
        return True
    return bool(record.get("slice") != slice_of(policy, types))


def recorded_notes(context: Mapping[str, Any]) -> list[Any]:
    """Return the notes an entry's recorded `context` holds (`ran`): none for an entry that recorded none."""
    section = context.get(JOB)
    notes = section.get(NOTES) if isinstance(section, Mapping) else None
    return notes if isinstance(notes, list) else []


def recorded_validations(context: Mapping[str, Any]) -> list[Any]:
    """Return the validation records an entry's recorded `context` holds (`ran`): none for one that recorded none."""
    return _recorded(context, VALIDATION)


def recorded_languages(context: Mapping[str, Any]) -> list[Any]:
    """Return the language records an entry's recorded `context` holds (`ran`): none for one that recorded none."""
    return _recorded(context, LANGUAGE)


def recorded_cuts(context: Mapping[str, Any]) -> list[Any]:
    """Return the cut files an entry's recorded `context` holds (`ran`): none for an entry that recorded none."""
    return _recorded(context, CUT)


def _recorded(context: Mapping[str, Any], key: str) -> list[Any]:
    section = context.get(JOB)
    found = section.get(key) if isinstance(section, Mapping) else None
    return found if isinstance(found, list) else []


def recorded_formats(context: Mapping[str, Any]) -> list[str]:
    """Return the wire formats an entry's recorded `context` names (`ran`): none for an entry that recorded none."""
    section = context.get(JOB)
    found = section.get(FORMATS) if isinstance(section, Mapping) else None
    return [f for f in found if isinstance(f, str)] if isinstance(found, list) else []


def recorded_blobs(context: Mapping[str, Any]) -> list[Any]:
    """Return the blobs an entry's recorded `context` names (`ran`): none for an entry that recorded none."""
    section = context.get(JOB)
    found = section.get(BLOBS) if isinstance(section, Mapping) else None
    return found if isinstance(found, list) else []


def recorded_output(context: Mapping[str, Any]) -> str | None:
    """Return the output identity an entry's recorded `context` names (`ran`), None when it names none."""
    section = context.get(JOB)
    output = section.get("output") if isinstance(section, Mapping) else None
    return output if isinstance(output, str) else None


def recorded_lineage(context: Mapping[str, Any]) -> str | None:
    """Return the lineage digest an entry's recorded `context` names, None when it names none."""
    section = context.get(JOB)
    found = section.get(LINEAGE) if isinstance(section, Mapping) else None
    return found if isinstance(found, str) else None


def records(context: Mapping[str, Any], outputs: str, lineage: str | None) -> bool:
    """Whether `context` is of the entry of output identity `outputs` and lineage digest `lineage`, not of another."""
    return (recorded_output(context), recorded_lineage(context)) == (outputs, lineage)


class SenselabReuse:
    """The reuse rule of a senselab store: the run's policy and classes admit, its license and verify rules decide.

    Entries are ranked in the process that looks up, against the context of running the job there: the equal
    fingerprint first, then each entry the job's reuse policy accepts under the measured classes (split by the store's
    disagreeing evidence). A result whose env license the run refuses is refused; a sampled cross-context hit is
    verified. A served entry's reuse activity is written to its run's provenance.
    """

    def __init__(self, run_root: Path | None = None) -> None:
        """Bind to no store yet; reuse activities go to run directories under `run_root` (`run_dir_of`)."""
        self._store: PortableStore | None = None
        self.run_root = run_root

    def __getstate__(self) -> dict[str, Any]:
        """Return the state a pickled store carries: no bound store."""
        return {**self.__dict__, "_store": None}

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore an unbound hook."""
        self.__dict__.update(state)

    def bind(self, store: PortableStore) -> None:
        """Bind to `store`, whose sidecar holds the evidence."""
        self._store = store

    def equivalence(self, given: Equivalence) -> Equivalence:
        """Return `given` split by every disagreeing comparison the store holds."""
        if self._store is None or not any(given.values()):
            return given
        table = given
        for evidence in self._evidence():
            if not evidence.agree:
                table = split_class(table, evidence.backend, evidence.stored.member(), evidence.current.member())
        return table

    def _evidence(self) -> list[EquivalenceEvidence]:
        assert self._store is not None
        return stored_evidence(self._store)

    def rank(
        self, current: Mapping[str, Any], stored: Sequence[tuple[Any, Mapping[str, Any], str]], task: object
    ) -> list[Candidate]:
        """Return the admitted entries for the job in its `lookup_context`."""
        doc = doc_of(task)
        _note_ruled_out(doc, False)
        return self.admitted(stored, doc.lookup_context(), ReusePolicy(doc.run.reuse), doc.backend, doc.equivalence)

    def admitted(
        self,
        stored: Sequence[tuple[Any, Mapping[str, Any], str]],
        here: ExecutionContext,
        policy: ReusePolicy,
        backend: str,
        equivalence: Equivalence,
    ) -> list[Candidate]:
        """Return the entries admitted in `here`, the equal fingerprint first, then those `policy` accepts."""
        return ranked(stored, here, policy, backend, self.equivalence(equivalence))

    def verdict(self, candidate: Candidate, current: Mapping[str, Any], task: object) -> Verdict:  # noqa: ARG002
        """Return what the run does with `candidate` for the job in its `lookup_context` (`decide`)."""
        doc = doc_of(task)
        note = functools.partial(_note_ruled_out, doc, True)
        return self.decide(candidate, doc.run, doc.checksum, doc.lookup_context(), note)

    def _lost_blobs(self, candidate: Candidate) -> bool:
        """Whether the entry names a blob its store no longer holds, or holds at another size: the job runs again."""
        listed = recorded_blobs(candidate.context)
        if not listed:
            return False
        if self._store is None or str(candidate.entry.root) != self._store.path:
            return True
        return blobs.missing(self._store, listed)

    @staticmethod
    def _retired(candidate: Candidate) -> bool:
        """Whether the entry recorded an output in a wire format that is retired: the job runs again."""
        return any(tag.split(".", 1)[0] in RETIRED_WIRE_FORMATS for tag in recorded_formats(candidate.context))

    def decide(
        self,
        candidate: Candidate,
        run: RunConfig,
        key: str,
        here: ExecutionContext,
        note: Callable[[], None] = lambda: None,
    ) -> Verdict:
        """Return what `run` does with `candidate` for the job of key digest `key` in `here`.

        An entry that `refuses` is replaced. One with lost blobs, a retired wire format or a record without the
        `REQUIRED` sections (`unrecorded`) or a clip's source (`sourceless`) is replaced at the job's own address, else
        skipped. One recorded under other rules for a type it uses (`other_slice`) is replaced or skipped likewise, and
        `note` is called when it would be served but for that. One whose license the run refuses is refused; a sampled
        hit is verified; any other is served.
        """
        if refuses(candidate.context):
            return Verdict.REPLACE
        lacking = unrecorded(candidate.context) or sourceless(candidate.context)
        if lacking or self._lost_blobs(candidate) or self._retired(candidate):
            own = self._store is not None and str(candidate.entry.root) == self._store.path
            return Verdict.REPLACE if own and candidate.rank == 0 else Verdict.SKIP
        entry = StoredContext(
            candidate.entry.fingerprint, stored_context(candidate.context), ReusePolicy(candidate.admitted_by)
        )
        said = servable(run, key, here, entry)
        if other_slice(candidate.context, run.identity_policy):
            if said is Servable.SERVE:
                note()
            own = self._store is not None and str(candidate.entry.root) == self._store.path
            return Verdict.REPLACE if own and candidate.rank == 0 else Verdict.SKIP
        return {Servable.SERVE: Verdict.SERVE, Servable.VERIFY: Verdict.VERIFY, Servable.REFUSE: Verdict.REFUSE}[said]

    def served(
        self,
        candidate: Candidate,
        current: Mapping[str, Any],  # noqa: ARG002
        task: object,
        entry: "StoredEntry",
    ) -> None:
        """Write the reuse activity of serving `entry` for the job to its run's provenance, before it is served.

        No output of the entry is read.

        Raises:
            ValueError: the entry records no output identity, or not each `REQUIRED` section; it is not served.
        """
        doc = doc_of(task)
        if recorded_output(entry.context) is None:
            raise ValueError(f"the entry {entry.ref.fingerprint} of {doc.checksum} records no output identity")
        policy = ReusePolicy(candidate.admitted_by)
        record_reuse(doc, entry.context, policy, doc.lookup_context(), self.run_root)

    def compare(
        self,
        candidate: Candidate,
        stored: "StoredEntry",
        fresh: Mapping[str, Any],
        fresh_digest: str,
        task: object,  # noqa: ARG002
    ) -> None:
        """Compare a verified job's fresh outputs with the stored ones under the run's thresholds; record the evidence.

        A disagreement splits the class of the two contexts for every later lookup.
        """
        doc = doc_of(task)
        held, made = (flac_entries.resolved(port_outputs(found)) for found in (stored.outputs, fresh))
        comparison = compare(held, made, doc.run.thresholds)
        evidence = EquivalenceEvidence(
            task=doc.job.call.task.name,
            backend=doc.backend,
            key=doc.checksum,
            stored=EvidenceSide.of(stored_context(candidate.context)),
            current=EvidenceSide.of(doc.execute_context()),
            mismatched=comparison.differences,
            thresholds=comparison.thresholds,
            run=doc.carry.attempt,
        )
        if self._store is not None:
            record_evidence(self._store, evidence)
        if not comparison.agree:
            logger.warning(
                "verify: %s disagrees with its stored result in %s", doc.backend, ", ".join(comparison.paths)
            )
        _verified(doc.checksum, evidence.canonical_digest())


def _run_dir(plan_hash: str, run_root: Path | None) -> Path:
    found = run_dir_of(plan_hash, run_root)
    found.mkdir(parents=True, exist_ok=True)
    return found


def record_execution(  # noqa: PLR0913 - the run root, then pydra's `on_commit` arguments
    run_root: Path | None,
    staged: object,
    checksum: str,
    key: Mapping[str, Any],
    context: Mapping[str, Any],
    digest: str,
) -> None:  # noqa: ARG001
    """The store's `on_commit` (bound to `run_root`): write an entry's executed activity to its run's provenance.

    The activity is written before the entry's rename, in `run_dir_of(plan, run_root)`.

    The activity names the job's node and plan, the inputs it used, the output identity of its outputs and, for a
    verified job, the evidence its comparison recorded (noted by `SenselabReuse.compare`, which runs before this).
    """
    section = context[JOB]
    here = stored_context(context)
    ref = JobRef(plan_hash=section["plan"], node=section["node"], element=tuple(section["element"]))
    read = list(used(READS_FORM.validate_python(section[READS])))
    attributes: dict[str, object] = {
        POLICY_ATTRIBUTE: section[IDENTITY_POLICY],
        CALL_ATTRIBUTE: section[CALL],
        INPUTS_ATTRIBUTE: section[INPUTS],
        READS_ATTRIBUTE: section[READS],
        LINEAGE_ATTRIBUTE: section[LINEAGE],
    }
    with _RAN_LOCK:
        outside = _OUTSIDE.pop(checksum, None)
    if outside:
        attributes[EXTERNAL_ATTRIBUTE] = outside
    if missing := _recorded(context, NOT_GIVEN):
        attributes[NOT_GIVEN_ATTRIBUTE] = missing
    if notes := recorded_notes(context):
        attributes[UNPLACED_ATTRIBUTE] = notes
    attributes |= {f"senselab:{key}": found for key in _REPORTED if (found := _recorded(context, key))}
    verifies = _verifies(checksum)
    if verifies is not None:
        attributes["senselab:verifies"] = verifies
    started = datetime.fromisoformat(section["started"])
    output = section["output"]
    if output is None:
        raise RuntimeError(f"job {ref} published outputs its call never noted (ran)")
    provenance = ProvStore()
    model = section[MODEL]
    agent, activity = execution_records(
        checksum,
        None if model is None else ModelIdentity.model_validate(model),
        here,
        section["profile"],
        read,
        output,
        started,
        attributes,
        ref,
    )
    entities = (kprov.entity(i, core_vocabulary()) for i in dict.fromkeys([*(i for _, i in read), output]))
    provenance.add(kprov.plan(ref.plan_hash, core_vocabulary()), *entities, agent, activity)
    provenance.write(_run_dir(ref.plan_hash, run_root), (ref.node, ref.element))


def record_reuse(
    doc: CarriedJob,
    entry: Mapping[str, Any],
    policy: ReusePolicy,
    current: ExecutionContext,
    run_root: Path | None,
) -> None:
    """Write the `senselab:Reuse` of serving `doc`'s job the entry whose recorded context is `entry`.

    `current` is the context the entry was admitted for. The activity goes to the provenance of the job's run, under
    `run_root` (`run_dir_of`).

    Raises:
        ValueError: as `recorded_sections`.
    """
    stored, section = stored_context(entry), entry[JOB]
    identity, lineage = section["output"], recorded_sections(entry)[LINEAGE]
    agent, stored_agent = agent_record(doc.model, current), agent_record(doc.model, stored)
    own: dict[str, object] = {
        "senselab:storedAgent": stored_agent.id,
        **verify_attributes(doc.run),
        CHECKSUM_ATTRIBUTE: doc.checksum,
        ELEMENT_ATTRIBUTE: list(doc.ref.element),
        CALL_ATTRIBUTE: doc.call.model_dump(mode="json"),
        INPUTS_ATTRIBUTE: doc.inputs,
        READS_ATTRIBUTE: READS_FORM.dump_python(doc.reads, mode="json"),
        LINEAGE_ATTRIBUTE: lineage,
        STORED_RUN_ATTRIBUTE: f"plan:{section['plan']}",
        "senselab:context": context_record(current),
        "senselab:storedContext": context_record(stored),
        "senselab:reusePolicy": policy.value,
        POLICY_ATTRIBUTE: policy_record(doc.run.identity_policy, doc.backend, section[IDENTITY_POLICY]["types"]),
    }
    own |= {k: v for k, v in ((NOT_GIVEN_ATTRIBUTE, doc.not_given), (EXTERNAL_ATTRIBUTE, doc.outside)) if v}
    if stored.env_license is None:
        own["senselab:unlicensedReuse"] = True
    if rounding := _recorded(entry, ROUNDING):
        own[f"senselab:{ROUNDING}"] = rounding
    if policy is ReusePolicy.EQUIVALENT:
        own["senselab:equivalence"] = equivalence_digest(doc.equivalence)
    now = datetime.now(timezone.utc)
    reuse = kprov.activity(
        core_vocabulary(),
        types=["senselab:Reuse"],
        attributes=own,
        used=[kprov.Usage(identity)],
        associations=[plan_link(agent, doc.ref)],
        started=now,
        ended=now,
    )
    provenance = ProvStore()
    provenance.add(
        kprov.plan(doc.ref.plan_hash, core_vocabulary()),
        kprov.entity(identity, core_vocabulary()),
        agent,
        stored_agent,
        reuse,
    )
    provenance.write(_run_dir(doc.ref.plan_hash, run_root), (doc.ref.node, doc.ref.element))


def collect_store(store: PortableStore) -> list[str]:
    """Collect `store` (`PortableStore.collect`) and the blobs no entry names or request directories left behind.

    Returns the blob names and request directories removed (`blobs.collect`).
    """
    store.collect()
    return blobs.collect(store, lambda: blobs.referenced_by(Path(store.path)))


def open_store(
    root: Path, work: Path, lease: LeaseSettings | None = None, run_root: Path | None = None
) -> PortableStore:
    """Open the senselab store at `root`, every job running in a directory of its own under `work`.

    The provenance of what it computes or serves goes to run directories under `run_root` (`run_dir_of`).

    Both are on storage every node sees; `work` is the run's private directory. `lease` bounds the store's job leases
    (`warm.lease_settings` of the run's profile); None keeps pydra's defaults, which a reader that takes no lease uses.

    Raises:
        StoreIdentityMismatch: the root's header names another identity than `IDENTITY`.
        StoreLayoutMismatch: the header differs in any other key.
    """
    work = Path(work).absolute()

    def work_dir(checksum: str, fingerprint: str, attempt: str) -> Path:
        return work / checksum / fingerprint / attempt

    try:
        return PortableStore(
            Path(root),
            trust="shared",
            identity=SenselabIdentity(),
            reuse=SenselabReuse(run_root),
            on_commit=functools.partial(record_execution, run_root),
            work_dir=work_dir,
            lease_settings=lease,
        )
    except StoreLayoutMismatch as err:
        if err.key != "identity":
            raise
        found = _header_identity(Path(root))
        raise StoreIdentityMismatch(
            "identity",
            f"the results root {root} is a {found} store, not {IDENTITY}: sl.resume computes a run of the cache again; "
            "else choose another folder with sl.use(store=...), or remove that one if no version of senselab uses it",
        ) from err


def _header_identity(root: Path) -> object:
    """Return the identity name the store header at `root` records, or None when it cannot be read."""
    try:
        return LayoutHeader.from_json((root / HEADER_NAME).read_bytes()).identity.get("name")
    except (OSError, StoreLayoutUnknown):
        return None


def entry_ref(store: PortableStore, entry: EntryAddress) -> EntryRef:
    """Return pydra's reference of `entry` in the store's own root."""
    return EntryRef(store.path, cdir_for(entry.checksum), entry.fingerprint)


def stored_port(store: PortableStore, entry: EntryAddress, port: str) -> object:
    """Return the stored form of output port `port` of `entry`: one read opening that port's members alone.

    Raises:
        FileNotFoundError: the entry is not stored.
        LookupError: the entry holds no such port.
        OSError, ValueError: the entry cannot be read.
    """
    name = f"{PORT}{port}"
    found = {port: store.read(entry_ref(store, entry), None, outputs=(name,)).outputs[name]}
    return flac_entries.resolved(blobs.resolved(store, found))[port]


def reading_store(root: Path) -> PortableStore:
    """Open the senselab store at `root` to read entries alone.

    Raises:
        FileNotFoundError: there is no directory at `root`.
        StoreIdentityMismatch, StoreLayoutMismatch: as `open_store`.
    """
    if not root.is_dir():
        raise FileNotFoundError(f"the result store {root} is gone")
    return open_store(root, root)


def read_context(store: PortableStore, entry: EntryAddress) -> dict[str, Any]:
    """Return the recorded context of `entry`: one read opening `context.json` alone.

    Raises:
        As `stored_port`.
    """
    return dict(store.read(entry_ref(store, entry), None, outputs=()).context)


class DamagedEntry(ValueError):
    """What is stored of an entry fails a check that binds it to its address."""


class StoredContexts:
    """Reads the recorded context of an entry of `store`: one read opening `context.json` alone.

    An entry the store moved to its quarantine as damaged, in this read or an earlier one, raises `DamagedEntry`.
    """

    def __init__(self, store: PortableStore) -> None:
        """Read from `store`; its quarantine is listed when an entry is first missed."""
        self.store = store
        self._aside: list[tuple[str, set[str]]] | None = None

    def __call__(self, named: Stored) -> Mapping[str, Any]:
        """Return the context of `named`.

        Raises:
            FileNotFoundError: it is not in the store. DamagedEntry: it is damaged. OSError, ValueError, LookupError:
                it cannot be read.
        """
        try:
            return read_context(self.store, named.entry)
        except CorruptEntry as err:
            raise DamagedEntry(str(err)) from None
        except FileNotFoundError:
            if self._damaged(named):
                raise DamagedEntry(f"the entry {_address(named.entry)} was moved aside as damaged") from None
            raise

    def _damaged(self, named: Stored) -> bool:
        """Whether a copy of `named` in the quarantine, known by what is left of it, fails a check of the store."""
        with self.store._open() as root:
            try:
                quarantine = root.child(self.store.header.dirs["quarantine"])
            except FileNotFoundError:
                return False
            with quarantine:
                if self._aside is None:
                    self._aside = [(e.name, _names(quarantine, e.name)) for e in quarantine.scandir() if e.is_dir()]
                for name, names in self._aside:
                    if names & {_address(named.entry), named.lineage}:
                        with quarantine.child(name) as copy:
                            try:
                                entry = named.entry
                                self.store.format.read(
                                    copy, entry.checksum, entry.fingerprint, None, self.store.trust, root=root
                                )
                            except CorruptEntry:
                                return True
        return False


def _address(entry: EntryAddress) -> str:
    return f"{cdir_for(entry.checksum)}/{entry.fingerprint}"


def _names(quarantine: "StorageDir", name: str) -> set[str]:
    """Return what the copy `name` in `quarantine` can be known by: its address, its lineage digest, both or neither."""
    found: set[str] = set()
    with quarantine.child(name) as copy:
        for member in ("entry.json", "context.json"):
            try:
                with copy.open_read(member) as held:
                    document = json.loads(held.read())
                if member == "entry.json":
                    found.add(
                        _address(EntryAddress.model_validate({k: document[k] for k in EntryAddress.model_fields}))
                    )
                else:
                    found.add(document["context"][JOB][LINEAGE])
            except (OSError, ValueError, LookupError, TypeError):
                continue
    return found


class HeldEntry(typing.NamedTuple):
    """An entry read whole: its outputs by port, its context and its lineage digest."""

    outputs: dict[str, object]
    context: ExecutionContext
    lineage: str


def read_entry(store: PortableStore, entry: EntryAddress, identity: str) -> HeldEntry | None:
    """Return `entry` as the store's own root holds it, or None.

    None when the entry is not there, cannot be read, or records another output identity than `identity`.
    """
    try:
        found = store.read(entry_ref(store, entry), None)
        held = flac_entries.resolved(blobs.resolved(store, held_outputs(found)))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as err:
        logger.warning("the entry %s of %s was not read: %s", entry.fingerprint, entry.checksum, err)
        return None
    if recorded_output(found.context) != identity:
        return None
    return HeldEntry(held, stored_context(found.context), recorded_sections(found.context)[LINEAGE])


def read_absences(store: PortableStore, entry: EntryAddress, identity: str) -> Absences | None:
    """Return what the context of `entry` records of its absences, without its outputs, or None as `read_entry`."""
    try:
        context = read_context(store, entry)
        ports = {port: Absent.model_validate(form) for port, form in recorded_sections(context)[ABSENT_PORTS].items()}
    except (OSError, ValueError, LookupError):
        return None
    return Absences(refuses(context), ports) if recorded_output(context) == identity else None


def held_outputs(result: "Result") -> dict[str, object]:
    """Return the stored outputs of each port a pool job's result holds (`port_outputs`)."""
    outputs = result.outputs
    return port_outputs(outputs if isinstance(outputs, Mapping) else attrs.asdict(outputs, recurse=False))


def port_outputs(outputs: Mapping[str, object]) -> dict[str, object]:
    """Return a node's stored outputs by port: each `port_<p>` output as `p`."""
    return {name.removeprefix(PORT): value for name, value in outputs.items() if name.startswith(PORT)}


def read_outputs(store: PortableStore, entry: EntryAddress, identity: str) -> dict[str, object] | None:
    """Return the stored outputs of `entry` when it records output identity `identity`, or None (`read_entry`)."""
    found = read_entry(store, entry, identity)
    return None if found is None else found.outputs
