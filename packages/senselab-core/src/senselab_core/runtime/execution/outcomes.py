"""A pool job's outcome as the `ResultRef` the coordinator holds: `ref_of`, `stored_ref`, and its failures."""

import logging
from collections.abc import Mapping
from typing import Any, cast

import attrs

from senselab_core.kernel.absent import Absent
from senselab_core.kernel.identity import ReusePolicy
from senselab_core.runtime.execution.absence import check_cause, from_pydra
from senselab_core.runtime.execution.events import UNPLACEABLE
from senselab_core.runtime.execution.executor import (
    CutFile,
    EntryAddress,
    FaultRecord,
    JobRef,
    LanguageNote,
    ResultRef,
    Unplaced,
    Validation,
    ValueClocks,
)
from senselab_core.runtime.execution.nodes import ELEMENTS, SCALAR
from senselab_core.runtime.execution.outputs import PORTS, framed
from senselab_core.runtime.execution.portable import (
    ABSENT_PORTS,
    ELEMENT_CLOCKS,
    ELEMENT_LENGTHS,
    ELEMENT_SPANS,
    JOB,
    LENGTHS,
    LINEAGE,
    OTHER_RULES,
    PORT_CLOCKS,
    PORT_SPANS,
    JobCarry,
    recorded_cuts,
    recorded_languages,
    recorded_notes,
    recorded_output,
    recorded_sections,
    recorded_validations,
)
from senselab_core.vendor.pydra.engine.job import Job
from senselab_core.vendor.pydra.engine.portable.store import Committed, PortableStore
from senselab_core.vendor.pydra.engine.result import Result
from senselab_core.vendor.pydra.engine.runner import Failed, result_error
from senselab_core.vendor.pydra.workers.pool.pool import UnplaceableJob

logger = logging.getLogger("senselab")

RULED_OUT = "the identity rules of a type they use changed, or they were stored without the types they use"
"""Why a stored result that would be served is not, by the identity rules alone (`portable.ruled_out`)."""


class RuledOutTally:
    """The jobs of a run whose stored results the identity rules alone kept out, by key; leaving it logs how many."""

    def __init__(self) -> None:
        """Hold none."""
        self.nodes: set[str] = set()
        self.keys: set[str] = set()

    def add(self, node: str, key: str, out: bool) -> None:
        """Hold the job of `node` at `key` if it is `out`, and log the first of each node."""
        if not out:
            return
        if node not in self.nodes:
            logger.warning("node %s: stored results are not reused and are computed again: %s", node, RULED_OUT)
        self.nodes.add(node)
        self.keys.add(key)

    def __enter__(self) -> None:
        """Start."""

    def __exit__(self, *_: object) -> None:
        """Log how many there are; nothing for none."""
        if self.keys:
            logger.warning("%d stored results were not reused and are computed again: %s", len(self.keys), RULED_OUT)


def ref_of(pool_job: Job, carry: JobCarry, outcome: object, store: PortableStore) -> ResultRef:  # noqa: PLR0911
    """Return the `ResultRef` of a pool job's outcome: its entry, output identity, identities and lengths, or failure.

    A `Committed` (the pool's report) is read with `read_committed` of the entry's context and the node's summary
    outputs alone (`NodeOutputs.summary`); a store hit's `Result` holds them already. The output identity, port
    identities and lengths are the ones the entry's context records, the `bool` values and element identities its
    summary outputs. A job whose entry lost the address to one of equal outputs is served that one, exact. An entry
    that cannot be read, a result whose outputs are not the entry's (kept aside after losing
    the address) or that records no entry, output identity or port identities is a gap.
    """
    ref, key = carry.job.ref, carry.key_digest
    if isinstance(outcome, Failed):
        return ResultRef(job=ref, key_digest=key, failure=pool_failure(outcome.error))
    result: Result | None
    if isinstance(outcome, Committed):
        committed: Committed | None = outcome
        try:
            result = store.read_committed(pool_job, outcome, outputs=summary_of(pool_job.task))
        except (OSError, ValueError, LookupError) as err:
            return ResultRef(job=ref, key_digest=key, failure=FaultRecord.gap_of("EntryUnreadable", str(err)))
    else:
        assert isinstance(outcome, Result)
        result, committed = outcome, outcome.committed
    if result is not None and result.errored:
        return ResultRef(job=ref, key_digest=key, failure=result_failure(pool_job, result))
    output = None if result is None else recorded_output(result.context)
    if committed is None or result is None or output is None:
        unnamed = FaultRecord.gap_of("EntryUnrecorded", f"the result of {ref} names no entry and output identity")
        return ResultRef(job=ref, key_digest=key, failure=unnamed)
    if not committed.stored:
        kept = FaultRecord.gap_of("OutputsNotStored", f"the outputs of {ref} lost its address to another entry")
        return ResultRef(job=ref, key_digest=key, failure=kept)
    served: str | None
    if committed.served:
        served = (carry.run.reuse if result.cross_context else ReusePolicy.EXACT).value
    else:
        served = None if committed.won else ReusePolicy.EXACT.value
    found = stored_ref(ref, key, result, committed.entry.fingerprint, served)
    return found if isinstance(carry.job.clocks, FaultRecord) else framed(found, carry.job.clocks)


def stored_ref(ref: JobRef, key: str, result: Result, fingerprint: str, served: str | None) -> ResultRef:
    """Return the `ResultRef` of job `ref` (checksum `key`) whose entry at `fingerprint` `result` read.

    `result` holds the entry's context and its summary outputs alone (`summary_of`); `served` is the reuse it was
    served under, None when the job ran. Its frames are unset (`framed` sets a run's). A context with no output
    identity or port identities is a gap.
    """
    output = recorded_output(result.context)
    try:
        if output is None:
            raise ValueError(f"the result of {ref} names no output identity")
        recorded = recorded_sections(result.context)
        absent = {p: check_cause(Absent.model_validate(form)) for p, form in recorded[ABSENT_PORTS].items()}
        notes = tuple(Unplaced.model_validate(n) for n in recorded_notes(result.context))
        languages = tuple(LanguageNote.model_validate(n) for n in recorded_languages(result.context))
        cuts = tuple(CutFile.model_validate(c) for c in recorded_cuts(result.context))
        counts = [Validation.model_validate(n).above_zero() for n in recorded_validations(result.context)]
    except ValueError as err:
        return ResultRef(job=ref, key_digest=key, failure=FaultRecord.gap_of("EntryUnrecorded", str(err)))
    summary = dict(result.outputs)
    elements = {n.removeprefix(ELEMENTS): v for n, v in summary.items() if n.startswith(ELEMENTS)}
    return ResultRef(
        job=ref,
        key_digest=key,
        entry=EntryAddress(checksum=key, fingerprint=fingerprint),
        output_identity=output,
        lineage=recorded[LINEAGE],
        served=served,
        other_rules=served is None and result.context[JOB].get(OTHER_RULES) is True,
        port_identities={p: k["identity"] for p, k in recorded[PORTS].items()},
        port_hashers={p: k["hasher"] for p, k in recorded[PORTS].items()},
        element_identities={p: tuple(k["identity"] for k in items) for p, items in elements.items()},
        element_hashers={p: tuple(k["hasher"] for k in items) for p, items in elements.items()},
        scalars={
            n.removeprefix(SCALAR): v if isinstance(v, bool) else from_pydra(v)
            for n, v in summary.items()
            if n.startswith(SCALAR)
        },
        absent=absent,
        notes=notes,
        language=languages,
        cut=cuts,
        validation=tuple(note for note in counts if note.counts),
        lengths_ns=recorded[LENGTHS],
        element_lengths_ns=recorded[ELEMENT_LENGTHS],
        element_spans_ns={
            p: tuple(None if s is None else tuple(s) for s in spans) for p, spans in recorded[ELEMENT_SPANS].items()
        },
        port_spans_ns={p: None if s is None else tuple(s) for p, s in recorded[PORT_SPANS].items()},
        port_clocks={p: ValueClocks.model_validate(c) for p, c in recorded[PORT_CLOCKS].items()},
        element_clocks={
            p: tuple(ValueClocks.model_validate(c) for c in items) for p, items in recorded[ELEMENT_CLOCKS].items()
        },
    )


def summary_of(task: object) -> tuple[str, ...]:
    """Return the summary outputs of a compiled node's task (`NodeOutputs.summary`): its `scalar_` and `elements_`."""
    outputs = cast(Any, type(task)).Outputs
    return tuple(sorted(f.name for f in attrs.fields(outputs) if f.name.startswith((SCALAR, ELEMENTS))))


def result_failure(job: Job, result: Result) -> FaultRecord:
    """Return the failure of an errored pool result: the fault the pool classified it as (`Result.fault`).

    A result with no fault is a content fault named by the error's last line, or by why it has no error record.
    """
    if result.fault is not None:
        return FaultRecord.from_pool(result.fault.to_json(), "TaskError")
    error = result_error(job, result)
    return FaultRecord.from_pool({"kind": "content", "message": result.failure or str(error)}, "TaskError")


def pool_failure(error: BaseException) -> FaultRecord:
    """Return the senselab fault record of a job the pool failed: from the pool's own record when it carries one."""
    fault = getattr(error, "fault", None)
    if isinstance(fault, Mapping):
        return FaultRecord.from_pool(fault, type(error).__name__)
    if isinstance(error, UnplaceableJob):
        return FaultRecord.from_pool({"kind": "resource", "message": str(error)}, UNPLACEABLE)
    return FaultRecord.from_exception(error)
