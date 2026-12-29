"""The provenance completeness check of a run: `check_provenance`, `committed_keys`, `activity_key`, `ProvenanceReport`.

`check_provenance` checks four rules of ADR-010, reading the run directory alone:

- Every committed item has at least one execution or one `senselab:Reuse`.
- A writer records at most one `senselab:Reuse` per item per attempt: its document holds no more Reuse of one key at one
  graph node than the run has jobs with that key and node.
- What a job of the run read, and what made one absent, is of a job it reads by the plan, and each job with a result has
  a document of its own that is about it (`RunLineage.misnamed`).
- Every entry an activity read, a dropped member's too, is one an execution of the run made or a Reuse of it served, by
  its address and lineage digest, or is listed in its `senselab:externalReads`.

Several executions of one key are allowed: one per execution context, and one per job of equal inputs.
"""

import json
import typing
from collections import Counter
from collections.abc import Collection
from dataclasses import dataclass, field
from pathlib import Path

from senselab_core.kernel import prov as kprov
from senselab_core.kernel.identity import ExecutionContext
from senselab_core.runtime.execution.events import RESULTS, read_events
from senselab_core.runtime.execution.executor import EntryAddress
from senselab_core.runtime.execution.lineage import READS_ATTRIBUTE, READS_FORM, InputRead
from senselab_core.runtime.execution.portable import LINEAGE_ATTRIBUTE
from senselab_core.runtime.execution.records import CHECKSUM_ATTRIBUTE
from senselab_core.runtime.execution.results import JobReader
from senselab_core.runtime.execution.run import PLAN_FILE, load_plan
from senselab_core.runtime.execution.run_lineage import RunLineage, external_reads
from senselab_core.runtime.provenance import PROV_DIR, ProvStore


@dataclass(frozen=True)
class ProvenanceReport:
    """What `check_provenance` found: the counts it compared and each problem as one sentence."""

    committed: int
    executions: int
    reuses: int
    problems: tuple[str, ...] = field(default=())

    @property
    def complete(self) -> bool:
        """Whether nothing is wrong."""
        return not self.problems

    def require(self) -> None:
        """Raise `ProvenanceIncomplete` naming every problem, unless there is none."""
        if self.problems:
            raise ProvenanceIncomplete(self)


class ProvenanceIncomplete(AssertionError):
    """A run's provenance does not account for what it committed."""

    def __init__(self, report: ProvenanceReport) -> None:
        """Name `report`'s problems and its counts."""
        super().__init__(
            f"provenance incomplete ({report.committed} committed keys, {report.executions} executions, "
            f"{report.reuses} reuses): " + "; ".join(report.problems)
        )
        self.report = report


def committed_keys(run_dir: Path) -> set[str]:
    """Return the key digest of every job a result stands for in `run_dir`: its `finished` and `cache_hit` lines."""
    return {e.key for e in read_events(run_dir) if e.kind in RESULTS and e.key is not None}


def _jobs_per_item(run_dir: Path) -> Counter[tuple[str, str]]:
    """Return how many committed jobs the run has per (key digest, graph node)."""
    return Counter((e.key, e.node or "") for e in read_events(run_dir) if e.kind in RESULTS and e.key is not None)


def _reuse_items(data: bytes) -> list[tuple[str, str]]:
    """Return the (key digest, graph node) of each `senselab:Reuse` in one writer's document."""
    graph = json.loads(data).get("@graph", [])
    found: list[tuple[str, str]] = []
    for node in graph:
        if "senselab:Reuse" not in node.get("@type", []):
            continue
        key = str(kprov.literal_value(node[CHECKSUM_ATTRIBUTE]))
        roles = [a.get("prov:hadRole", {}) for a in node.get("prov:qualifiedAssociation", [])]
        found.append((key, str(next((r.get("senselab:nodeId") for r in roles if r.get("senselab:nodeId")), ""))))
    return found


def activity_key(record: kprov.Record) -> str:
    """Return the checksum the activity `record` names: the form the events and the outcomes name a job's key in."""
    return str(kprov.literal_value(record.node()[CHECKSUM_ATTRIBUTE]))


def _entry(record: kprov.Record) -> EntryAddress:
    """Return the entry the execution `record` made, or the Reuse `record` served."""
    name = "senselab:storedContext" if "senselab:Reuse" in record.types() else "senselab:context"
    form = typing.cast(dict[str, object], kprov.literal_value(record.node()[name]))
    context = ExecutionContext.model_validate({k: v for k, v in form.items() if k != "format"})
    return EntryAddress(checksum=activity_key(record), fingerprint=context.fingerprint())


def _read(record: kprov.Record) -> list[tuple[EntryAddress, str]]:
    """Return the entry and lineage digest of each value and `Absent` the activity `record` read that a job stored."""
    reads = READS_FORM.validate_python(kprov.literal_value(record.node()[READS_ATTRIBUTE]))
    return [
        (r.producer.entry, r.producer.lineage) for r in reads if not isinstance(r, InputRead) and r.producer is not None
    ]


def _misnamed(run_dir: Path) -> list[str]:
    """Return `RunLineage.misnamed` of the run in `run_dir`; nothing for one with no written plan."""
    if not (run_dir / PLAN_FILE).is_file():
        return []
    placed = load_plan(run_dir)
    ids = [row.id for row in placed.manifest.rows]
    jobs = JobReader(placed.graph, read_events(run_dir), lambda *_: None, placed.groups, ids)
    return list(RunLineage(placed, jobs, run_dir).misnamed())


def check_provenance(
    run_dir: Path, *, committed: Collection[str] | None = None, reuses: int | None = None
) -> ProvenanceReport:
    """Compare what `run_dir` committed with the activities in its `prov/`, by the four rules of ADR-010.

    Every committed key must have an execution or a Reuse, and no writer's document may hold more Reuse of one key at
    one graph node than the run has jobs with that key and node. Every entry an activity read must be one an execution
    made or a Reuse served, of that lineage digest, and given by a job its reader reads. With `reuses`, the run's
    `senselab:Reuse` activities must number `reuses`, the Reuse its resumes counted. Executions are never counted
    against a key; a `senselab:LoopEnd` is neither. The order of the reads within one port is not checked: two records'
    producers swapped in one gather are not found.

    Args:
        run_dir: The run directory.
        committed: The key digests to account for; by default `committed_keys(run_dir)`.
        reuses: The number of Reuse activities the run's resumes reported, or None to leave the count unchecked.

    Raises:
        RunFileUnreadable: its `plan.json` is not a plan.
    """
    wanted = committed_keys(run_dir) if committed is None else set(committed)
    problems: list[str] = []
    documents = ProvStore.read_documents(run_dir) if (run_dir / PROV_DIR).is_dir() else {}
    found = ProvStore.from_documents(documents).activities() if documents else []
    executions = [a for a in found if not {"senselab:Reuse", "senselab:LoopEnd"} & set(a.types())]
    reused = [a for a in found if "senselab:Reuse" in a.types()]
    served = {activity_key(a) for a in reused}
    problems += [
        f"key {k[:12]} has no execution and no Reuse"
        for k in sorted(wanted - {activity_key(a) for a in executions} - served)
    ]
    held = {(_entry(a), str(kprov.literal_value(a.node()[LINEAGE_ATTRIBUTE]))) for a in (*executions, *reused)}
    stored = {entry for entry, _ in held}
    problems += [
        f"key {activity_key(a)[:12]} read entry {e.checksum}/{e.fingerprint}, which has no execution and no Reuse"
        + (f" of lineage {lineage[:12]}" if e in stored else "")
        for a in (*executions, *reused)
        for e, lineage in _read(a)
        if (e, lineage) not in held and e not in external_reads(a.node())
    ]
    problems += _misnamed(run_dir)
    jobs = _jobs_per_item(run_dir)
    for name, data in documents.items():
        for (key, node), n in sorted(Counter(_reuse_items(data)).items()):
            if n > max(jobs[(key, node)], 1):
                problems.append(
                    f"writer {name[:8]} records {n} Reuse of key {key[:12]} at node {node!r}, jobs: {jobs[(key, node)]}"
                )
    if reuses is not None and len(reused) != reuses:
        problems.append(f"{len(reused)} Reuse activities, the resume reported {reuses}")
    return ProvenanceReport(len(wanted), len(executions), len(reused), tuple(problems))
