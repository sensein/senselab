"""What a job records: its execution activity and agent, and the verify settings every activity carries."""

import logging
from collections.abc import Collection, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path

from senselab_core.kernel import prov as kprov
from senselab_core.kernel.dataset import IgnoredReason
from senselab_core.kernel.identity import (
    ExecutionContext,
    IdentityPolicy,
    InputIdentity,
    ModelIdentity,
    OutputIdentity,
    policy_slice,
)
from senselab_core.runtime.call import RunConfig
from senselab_core.runtime.equivalence import SAMPLING
from senselab_core.runtime.execution.events import LoopEnd
from senselab_core.runtime.execution.executor import JobRef
from senselab_core.runtime.provenance import ProvStore
from senselab_core.runtime.store import agent_record, context_record
from senselab_core.runtime.vocabulary import core_vocabulary

logger = logging.getLogger("senselab")


def add_plan_entity(provenance: ProvStore, plan_hash: str) -> None:
    """Add the `senselab:Plan` entity `plan:<plan_hash>` that the activities of the plan's jobs name."""
    provenance.add(kprov.plan(plan_hash, core_vocabulary()))


ELEMENT_ATTRIBUTE = "senselab:element"
"""The attribute of an activity holding the element of the node its job ran for, a list of indices."""


def plan_link(agent: kprov.Record, job: JobRef) -> kprov.Association:
    """Return the association of `job`'s activity with `agent`: its role the job's node, its plan `plan:<hash>`."""
    return kprov.Association(agent.id, node_id=job.node, plan=f"plan:{job.plan_hash}")


def record_loop_end(job: JobRef, end: LoopEnd, run_dir: Path) -> None:
    """Write to `run_dir`'s provenance the `senselab:LoopEnd` activity of loop element `job`: its rounds and stop."""
    now = datetime.now(timezone.utc)
    activity = kprov.activity(
        core_vocabulary(),
        types=["senselab:LoopEnd"],
        attributes={
            ELEMENT_ATTRIBUTE: list(job.element),
            "senselab:rounds": end.rounds,
            "senselab:stopped": end.stopped,
        },
        associations=[kprov.Association(None, node_id=job.node, plan=f"plan:{job.plan_hash}")],
        started=now,
        ended=now,
    )
    provenance = ProvStore()
    provenance.add(kprov.plan(job.plan_hash, core_vocabulary()), activity)
    provenance.write(run_dir)


def record_ignored(plan_hash: str, ignored: Mapping[IgnoredReason, Sequence[str]], run_dir: Path) -> None:
    """Write to `run_dir`'s provenance a `senselab:IgnoredInputs` activity: the `ignored` paths, by reason, of a plan.

    Nothing is written when there are none.
    """
    if not ignored:
        return
    now = datetime.now(timezone.utc)
    activity = kprov.activity(
        core_vocabulary(),
        types=["senselab:IgnoredInputs"],
        attributes={"senselab:ignored": {reason: list(paths) for reason, paths in ignored.items()}},
        associations=[kprov.Association(None, plan=f"plan:{plan_hash}")],
        started=now,
        ended=now,
    )
    provenance = ProvStore()
    provenance.add(kprov.plan(plan_hash, core_vocabulary()), activity)
    provenance.write(run_dir)


POLICY_ATTRIBUTE = "senselab:identityPolicy"
"""The attribute of every execution and reuse naming the identity policy in force (`policy_record`)."""
CHECKSUM_ATTRIBUTE = "senselab:checksum"
"""The attribute of every execution and reuse naming the checksum of the job's record, its entry's key."""
CALL_ATTRIBUTE = "senselab:call"
"""The attribute of every execution and reuse holding the job's call identity, as its record's `call` digests it."""
INPUTS_ATTRIBUTE = "senselab:inputs"
"""The attribute of every execution and reuse holding each port's reference, as its record's inputs digest them."""


def policy_record(policy: IdentityPolicy, backend: str, types: Collection[str]) -> dict[str, object]:
    """Return how a record of a job of `backend` names `policy`: name, digest, `types`, `slice` and `environment` mode.

    `types` are the tags of the kernel types the job uses, those `policy` hashes exact too, and `slice` is the digest of
    the hashers it gives them (`slice_of`): two policies of one `slice` give every value of the job one identity.
    `environment` is the policy's environment mode for `backend`.
    """
    return {
        "name": policy.name,
        "digest": policy.digest(),
        "types": sorted(types),
        "slice": slice_of(policy, types),
        "environment": policy.environment_mode(backend),
    }


def slice_of(policy: IdentityPolicy, types: Collection[str]) -> str:
    """Return the digest of the hashers `policy` gives the kernel types `types`, by tag (`policy_slice`)."""
    return policy_slice({t: h for t, h in policy.types.items() if t in types})


def verify_attributes(run: RunConfig) -> dict[str, object]:
    """Return the verify settings every activity records: the fraction, how hits are sampled, the thresholds."""
    return {
        "senselab:verifyFraction": float(run.verify),
        "senselab:verifySampling": SAMPLING,
        "senselab:verifyThresholds": run.thresholds.canonical_digest(),
    }


def execution_records(  # noqa: PLR0913 - one execution's records
    checksum: str,
    model: ModelIdentity | None,
    context: ExecutionContext,
    profile_digest: str,
    used: Sequence[tuple[str, InputIdentity]],
    output: OutputIdentity,
    started: datetime,
    attributes: Mapping[str, object],
    job: JobRef,
) -> tuple[kprov.Record, kprov.Record]:
    """Return the execution's agent and its activity, which used each `(port, entity)` and generated the output.

    `attributes` are recorded on the activity beside the job's `checksum` and element, the context and the execution
    profile's digest; `model` is the job's model identity, which its agent records. The activity's association
    names `job`'s node and its plan (`plan_link`).
    """
    agent = agent_record(model, context)
    activity = kprov.activity(
        core_vocabulary(),
        attributes={
            **attributes,
            CHECKSUM_ATTRIBUTE: checksum,
            ELEMENT_ATTRIBUTE: list(job.element),
            "senselab:context": context_record(context),
            "senselab:executionProfile": profile_digest,
        },
        used=[kprov.Usage(identity, port=port) for port, identity in used],
        generated=[kprov.Generation(output)],
        associations=[plan_link(agent, job)],
        started=started,
        ended=datetime.now(timezone.utc),
    )
    return agent, activity
