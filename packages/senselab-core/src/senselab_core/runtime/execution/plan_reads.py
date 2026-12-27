"""What a placed plan says of itself before it runs: its nodes' units and lengths, and what the store would serve."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import attrs

from senselab_core.kernel.identity import InputIdentity
from senselab_core.runtime.calibration import Estimate, LengthProfile
from senselab_core.runtime.call import RunConfig, env_license, input_binding, input_decoder, packaged
from senselab_core.runtime.envs import EnvHandle
from senselab_core.runtime.execution.batching import BucketGrid, bucket_edges, keyed_formation
from senselab_core.runtime.execution.fragments import (
    job_units,
    node_call,
    node_jobs,
    placement_of_record,
)
from senselab_core.runtime.execution.job import Job, held_decoder, job_context, job_decoder
from senselab_core.runtime.execution.lineage import read_records
from senselab_core.runtime.execution.run import SourcesUnrecorded, port_types, recorded_sources
from senselab_core.runtime.execution.workers import service_of
from senselab_core.runtime.keys import Placement, request_components
from senselab_core.runtime.measures import MeasureUnit
from senselab_core.runtime.planner import Plan
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.runtime.units import UnitResolver, Unresolved

PLANNED = "plan"
"""The attempt a plan-time lookup's carry names: no run has submitted its jobs."""


def carried_tasks(  # noqa: PLR0913 - the jobs and their tasks, the env, and what a lookup reads
    jobs: Sequence[Job],
    tasks: Sequence[Any],
    placement: Placement,
    env: EnvHandle,
    *,
    profile: ExecutionProfile,
    run: RunConfig,
    grid: BucketGrid,
    roots: tuple[Path, Path],
) -> list[Any]:
    """Return each job's compiled node task carrying what a lookup of it reads (`JobCarry`), in its plan-time context.

    `roots` are the store and work roots the carry names.
    """
    from senselab_core.runtime.execution.nodes import checksum_of  # noqa: PLC0415 - needs pydra
    from senselab_core.runtime.execution.portable import JobCarry  # noqa: PLC0415 - needs pydra

    backend = placement.backend
    expected = service_of(backend, jobs[0].call.model) if jobs else None
    code = env_license(backend)
    carried = []
    for job, task in zip(jobs, tasks, strict=True):
        picked, _ = keyed_formation(job, backend, grid)
        keyed = replace(placement, **request_components(backend, job.call.task, picked))
        decoder = job_decoder(job)
        carry = JobCarry(
            job=replace(job, values={}),
            key_digest=checksum_of(task),
            placement=keyed,
            env=env,
            expected=expected,
            profile=profile,
            code_license=code,
            context=job_context(keyed, env, expected, profile, job.call.model, decoder, code),
            run=run,
            attempt=PLANNED,
            reads=read_records(job, (), run.identity_policy),
            decoder=decoder,
            store=roots[0],
            work=roots[1],
            lookup=True,
        )
        carried.append(attrs.evolve(task, carried=carry))
    return carried


def plan_decoder(placed: Plan, node: str) -> str | None | Unresolved:
    """Return the decoder `node`'s file-backed inputs are read by, from the plan's recorded sources; no file is read.

    A path source of a port with a reader is read by that reader's decoder, a JSON value by none, and a
    `{"memory": ...}` source is as the value `placed.live` holds. A node fed by both kinds has two units; one fed by a
    value this process does not hold, or with no recorded sources, has an unknown decoder.
    """
    types = port_types(placed)
    try:
        rows, shared = recorded_sources(placed)
    except SourcesUnrecorded as err:
        return Unresolved(str(err))
    fed = {
        e.source.split(".", 1)[1]
        for e in placed.graph.edges
        if e.target.split(".", 1)[0] == node and e.source.startswith("input.")
    }
    found: set[str | None] = set()
    for port in fed:
        for row in rows:
            source = row[port] if port in row else shared.get(port)
            if isinstance(source, Mapping) and set(source) == {"memory"}:
                if source["memory"] not in placed.live:
                    return Unresolved("its inputs are held in memory by the process that planned the run")
                found.add(held_decoder([placed.live[source["memory"]]]))
            elif isinstance(source, str) and input_binding(types[port]) == "path":
                found.add(input_decoder(types[port]))
            else:
                found.add(None)
    if len(found) > 1:
        return Unresolved("its jobs read both files and in-memory inputs, which are two units")
    return next(iter(found), None)


def unit_of_node(placed: Plan, resolver: UnitResolver) -> Callable[[str], MeasureUnit | Unresolved]:
    """Return what resolves each node of `placed` to its unit: its call, placement and the decoder its sources give."""
    registry = packaged().registry

    def of(node: str) -> MeasureUnit | Unresolved:
        call = node_call(placed, node, registry)
        placement = placement_of_record(placed.placement.nodes[node], call.task, registry)
        decoder = plan_decoder(placed, node)
        return decoder if isinstance(decoder, Unresolved) else resolver.unit(call, placement, decoder)

    return of


def node_work(
    placed: Plan, node: str, values: Mapping[InputIdentity, object] | None, estimate: Estimate
) -> LengthProfile | None:
    """Return the input units of `node`'s jobs in the unit of `estimate`; None when they are not known at plan time."""
    jobs = None if values is None else node_jobs(placed, node, values)
    return None if jobs is None else LengthProfile(units=tuple(job_units(j, estimate.unit_kind) for j in jobs))


def node_edges(placed: Plan, node: str, estimate: Estimate) -> tuple[float, ...]:
    """Return the bucket edges, in the units of `estimate`, `node`'s jobs are cut on; none unless bucketed."""
    registry = packaged().registry
    call = node_call(placed, node, registry)
    backend = placement_of_record(placed.placement.nodes[node], call.task, registry).backend
    return bucket_edges(backend, call.task, estimate.unit_kind)
