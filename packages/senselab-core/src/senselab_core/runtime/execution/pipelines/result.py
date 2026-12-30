"""What a call of a pipeline gives: its outputs, each with the step that made it."""

from collections.abc import Mapping
from dataclasses import replace
from functools import partial
from pathlib import Path

from senselab_core.kernel.absent import Absent
from senselab_core.kernel.graph import split
from senselab_core.kernel.identity import InputIdentity
from senselab_core.runtime.call import Origin, Result, packaged
from senselab_core.runtime.execution.ancestry import GIVEN_TO_CALL, NOT_KNOWN, GivenToCall, Lineage, SourceNode
from senselab_core.runtime.execution.calls import CallFailed
from senselab_core.runtime.execution.executor import FaultRecord
from senselab_core.runtime.execution.fragments import node_call, placement_of_record
from senselab_core.runtime.execution.lineage import given_records
from senselab_core.runtime.execution.nodes import plan_config
from senselab_core.runtime.execution.outputs import read_port
from senselab_core.runtime.execution.results import NotRun, Output, ResultSet
from senselab_core.runtime.execution.run_lineage import input_name
from senselab_core.runtime.planner import Plan


def _lineage(results: ResultSet, record: str, inputs: tuple[str, ...], result: Result, output: str) -> Lineage:  # noqa: ARG001
    """Return what made `output` of `record`, the one of `results`, its `inputs` named as a tool's call names them."""
    found = results.lineage(output, None if output in results.shared else record)
    named = {p: f"{GIVEN_TO_CALL} as {p!r}" if len(inputs) > 1 else GIVEN_TO_CALL for p in inputs}
    names = {input_name(p, record): NOT_KNOWN.replace(GIVEN_TO_CALL, said) for p, said in named.items()}
    nodes = (replace(n, name=names.get(n.name or "", n.name)) if isinstance(n, SourceNode) else n for n in found.nodes)
    return Lineage(tuple(nodes))


def _failed(results: ResultSet, given: FaultRecord | NotRun) -> CallFailed:
    """Return the error of a call that failed, the failed step's name before what it said."""
    fault = given.because if isinstance(given, NotRun) else given
    if fault is None:
        assert isinstance(given, NotRun)
        return CallFailed(FaultRecord.gap_of("NotRun", f"the call was {given.kind}"))
    assert results.run is not None
    step = next((e.node for e in results.run.events() if e.kind == "failed" and e.failure == fault), None)
    named = CallFailed(fault)
    if step is not None:
        named.args = (f"{step}: {named}",)
    return named


def pipeline_result(placed: Plan, results: ResultSet, values: Mapping[InputIdentity, object]) -> Result:
    """Return what `placed`, run on one record, gave; `values` are its inputs by identity (`run.bind_sources`).

    Raises:
        CallFailed: a step failed, or did not run; the message names it.
    """
    [(_, record)] = list(results)
    found: dict[str, Output] = {}
    for given in (record, *results.shared.values()):
        if not isinstance(given, Output):
            raise _failed(results, given)
        found |= dict.fromkeys(given.outputs, given)
    names, run = list(placed.logical.graph.outputs), results.run
    assert run is not None
    [row] = placed.manifest.rows
    asked = {p: (i, values[i]) for p, i in row.inputs.items() if p not in placed.sources.get("shared", {})}
    return Result(
        outputs={name: _value(placed, name, found[name].outputs[name]) for name in names},
        origins={name: _origin(placed, results, name, found[name]) for name in names if name in found[name].entries},
        given=GivenToCall(given_records(asked, plan_config(placed).identity_policy)),
        store=Path(run.store().path),
        _lineage=partial(_lineage, results, row.id, tuple(row.inputs)),
        reply_notes=tuple(results.reply_notes),
        language_notes=tuple(results.language_notes),
        not_given=next(iter(found.values())).not_given,
    )


def _value(placed: Plan, name: str, form: object) -> object:
    """Return output `name` of the pipeline, read from its stored form."""
    if isinstance(form, Absent):
        return form
    step, port = split(placed.graph.outputs[name])
    spec = packaged().registry.spec(next(n.task for n in placed.graph.nodes if n.id == step))
    return read_port(spec.name, port, spec.outputs[port], form)


def _origin(placed: Plan, results: ResultSet, name: str, given: Output) -> Origin:
    """Return where output `name`, which `given` holds, is from."""
    step, entry, identity = split(placed.graph.outputs[name])[0], given.entries[name], given.identities[name]
    run, registry = results.run, packaged().registry
    assert run is not None
    held = run.entry(entry, identity)
    if held is None:
        raise CallFailed(FaultRecord.gap_of("MissingOutput", f"the result of step {step!r} is not in the store"))
    ended = [e for e in run.events() if e.entry == entry and e.node == step and e.kind in ("finished", "cache_hit")]
    return Origin(
        step=step,
        output_identity=identity,
        entry=entry,
        context=held.context,
        placement=placement_of_record(placed.placement.nodes[step], node_call(placed, step, registry), registry),
        reused=run.reused(entry.checksum),
        lineage_digest=held.lineage,
        language=ended[-1].language,
        reply_notes=tuple(n for n in results.reply_notes if n.step == step),
    )
