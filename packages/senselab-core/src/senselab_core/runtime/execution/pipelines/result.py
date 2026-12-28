"""What a call of a pipeline gives: its outputs, each with the step that made it."""

from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path

from senselab_core.kernel.absent import Absent
from senselab_core.kernel.graph import split
from senselab_core.kernel.identity import ExecutionContext, InputIdentity, ReusePolicy
from senselab_core.runtime.call import Result, packaged
from senselab_core.runtime.execution.ancestry import Lineage
from senselab_core.runtime.execution.calls import CallFailed
from senselab_core.runtime.execution.executor import EntryAddress, FaultRecord, LanguageNote
from senselab_core.runtime.execution.fragments import node_call, placement_of_record
from senselab_core.runtime.execution.lineage import given_records
from senselab_core.runtime.execution.nodes import plan_config
from senselab_core.runtime.execution.outputs import read_port
from senselab_core.runtime.execution.results import NotRun, Output, ResultSet
from senselab_core.runtime.keys import Placement
from senselab_core.runtime.planner import Plan


@dataclass(frozen=True)
class Origin:
    """Where an output of a pipeline is from: the step, and what the `Result` of a tool's call says of its job."""

    step: str
    output_identity: str
    entry: EntryAddress
    context: ExecutionContext
    placement: Placement
    reused: ReusePolicy | None
    lineage_digest: str
    language: LanguageNote | None


class PipelineResult(Result):
    """The `Result` of a pipeline's call: its `outputs` by name, and in `origins` the step that gave each.

    An output that is absent has no origin; `lineage` says what made it absent. `entry`, `context`, `placement`, and
    the others that a `Result` has once are those of the one step that gave every output. When several steps did,
    reading them raises a `LookupError`, and `origins[<output>]` has them. `given` is what the pipeline was given.
    """

    origins: dict[str, Origin]
    _results: ResultSet

    def __init__(self, **held: object) -> None:
        """Hold `outputs`, `origins`, `given`, `store`, and the `_results` they were read from."""
        self.__dict__.update(held)

    @classmethod
    def reserved(cls) -> frozenset[str]:
        """Return the names a pipeline's output cannot have, since a result has them itself."""
        return frozenset(dir(cls)) | frozenset(cls.__dataclass_fields__) | {"origins"}

    def __repr__(self) -> str:
        """Return the outputs and the step that gave each."""
        return f"PipelineResult(outputs={self.outputs!r}, steps={ {n: o.step for n, o in self.origins.items()} })"

    def __eq__(self, other: object) -> bool:
        """Return whether `other` has equal outputs from the same steps."""
        return isinstance(other, PipelineResult) and (self.outputs, self.origins) == (other.outputs, other.origins)

    __hash__ = None  # type: ignore[assignment]

    def lineage(self, output: str | None = None) -> Lineage:
        """Return what made `output`, back to what the pipeline was given; print it to read.

        `output` can be left out for a pipeline with one output. It is read from the run's folder and its store.

        Raises:
            LookupError: there are several outputs and none is named, or none has the name.
            FileNotFoundError: the run or the store is gone.
        """
        if output is None:
            if len(self.outputs) > 1:
                raise LookupError(f"name the output: lineage({min(self.outputs)!r}); there are {sorted(self.outputs)}")
            [output] = self.outputs
        [(record, _)] = self._results
        return self._results.lineage(output, None if output in self._results.shared else record.id)


def _single(name: str) -> property:
    """Return the property that is `name` of the one step that gave every output."""

    def read(self: PipelineResult) -> object:
        found = {o.step: getattr(o, name) for o in self.origins.values()}
        if len(found) == 1:
            return next(iter(found.values()))
        said = f"from the steps {sorted(found)}" if found else "all absent"
        raise LookupError(f"the outputs are {said}; read origins[<output>].{name}")

    return property(read, doc=f"`Origin.{name}` of the one step that gave every output.")


for _name in (f.name for f in fields(Origin) if f.name != "step"):
    setattr(PipelineResult, _name, _single(_name))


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


def pipeline_result(placed: Plan, results: ResultSet, values: Mapping[InputIdentity, object]) -> PipelineResult:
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
    return PipelineResult(
        outputs={name: _value(placed, name, found[name].outputs[name]) for name in names},
        origins={name: _origin(placed, results, name, found[name]) for name in names if name in found[name].entries},
        given=given_records(asked, plan_config(placed).identity_policy),
        store=Path(run.store().path),
        _results=results,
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
    )
