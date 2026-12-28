"""Function pipelines: `@sl.pipeline`, and a pipeline called on values like a tool."""

import inspect  # noqa: I001
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

from senselab_worker.faults import FaultClass

from senselab_core.kernel.absent import Absent
from senselab_core.kernel.graph import split
from senselab_core.kernel.pipeline import PipelineError
from senselab_core.runtime.call import Result, packaged
from senselab_core.runtime.datasets import from_mapping
from senselab_core.runtime.execution.executor import FaultRecord
from senselab_core.runtime.execution.fragments import node_call, placement_of_record
from senselab_core.runtime.execution.outputs import read_port
from senselab_core.runtime.execution.pipelines import BUILD, Pipeline as CorePipeline
from senselab_core.runtime.execution.pipelines.types import StepValueError
from senselab_core.runtime.execution.results import NotRun, Output, ResultSet
from senselab_core.runtime.planner import Plan, plan as plan_runtime

from senselab._api.call import ApiError
from senselab._api.facade import Session


def _api(error: Exception) -> ApiError:
    """Return the `ApiError` for a pipeline error raised while its function is written."""
    if isinstance(error, StepValueError):
        return ApiError(
            "step_value",
            str(error),
            "use route(...) to choose on a step's output, or each(...) to run a tool on each item of it",
        )
    if isinstance(error, PipelineError):
        return ApiError("invalid_pipeline", str(error), "see the message for the line to correct")
    return ApiError("invalid_pipeline", str(error), "see the message for the line to correct")


class Pipeline:
    """A pipeline written as a function: positional parameters are inputs, keyword-only ones settings.

    Called inside another pipeline, its steps become steps of that one; called on values, it runs like a tool
    and gives a `Result`. `set` gives the same pipeline with other settings.
    """

    def __init__(self, function: Callable[..., Any], settings: Mapping[str, Any] | None = None) -> None:
        """Hold `function` and its `settings`."""
        self._function = function
        self._settings = dict(settings or {})
        self._core = CorePipeline(function, settings=dict(self._settings))

    @property
    def name(self) -> str:
        """The function's name."""
        return self._function.__name__

    @property
    def inputs(self) -> dict[str, str]:
        """The port type of each input, from the function's annotations."""
        return self._core.inputs

    @property
    def defaults(self) -> dict[str, Any]:
        """Each setting with its value: the one given, else the function's default."""
        return self._core.defaults

    def set(self, **settings: Any) -> "Pipeline":  # noqa: ANN401 - settings by keyword
        """Return this pipeline with `settings` changed.

        Raises:
            ApiError: an unknown setting.
        """
        try:
            return Pipeline(self._function, dict(self._core.set(**settings).settings))
        except PipelineError as error:
            raise _api(error) from None

    def __call__(self, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - steps inside, a `Result` on values
        """Add the pipeline's steps to the one under construction, or run it on the given inputs."""
        try:
            bound = inspect.signature(self._function).bind(*args, **kwargs)
        except TypeError as error:
            raise ApiError(
                "wrong_inputs",
                f"{self.name}({error}); give the inputs {sorted(self._core.inputs)}",
                "give exactly the inputs; settings are keyword-only, by keyword or `set`",
            ) from None
        held = bound.arguments
        params = inspect.signature(self._function).parameters
        inputs = {n: v for n, v in held.items() if params[n].kind is not inspect.Parameter.KEYWORD_ONLY}
        given = {n: v for n, v in held.items() if params[n].kind is inspect.Parameter.KEYWORD_ONLY}
        core = self._core
        if given:
            try:
                core = self._core.set(**given)
            except PipelineError as error:
                raise _api(error) from None
        if BUILD.get() is not None:
            try:
                return core(**inputs)
            except (PipelineError, StepValueError) as error:
                raise _api(error) from None
        return self._run_values(core, inputs)

    def _plan(self, current: Session, dataset: Any, **plan_kwargs: Any) -> Plan:  # noqa: ANN401
        """Return this pipeline over `dataset` planned with `current` as the session's defaults."""
        plan_kwargs.setdefault("execution", current.execution)
        plan_kwargs.setdefault("config", current.config)
        plan_kwargs.setdefault("store", current.store)
        try:
            planned = plan_runtime(self._core.construct().graph(), dataset, **plan_kwargs)
        except (PipelineError, StepValueError) as error:
            raise _api(error) from None
        return replace(planned, builder=lambda placed, refs: self._core.construct(placed).task)

    def _run_values(self, core: CorePipeline, inputs: Mapping[str, Any]) -> Result:
        """Run `core` on `inputs`, one record, and return its outputs as a `Result`."""
        from senselab._api.facade import results_on, session  # noqa: PLC0415 - the facade imports this module

        current = session()
        planned = self._plan(current, from_mapping({"call": dict(inputs)}))
        results = results_on(current, planned)
        return _single_result(planned, results)


_FAULT_FIX = {
    FaultClass.CONTENT: "the backend rejected the input; correct or replace it",
    FaultClass.RESOURCE: "the call ran out of memory or time; give it a smaller input or more resources",
    FaultClass.INFRASTRUCTURE: "the backend failed for a reason of its own, not of the input; report it",
}


def _failed(planned: Plan, results: ResultSet, given: FaultRecord | NotRun) -> ApiError:
    """Return the error of a failed single call, with the failing step's name before it."""
    step = "pipeline"
    if results.run is not None:
        failed = [e.job for e in results.run.events() if e.kind == "failed" and e.job is not None]
        if failed:
            step = failed[-1].node.rsplit("__", 1)[-1]
    if isinstance(given, NotRun):
        return ApiError(
            "not_run", f"{step}: the call was {given.kind}", "see the message for the step that did not run"
        )
    return ApiError(
        f"{given.fault}_fault", f"{step}: {given.type} ({given.fault}): {given.message}", _FAULT_FIX[given.fault_class]
    )


def _single_result(planned: Plan, results: ResultSet) -> Result:
    """Return the one record's outputs of `results` as a `Result`, as a tool's call gives it."""
    [(record, given)] = list(results)  # noqa: F841 - one record by construction
    if isinstance(given, FaultRecord | NotRun):
        raise _failed(planned, results, given)
    assert isinstance(given, Output)
    run = results.run
    assert run is not None
    registry = packaged().registry
    outputs: dict[str, object] = {}
    for name, form in given.outputs.items():
        if isinstance(form, Absent):
            outputs[name] = form
            continue
        node, port = split(planned.graph.outputs[name])
        spec = registry.spec(next(n.task for n in planned.graph.nodes if n.id == node))
        outputs[name] = read_port(spec.name, port, spec.outputs[port], form)
    if given.entries:
        name, entry = next(iter(given.entries.items()))
        identity = given.identities[name]
    else:
        event = next((e for e in run.events() if e.kind in ("finished", "cache_hit") and e.entry is not None), None)
        assert event is not None and event.entry is not None and event.output is not None
        name, entry, identity = next(iter(given.outputs)), event.entry, event.output
    found = run.entry(entry, identity)
    if found is None:
        raise ApiError("missing_output", "the result of the pipeline is not in the store", "run the pipeline again")
    node = split(planned.graph.outputs[name])[0]
    placement = placement_of_record(placed_placement(planned, node), node_call(planned, node, registry), registry)
    events = [e for e in run.events() if e.entry == entry and e.kind in ("finished", "cache_hit")]
    return Result(
        outputs=outputs,
        output_identity=identity,
        entry=entry,
        context=found.context,
        placement=placement,
        reused=run.reused(entry.checksum),
        store=Path(run.store().path),
        lineage_digest=found.lineage,
        given=(),
        language=events[-1].language if events else None,
    )


def placed_placement(planned: Plan, node: str) -> Any:  # noqa: ANN401
    """Return the placement record of `node` in `planned`."""
    from senselab_core.kernel.rounds import round_of  # noqa: PLC0415

    return planned.placement.nodes[round_of(planned.graph, node)[0]]


def pipeline(function: Callable[..., Any]) -> Pipeline:
    """Decorate a function as a pipeline: positional parameters are inputs, keyword-only ones settings."""
    return Pipeline(function)
