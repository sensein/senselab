"""One task call, run as a one-node plan on a warm pool: `call`."""

from pathlib import Path
from typing import Any

from senselab_core.kernel.declare import TaskSpec
from senselab_core.runtime.call import Result, RunConfig, TaskCall, bind_input, naming, packaged, refuse_absent
from senselab_core.runtime.execution.ancestry import GivenToCall
from senselab_core.runtime.execution.executor import FaultRecord, Stored
from senselab_core.runtime.execution.fragments import check_version, fragment_jobs, node_fragment
from senselab_core.runtime.execution.handed_on import came_from, give_out
from senselab_core.runtime.execution.lineage import read_records
from senselab_core.runtime.execution.outputs import InputClocks, job_clocks, served
from senselab_core.runtime.execution.results import NotRun, Output
from senselab_core.runtime.execution.run import start
from senselab_core.runtime.execution.stored_inputs import StoredInputs, reading_stored
from senselab_core.runtime.planner import plan
from senselab_core.runtime.profiles import ExecutionProfile


class CallFailed(RuntimeError):
    """The backend failed the call's item; `failure` is its record, with its fault class."""

    def __init__(self, failure: FaultRecord) -> None:
        """Hold the failure and name it in the message."""
        super().__init__(f"{failure.type} ({failure.fault}): {failure.message}")
        self.failure = failure


def _checked(task: TaskCall) -> TaskSpec:
    spec = packaged().registry.spec(task.task)
    check_version(spec, task.task_version)
    if set(task.inputs) != set(spec.inputs):
        raise ValueError(f"{task.task!r} takes inputs {sorted(spec.inputs)}; the call gives {sorted(task.inputs)}")
    return spec


def call(
    task: TaskCall,
    *,
    config: RunConfig | None = None,
    profile: ExecutionProfile | None = None,
    session: Any = None,  # noqa: ANN401 - a PoolSession
    store: Path | None = None,
) -> Result:
    """Run `task`: plan it as one node under `profile` and `config`, run it on a warm pool and return its result.

    Each input is bound once (`bind_input`) and its constraints checked. `session` is a `PoolSession` its caller owns,
    whose workers and models stay resident; with none, the process's default session (`default_session`), so one call
    after another loads its model once. An input that an earlier call gave is read from the store, and the result's
    lineage goes on behind it (`handed_on.came_from`). `store`, with no session, is the root of the result store, which
    holds the run directory too, by default the cache's. The result's outputs are decoded and served on the inputs'
    clocks.

    Raises:
        UnknownTask, InconsistentInputs: the task is not declared; the inputs contradict a constraint it declares.
        RetiredTask: the task name is retired; names its replacement.
        AmbiguousClock: two recording inputs of one content carry different anchors.
        InconsistentInputs: inputs the task declares agree in clock are on different clocks.
        UnlistedSource, NoBackend, NoDevice, BackendParamsMismatch, UnsupportedParams, LicenseRefused,
            LicenseConflict, MissingProfileSlice, ModelResolutionError: as `plan`.
        ValueError: the call names another task version or other inputs than the task's, or gives an input that is
            not what its port takes (`InputMismatch`).
        CallFailed: the backend failed the item, or a hold or cancellation kept it from running.
    """
    spec = _checked(task)
    with naming(f"task {spec.name!r}"):
        bound = {port: bind_input(port, spec.inputs[port], value)[:2] for port, value in task.inputs.items()}
        values = {port: value for port, (_, value) in bound.items()}
        refuse_absent(values, spec.accepting)
    spec.check_inputs(values)
    job_clocks(spec, {p: InputClocks.of_port(v) for p, v in values.items()})
    bound_call = TaskCall(
        task=task.task,
        task_version=task.task_version,
        inputs=values,
        params=task.params,
        model=task.model,
        backend_params=task.backend_params,
    )
    run_config = config or RunConfig()
    execution = profile or ExecutionProfile.load()
    placed = plan(bound_call, config=run_config, execution=execution, session=session, store=store)
    stored, policy = StoredInputs(placed.store, run_config.identity_policy), run_config.identity_policy
    earlier = {
        port: known
        for port, value in task.inputs.items()
        if (known := came_from(value, bound[port][0], spec.inputs[port], stored, policy)) is not None
    }
    placed = reading_stored(placed, {port: read for port, (read, _) in earlier.items()})
    held: dict[str, object] = {bound[port][0]: read for port, (read, _) in earlier.items()}
    held |= dict(given for port, given in bound.items() if port not in earlier)
    run = start(placed, session, values=held)
    run.wait()
    [(_, gave)] = list(run.results())
    if isinstance(gave, FaultRecord):
        raise CallFailed(gave)
    if isinstance(gave, NotRun):
        raise CallFailed(FaultRecord.gap_of("NotRun", f"the call was {gave.kind}"))
    assert isinstance(gave, Output)
    [job], placement = fragment_jobs(node_fragment(placed), placed, held)
    entry, identity = next(iter(gave.entries.values())), next(iter(gave.identities.values()))
    found = run.entry(entry, identity)
    if found is None:
        raise CallFailed(FaultRecord.gap_of("MissingOutput", f"the result of {task.task!r} is not in the store"))
    [event] = [e for e in run.events() if e.entry == entry and e.kind in ("finished", "cache_hit")][-1:]
    outputs = served(spec, found.outputs, event.port_frames, event.element_frames)
    given = GivenToCall(read_records(job, (), policy), {port: step for port, (_, step) in earlier.items()})
    give_out(outputs, Stored(entry, identity, found.lineage), given, event.port_frames, event.element_frames)
    reused = run.reused(entry.checksum)
    return Result(
        outputs=outputs,
        output_identity=identity,
        entry=entry,
        context=found.context,
        placement=placement,
        reused=reused,
        store=Path(run.store().path),
        lineage_digest=found.lineage,
        given=given,
        language=event.language,
    )
