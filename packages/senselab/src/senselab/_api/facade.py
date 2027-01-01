"""The facade over the runtime: `plan`, `fetch`, `run`, `resume`, `use`, `Dataset` and a configured task's `.map`."""

import contextvars
import logging
import pkgutil
import warnings
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from types import TracebackType
from typing import Any, TypedDict, Unpack

from senselab_core.kernel._base import thawed
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.dataset import Dataset as DatasetProtocol
from senselab_core.kernel.dataset import StoredInput
from senselab_core.kernel.dataset_profile import DatasetProfile
from senselab_core.kernel.graph import Graph, branches, walk
from senselab_core.kernel.pipeline import Pipeline, PipelineError
from senselab_core.runtime.call import (
    ITEM_ID,
    InputMismatch,
    InputUnreadable,
    Result,
    RunConfig,
    TaskCall,
    naming,
)
from senselab_core.runtime.compare import RunConfigFile
from senselab_core.runtime.datasets import from_frame, from_hf, from_mapping, from_records
from senselab_core.runtime.downloads import Fetched, uses_of
from senselab_core.runtime.downloads import fetch as fetch_uses
from senselab_core.runtime.execution.calls import CallFailed
from senselab_core.runtime.execution.events import CHOSEN_STORE
from senselab_core.runtime.execution.executor import FaultRecord
from senselab_core.runtime.execution.pipelines import BUILD, pipeline_result
from senselab_core.runtime.execution.results import NotRun, ResultSet
from senselab_core.runtime.execution.run import Run, bind_sources, start
from senselab_core.runtime.explain import MISSING
from senselab_core.runtime.folder import Kind, file_dataset
from senselab_core.runtime.hardware import HardwareInfo
from senselab_core.runtime.layout import layout_dataset
from senselab_core.runtime.planner import Plan, one_node_graph
from senselab_core.runtime.planner import plan as plan_runtime
from senselab_core.runtime.planner import resume as resume_runtime
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.runtime.site_placement import PlacementHook

from senselab._api import doubtful_times, silenced, slow_tiles, voices_in_silence
from senselab._api.call import ApiError, ConfiguredTask, reraise
from senselab._api.languages import warn_of_run, warn_of_steps
from senselab._api.pipeline import Pipeline as FunctionPipeline
from senselab.unread import unread_windows

logger = logging.getLogger("senselab")

__all__ = [
    "Dataset",
    "PlanKwargs",
    "Session",
    "fetch",
    "map_over",
    "plan",
    "register_identity_policy",
    "resume",
    "run",
    "session",
    "unregister_identity_policy",
    "use",
]


@dataclass(frozen=True)
class Session:
    """The defaults of `plan` and `run`: the execution profile, the run config, the pool session and the result store.

    `pool` is a `PoolSession` its caller owns and closes, whose workers and models stay resident from one run to the
    next; with none, runs and calls use the process's default session, opened on first use and closed at exit.
    `store` is the root of the result store plans, runs and calls write and read. Without a pool it holds their run
    directories and work files too.
    """

    execution: ExecutionProfile | None = None
    config: RunConfig | None = None
    pool: Any = None
    store: Path | None = None


_SESSION: contextvars.ContextVar[Session] = contextvars.ContextVar("senselab_session", default=Session())


def session() -> Session:
    """Return the session defaults in force in this context."""
    return _SESSION.get()


PIPELINES = "pipelines"
"""The key of `RunConfig.settings` under which a packaged pipeline's settings are, by the pipeline's name."""


def pipeline_sections(config: RunConfig | None) -> dict[str, Any]:
    """Return the settings of each packaged pipeline in the run config `config`, by name; one that is None has none.

    Raises:
        PipelineError: `pipelines` is not a mapping, or a packaged pipeline's name is outside it.
    """
    settings = {} if config is None else thawed(config.settings)
    if misplaced := sorted(settings.keys() & _packaged_names()):
        name = misplaced[0]
        raise PipelineError(
            f"settings of the pipelines {misplaced} are outside {PIPELINES!r} in the run config: give them as "
            f'{{"{PIPELINES}": {{"{name}": {{...}}}}}}'
        )
    found = settings.get(PIPELINES) or {}
    if not isinstance(found, dict):
        raise PipelineError(f"{PIPELINES} of the run config is a mapping, not {type(found).__name__}")
    return {name: section for name, section in found.items() if section is not None}


def _check_built(target: Graph | TaskCall | ConfiguredTask | Pipeline, config: RunConfig | None) -> None:
    """Refuse a `target` that holds a pipeline built with other settings than `config` gives it, or an unknown one.

    It warns of settings for a name that no pipeline has.
    """
    sections = pipeline_sections(config)
    if not sections or not isinstance(target, (Graph, Pipeline)):
        return
    graph = target if isinstance(target, Graph) else target.graph(validate=False)
    graphs = [graph, *(inner for _, node in walk(graph) for inner in branches(node))]
    if any(g.built is None for g in graphs):
        raise PipelineError(
            f"the run config has settings of the pipelines {sorted(sections)}, and a graph that was read from a file "
            "or copied does not say what it was built with: give the pipeline itself"
        )
    built = [b for g in graphs if g.built is not None for b in (g.built, *g.built.inside)]
    for name, section in sections.items():
        if not isinstance(section, Mapping):
            raise PipelineError(f"{PIPELINES}.{name} of the run config is a mapping, not {type(section).__name__}")
        of_name = [b for b in built if b.name == name]
        if not all(b.agrees(section) for b in of_name):
            raise PipelineError(
                f"the pipeline {name} was built with other settings than {PIPELINES}.{name} of the run config, or "
                f"reads none: build a packaged one after sl.use, senselab.pipelines.{name}.build(), or by "
                "build(config), and give a function's by with_params"
            )
        if not of_name and name not in _packaged_names():
            warnings.warn(f"{PIPELINES}.{name} of the run config: no pipeline has this name", UserWarning, stacklevel=4)


def _packaged_names() -> set[str]:
    return {m.name for m in pkgutil.iter_modules([str(Path(__file__).parents[1] / PIPELINES)])}


_IDENTITY_POLICIES: dict[str, dict[str, Any]] = {}


def _with_policy(config: RunConfig, name: str) -> RunConfig:
    """Return `config` with its run config's `identity.policy` set to `name`, a registered policy's document added."""
    document = thawed(config.config.model_dump(mode="json"))
    identity = document["identity"]
    identity["policy"] = name
    if name in _IDENTITY_POLICIES:
        identity["policies"] = {**identity.get("policies", {}), name: _IDENTITY_POLICIES[name]}
    return replace(config, config=RunConfigFile.load(document))


def register_identity_policy(name: str, types: Mapping[str, Mapping[str, str]]) -> None:
    """Register identity policy `name`, which `use(identity_policy=name)` puts in the run config.

    `types` is a run config's `identity.policies` entry: kernel type `<name>@<major>` to `{canonical: exact |
    quantised}`. Registering the same document again is a no-op.

    Raises:
        ValueError: another document holds the name; the policy cannot be built (`IdentityPolicyError`).
    """
    document = thawed(types)
    if _IDENTITY_POLICIES.get(name, document) != document:
        raise ValueError(f"an identity policy named {name!r} is already registered, and differs")
    RunConfig(config=RunConfigFile.load({"identity": {"policy": name, "policies": {name: document}}}))
    _IDENTITY_POLICIES[name] = document


def unregister_identity_policy(name: str) -> None:
    """Remove the identity policy `register_identity_policy` registered as `name`.

    Raises:
        ValueError: no policy is registered under `name`.
    """
    if _IDENTITY_POLICIES.pop(name, None) is None:
        raise ValueError(f"no identity policy {name!r} is registered")


class use:  # noqa: N801 - a context manager used as a function
    """Set the session defaults for the context it is used in; as a `with` block, restore them on exit.

    `execution` is a profile or the name of a packaged one; a default not given keeps the one in force. `pool` is a
    `PoolSession`, whose store is the session's. A relative `store` is read in the present working directory.
    `identity_policy` names a packaged or registered (`register_identity_policy`) identity policy, set in the session's
    run config. The run config's settings under `pipelines` are those of the packaged pipelines built from now on.
    """

    def __init__(  # noqa: PLR0913 - one keyword per session default
        self,
        *,
        execution: ExecutionProfile | str | None = None,
        config: RunConfig | None = None,
        pool: Any = None,  # noqa: ANN401 - a PoolSession; pydra is imported only by a run
        store: Path | None = None,
        identity_policy: str | None = None,
    ) -> None:
        """Set the given defaults now.

        Raises:
            IdentityPolicyError: `identity_policy` names no packaged or registered policy.
            TypeError: `config` is not a `RunConfig`.
        """
        if config is not None and not isinstance(config, RunConfig):
            raise TypeError(f"config is a senselab.RunConfig, not {type(config).__name__}")
        current = session()
        profile = ExecutionProfile.load(execution) if isinstance(execution, str) else execution
        chosen = config if config is not None else current.config
        if identity_policy is not None:
            chosen = _with_policy(chosen if chosen is not None else RunConfig(), identity_policy)
        self.session = Session(
            execution=profile if profile is not None else current.execution,
            config=chosen,
            pool=pool if pool is not None else current.pool,
            store=Path(store).absolute() if store is not None else None if pool is not None else current.store,
        )
        self._token = _SESSION.set(self.session)
        held = self.session.pool
        self._store = CHOSEN_STORE.set(self.session.store if held is None else Path(held.store.path))

    def __enter__(self) -> Session:
        """Return the session in force."""
        return self.session

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None
    ) -> None:
        """Restore the defaults in force before `use`."""
        _SESSION.reset(self._token)
        CHOSEN_STORE.reset(self._store)


_NO_SOUND = {"no-audio": "it holds no sound"}
"""What a message says of a cause of an absent sound, where it is not the cause itself."""


def _sounds(videos: DatasetProtocol) -> dict[str, StoredInput | str]:
    """Return where `multimodal.demux` stored the sound of each record of `videos`, or why its file gave none.

    Raises:
        CallFailed: a record failed for a cause that is not its file's.
    """
    found: dict[str, StoredInput | str] = {}
    demux = TaskCall.model_validate({"task": "multimodal.demux", "inputs": {}})
    for record, sound in run(demux, videos).stored("audio").items():
        if isinstance(sound, FaultRecord) and sound.refusal:
            found[record] = sound.message
        elif isinstance(sound, FaultRecord):
            raise CallFailed(sound.model_copy(update={"message": f"{record}: {sound.message}"}))
        elif isinstance(sound, NotRun):
            raise CallFailed(sound.because or FaultRecord.gap_of("NotRun", f"{record}: the job was {sound.kind}"))
        else:
            found[record] = _NO_SOUND.get(sound.cause, sound.cause) if isinstance(sound, Absent) else sound
    return found


def files(where: str | Path | Iterable[str | Path], *, kind: Kind = "audio", demux: bool = False) -> DatasetProtocol:
    """Return the sound files, or with `kind="video"` the videos, of `where`, one record each.

    `where` is a folder, read at all levels, a pattern such as `"recordings/**/*.wav"`, or a list of files. A record's
    id is the file's path below the folder, the fixed part of the pattern or the folder the listed files share, with
    its suffix; so one more file of another folder in a list may change the ids of all. The one input of a record is
    named `kind`. A task or pipeline over the dataset binds it. In a pattern, `**` at the end takes all files below,
    case and accents must be as on the disk, and hidden names are never read, even when it names them.

    A file is taken for its content, not its suffix: sound is what soundfile opens (WAV, FLAC, MP3, OGG, AIFF), video
    a container that begins as one (MP4, MOV, Matroska, WebM, AVI, MPEG, WMV). A video may turn out to have no picture,
    as a sound recording in M4A has none.

    With `demux=True`, sound that soundfile does not open (M4A, AAC, MKA, WMA, AMR) is taken too, by the file's suffix.
    `multimodal.demux` takes it out in a run of its own, before this returns, with the session's settings and store,
    and the record names the stored sound; so run over the dataset with the same store. Called again, it decodes only
    new or changed files. Of several sound tracks the first is taken, and a picture is left out. To choose the track,
    or for an `.mp4` or `.webm` with sound alone, use `kind="video"` and `multimodal.demux`.

    Every other file is counted in `ignored`, and a message gives the counts, by suffix for those of sound and video:

    - `other-kind`: neither its content nor its suffix is of `kind`.
    - `unreadable`: it has a suffix of `kind` and cannot be opened as one, or holds no sound that can be taken out, or
      it cannot be read at all.
    - `sound-in-container`: sound as in M4A, and `demux` is not set.
    - `linked-folder`: a link to another folder, which is not entered.

    A plan refuses a dataset with files of the last three and names them; `allow_ignored=True` plans without them.
    Hidden files are neither read nor counted.

    Raises:
        NoRecordings: if no file is of `kind`.
        FileNotFoundError: if `where`, or a file of the list, is not there.
        ValueError: if `kind` is neither `"audio"` nor `"video"`, or is `"video"` with `demux=True`.
        CallFailed: if `multimodal.demux` failed for another cause than the file it read.
        NotOnThisComputer: if the run is offline and the environment of `multimodal.demux` is not built (`fetch`).
    """
    return file_dataset(where, kind=kind, demux=_sounds if demux else None)


class Dataset:
    """The dataset constructors: `files`, `layout`, `from_records`, `from_mapping`, `from_frame` and `from_hf`."""

    files = staticmethod(files)
    layout = staticmethod(layout_dataset)
    from_records = staticmethod(from_records)
    from_mapping = staticmethod(from_mapping)
    from_frame = staticmethod(from_frame)
    from_hf = staticmethod(from_hf)

    def __init__(self) -> None:
        """Refuse an instance: this is a namespace."""
        raise TypeError("Dataset is a namespace of constructors; call one of its constructors")


def _target(target: Graph | TaskCall | ConfiguredTask | Pipeline) -> Graph | TaskCall:
    if isinstance(target, Pipeline):
        return target.graph()
    return target._task_call() if isinstance(target, ConfiguredTask) else target  # noqa: SLF001


def _over_records(target: Pipeline) -> Graph:
    """Return the graph of `target` to run over records: once per record when one input, no list, must be given.

    Each record then gives that input and any that may be left out (`Graph.optional`). A graph with another input, or
    with one that is mapped or gathered already, is returned as it is.
    """
    graph = target.graph()
    required = graph.inputs.keys() - set(graph.optional)
    reads = [e for e in graph.edges if e.source.startswith("input.")]
    listed = any(kind.startswith("list[") for kind in graph.inputs.values())
    if len(required) != 1 or listed or any(e.kind not in ("plain", "collect") for e in reads):
        return graph
    edges = tuple(e.model_copy(update={"kind": "map"}) if e in reads else e for e in graph.edges)
    return Graph(
        inputs={name: f"list[{kind}]" for name, kind in graph.inputs.items()},
        input_absent=graph.input_absent,
        optional=graph.optional,
        nodes=graph.nodes,
        edges=edges,
        outputs=graph.outputs,
        built=graph.built,
    )


class PlanKwargs(TypedDict, total=False):
    """The keyword arguments of `plan` and `run` that `senselab_core.runtime.planner.plan` takes."""

    config: RunConfig | None
    dataset_profile: DatasetProfile | None
    execution: ExecutionProfile | None
    bind: Mapping[str, str] | None
    inputs: Mapping[str, object] | None
    hardware: HardwareInfo | None
    placement: Mapping[str, Any] | Path | str | None
    placement_hook: PlacementHook | str | None
    store: Path | None
    allow_ignored: bool


def plan(
    target: Graph | TaskCall | ConfiguredTask | Pipeline | FunctionPipeline,
    dataset: DatasetProtocol | None = None,
    **plan_kwargs: Unpack[PlanKwargs],
) -> Plan:
    """Return `target` over `dataset` planned under the session's execution profile and run config.

    `plan_kwargs` are those of `senselab_core.runtime.planner.plan` (`bind`, `inputs`, `execution`, `config`, ...) and
    override the session's. A configured task is planned as its call, over the dataset's records, and a pipeline as
    its checked graph, once per record when its one input is a single recording. A session's pool supplies the store
    and run root the plan's storage is checked on. It warns of the models and tools the run config's license policy
    refuses (`Plan.refusals`): running the plan raises `LicenseRefused`. When the plan will run offline, it also warns
    of the models and environments that are not on this computer (`Plan.missing_text`), which `fetch` gets.

    Raises:
        PipelineError: the run config gives a pipeline in `target` other settings than it was built with.
    """
    planned = plan_on(session(), target, dataset, **plan_kwargs)
    if planned.refusals:
        text = f"running this plan will be refused by its license policy:\n{planned.refusal_text}"
        warnings.warn(text, UserWarning, stacklevel=2)
    if lacking := planned.missing_text:
        text = f"this plan {MISSING}\n{lacking}"
        warnings.warn(text, UserWarning, stacklevel=2)
    return planned


def fetch(planned: Plan) -> Fetched:
    """Download the models and build the environments `planned` needs that are not on this computer, and say which.

    It uses the network also when the plan's execution profile is offline, so that a run needs none later. Models are
    downloaded at the commits the plan names. A second fetch of the same plan downloads nothing and asks no one.

    Raises:
        LicenseRefused: the plan's license policy refuses a model or tool; nothing is fetched.
        FetchFailed: some could not be fetched; the message names each, with the reason.
        Offline: `HF_HUB_OFFLINE` is set.
    """
    planned.refuse_unlicensed()
    profile = planned.execution if planned.execution is not None else ExecutionProfile.load()
    return fetch_uses(uses_of(planned), profile)


def plan_on(
    current: Session,
    target: Graph | TaskCall | ConfiguredTask | Pipeline | FunctionPipeline,
    dataset: DatasetProtocol | None = None,
    **plan_kwargs: Unpack[PlanKwargs],
) -> Plan:
    """Return `plan` with `current` as the session's defaults.

    Raises:
        PipelineError: the run config gives a pipeline in `target` other settings than it was built with.
    """
    plan_kwargs.setdefault("execution", current.execution)
    plan_kwargs.setdefault("config", current.config)
    plan_kwargs.setdefault("store", current.store)

    def planned(of: Graph | TaskCall) -> Plan:
        return plan_runtime(of, dataset, session=current.pool, **plan_kwargs)

    if isinstance(target, ConfiguredTask | FunctionPipeline) and dataset is None:
        raise ApiError("wrong_inputs", f"{target.name!r} runs over a dataset", "give one, such as `Dataset.files(...)`")
    if isinstance(target, FunctionPipeline):
        written = target.write()
        plan_kwargs["inputs"] = {**(plan_kwargs.get("inputs") or {}), **written.inputs}
        target = written.graph
    _check_built(target, plan_kwargs["config"])
    if isinstance(target, ConfiguredTask):
        return planned(one_node_graph(target._task_call(), target.registry))  # noqa: SLF001
    if isinstance(target, Pipeline) and dataset is not None:
        return planned(_over_records(target))
    return planned(_target(target))


def results_on(current: Session, planned: Plan) -> ResultSet:
    """Run `planned` on the pool of `current` and the store it was planned on, wait and return its results."""
    return _ended(planned.run(current.pool, store=planned.store))


def run_once(target: FunctionPipeline, inputs: Mapping[str, object]) -> Result:
    """Run `target` on one record that has `inputs`, on the session's pool, and return what it gave."""
    current = session()
    try:
        planned = plan_on(current, target, from_mapping({ITEM_ID: inputs}))
        values = bind_sources(planned)
    except (InputMismatch, InputUnreadable) as err:
        said = str(err).removeprefix(f"record {ITEM_ID!r}: ")
        raise type(err)(f"pipeline {target.name!r}: {said}") from err
    results = _ended(start(planned, current.pool, store=planned.store, values=values), warn_languages=False)
    if results.remark:  # a `Result` does not print it
        logger.warning(results.remark)
    return pipeline_result(planned, results, values)


def _ended(started: Run, *, warn_languages: bool = True) -> ResultSet:
    """Wait for `started` and return its results; log what was assumed and what may be missing or wrong.

    Those of a run that masks sound print how much was silenced. With `warn_languages` false, the language notes
    are said by step instead, as a call of a tool does.
    """
    started.wait()
    results = started.results()
    try:
        if warn_languages:
            warn_of_run(results)
        else:
            warn_of_steps(results.language_notes)
        slow_tiles.warn_of_run(started)
        doubtful_times.warn_of_run(results)
        silenced.say_of_run(results)
        voices_in_silence.warn_of_run(started)
        unread = len(unread_windows(results))
    except (OSError, ValueError, LookupError) as err:
        logger.warning(
            "what was assumed or silenced, doubtful times, voices in silence, tiles with few boxes, and answers not "
            "read were not counted: %s",
            err,
        )
        return results
    if unread:
        logger.warning(
            "%d %s an answer of the model that could not be read, so events in it may be missing; "
            "senselab.pipelines.localize_events.unread_windows(results) names each",
            unread,
            "window had" if unread == 1 else "windows had",
        )
    return results


def run(
    target: Graph | TaskCall | ConfiguredTask | Pipeline | FunctionPipeline,
    dataset: DatasetProtocol | None = None,
    **plan_kwargs: Unpack[PlanKwargs],
) -> ResultSet:
    """Plan `target` over `dataset` (`plan`), run it on the session's pool, wait and return its results.

    Raises:
        PipelineError: as `plan`.
        LicenseRefused: the run config's license policy refuses a model or tool, before anything runs.
        NotOnThisComputer: the run is offline and lacks a model or environment (`fetch`), before anything runs.
    """
    current = session()
    return results_on(current, plan_on(current, target, dataset, **plan_kwargs))


def resume(
    target: Plan | Run | str,
    *,
    placement: Mapping[str, Any] | Path | str | None = None,
    placement_hook: PlacementHook | str | None = None,
) -> ResultSet:
    """Resume a run by its plan hash (`senselab_core.runtime.planner.resume`), wait and return its results.

    The run is read from its directory: its plan, its input sources and its result store, so jobs the store serves
    are not recomputed. A run keeps the settings its pipelines were built with: those of the session's run config are
    not read. It is placed afresh under the session's execution profile and run on the session's pool and
    store. `placement` and `placement_hook` are as in `plan`: a run a site refused continues from the store with
    corrected values.

    Raises:
        NoRun, ValueError, InputChanged, InputsUnavailable: as `resume`; a run whose inputs were
            held in memory raises `InputsUnavailable`.
        QueueHeld: the pool held jobs of the run.
        AllocationTooShort: the Slurm job this process runs in has too little time left to start a worker. The time a
            worker's model server needs to start is not counted, so a large model may be cut off while it loads.
    """
    plan_hash = target if isinstance(target, str) else target.run_dir.name if isinstance(target, Run) else target.hash
    current = session()
    started = resume_runtime(
        plan_hash,
        execution=current.execution,
        store=current.store,
        session=current.pool,
        config=current.config,
        placement=placement,
        placement_hook=placement_hook,
    )
    return _ended(started)


def plan_map(
    current: Session,
    task: ConfiguredTask | FunctionPipeline,
    dataset: DatasetProtocol,
    bind: Mapping[str, str] | None,
) -> Plan:
    """Return the tool or pipeline `task` over every record of `dataset`, planned with `current`'s defaults.

    A port reads `bind[port]`, else the record input of its name; the one port with neither reads the records' single
    input when no other port reads it.
    """
    named = f"{'task' if isinstance(task, ConfiguredTask) else 'pipeline'} {task.name!r}"
    if not isinstance(getattr(dataset, "ignored", None), Mapping):
        raise ApiError(
            "wrong_input_type",
            f"{named}: .map takes a Dataset, got {type(dataset).__name__}",
            "build one with Dataset.from_mapping({'<record>': {'<input>': <value>}})",
        )
    target: ConfiguredTask | FunctionPipeline | Graph = task
    if isinstance(task, ConfiguredTask):
        target = one_node_graph(task._task_call(), task.registry, every_port=True)  # noqa: SLF001
    with naming(named):
        return plan_on(current, target, dataset, bind=dict(bind or {}))


def map_over(
    task: ConfiguredTask | FunctionPipeline, dataset: DatasetProtocol, bind: Mapping[str, str] | None
) -> ResultSet:
    """Run `task` on every record of `dataset`, its ports bound as in `plan_map`.

    Raises:
        ApiError: a pipeline is being written.
    """
    if BUILD.get() is not None:
        raise ApiError(
            "invalid_pipeline", f"{task.name}: .map runs over a dataset", "in a pipeline, call it on a value"
        )
    current = session()
    try:
        return results_on(current, plan_map(current, task, dataset, bind))
    except Exception as error:
        reraise(error)
