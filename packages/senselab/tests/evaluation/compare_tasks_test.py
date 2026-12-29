"""`compare` with tools and metrics that run as tasks on the pool."""

import platform
import wave
from collections.abc import Iterator, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy
import pytest
from senselab._api.call import ApiError, ConfiguredTask
from senselab.evaluation import CompareSettings, Comparison, Resampling, Tool, check_robustness, compare
from senselab_core.kernel.declare import REGISTRY, BackendSpec, Env, Registry, TaskParams, TaskSpec
from senselab_core.kernel.results import Events, Intervals, Transcript, TranscriptNode
from senselab_core.runtime.call import Packaged, use_packaged
from senselab_core.runtime.catalogue import Catalogue
from senselab_core.runtime.envs import EnvHandle
from senselab_core.runtime.execution.executor import QueueHeld
from senselab_core.runtime.execution.run import start as start_run
from senselab_core.runtime.execution.warm import PoolSession
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.interpreter import source_tree_python
from senselab_core.testing.workers import mit_lock_records

import senselab as sl

pytestmark = pytest.mark.contract

TEXTS = {"r0": "red green blue pink", "r1": "oak elm", "r2": "salt rice"}
FEW = CompareSettings(intervals=Resampling(min_groups=2, min_differing=0, draws=50))


class NoParams(TaskParams):
    """No params."""


TALK, GPU_TALK, FAR_TALK, LISTEN, READ = (
    TaskSpec(
        name=name,
        version="1",
        kind="transform",
        inputs=inputs,
        outputs={"transcript": "Transcript"},
        params=NoParams,
    )
    for name, inputs in (
        ("comparison_test.talk", {"payload": "json"}),
        ("comparison_test.gpu_talk", {"payload": "json"}),
        ("comparison_test.far_talk", {"payload": "json"}),
        ("comparison_test.listen", {"series": "Sequenced"}),
        ("comparison_test.read", {"texts": "list[json]"}),
    )
)


def _backend(spec: TaskSpec, stack: str, device: str, worker: str, env: Env = Env.host()) -> BackendSpec:  # noqa: B008
    return BackendSpec(
        task=spec.name,
        name=f"talk-{device}-{stack}",
        version="1",
        stack=stack,
        env=env,
        devices=(device,),
        batch_invariant=True,
        worker=worker,
        load_stub={},
        requirements=("numpy",),
    )


METRICS = (
    *("metrics.wer", "metrics.mer", "metrics.wil", "metrics.wip", "metrics.cer", "metrics.der"),
    *("metrics.event_detection", "metrics.box_detection", "metrics.pose_similarity", "metrics.tracking"),
)
TOYS = Registry()
for _spec in (
    *(TALK, GPU_TALK, FAR_TALK, LISTEN, READ),
    *(REGISTRY.spec(name) for name in METRICS),
):
    TOYS.add_task(_spec)
for _backend_spec in (
    _backend(TALK, "one", "cpu", "talker_fixture"),
    _backend(TALK, "two", "cpu", "zwei_talker_fixture"),
    _backend(GPU_TALK, "one", "cuda", "talker_fixture"),
    _backend(FAR_TALK, "one", "cpu", "talker_fixture", Env.isolated("far")),
    _backend(LISTEN, "one", "cpu", "listener_fixture"),
    _backend(READ, "one", "cpu", "reader_fixture"),
    *(b for name in METRICS for b in REGISTRY.backends(name)),
):
    TOYS.add_backend(_backend_spec)


class Talk(ConfiguredTask):
    """`comparison_test.talk`."""

    name = TALK.name
    registry = TOYS

    def __init__(self) -> None:
        """Configure with nothing."""
        super().__init__(None, {}, None)


class GpuTalk(Talk):
    """`comparison_test.gpu_talk`, whose one backend needs a GPU."""

    name = GPU_TALK.name


class FarTalk(Talk):
    """`comparison_test.far_talk`, whose environment is not built."""

    name = FAR_TALK.name


class Listen(Talk):
    """`comparison_test.listen`."""

    name = LISTEN.name


class Read(Talk):
    """`comparison_test.read`, whose one input is a list."""

    name = READ.name


def _this_interpreter(backend: BackendSpec, profile: ExecutionProfile, device: str) -> EnvHandle:  # noqa: ARG001 - an EnvOpener
    return EnvHandle(source_tree_python(), platform.python_version(), "1" * 64, "2" * 64, None)


@pytest.fixture(autouse=True)
def toys(tmp_path: Path) -> Iterator[None]:
    """The executor reads the toy registry, opens envs as this interpreter, places on the CPU and stores afresh."""
    previous = use_packaged(Packaged(Catalogue(entries=()), _this_interpreter, TOYS, mit_lock_records))
    with sl.use(execution=ExecutionProfile.load("laptop", {"devices": ["cpu"]}), store=tmp_path / "store"):
        yield
    use_packaged(previous)


def _said(text: str) -> Transcript:
    return Transcript(segments=(TranscriptNode(text=text),))


def _words(reference: str, output: Transcript) -> float:
    return float(output.segments[0].text != reference)


def _recordings(**fields: Mapping[str, object]) -> Any:  # noqa: ANN401 - a Dataset
    return sl.Dataset.from_mapping({i: {"payload": {"text": t, **fields.get(i, {})}} for i, t in TEXTS.items()})


def test_a_task_a_function_and_given_outputs_are_scored_by_a_metric_task() -> None:
    """One tool of each kind is judged; a failed item keeps its fault, and text stands for a transcript."""
    result = compare(
        {
            "task": Talk(),
            "function": lambda payload: payload["text"].replace("red", "read"),
            "given": {i: _said(t) for i, t in TEXTS.items()},
        },
        _recordings(r1={"fail": True}),
        metric=sl.metrics.Wer(),
        references=TEXTS,
        settings=FEW,
    )
    assert {s.tool: (s.own.value, s.scored, s.failed) for s in result.scores} == {
        "task": (0, 2, 1),
        "function": (0.125, 3, 0),
        "given": (0, 3, 0),
    }
    [failed] = [i for i in result.items if i.outcome == "failed"]
    assert (failed.tool, failed.item) == ("task", "r1") and "asked to fail" in failed.message
    task, function, given = result.tools
    assert (task.kind, function.kind, given.kind) == ("task", "function", "outputs")
    assert task.what == "comparison_test.talk@1" and task.compute_s is not None and given.compute_s is None
    assert (task.computed, function.computed, given.computed) == (2, 3, 0)


@pytest.mark.parametrize(
    ("name", "expected", "said"),
    [
        ("wer", 1 / 5, "counted together"),
        ("mer", 1 / 5, "counted together"),
        ("cer", 1 / 8, "counted together"),
        ("wil", 1 / 2, "counts the same"),
        ("wip", 1 / 2, "counts the same"),
    ],
)
def test_the_page_of_an_error_rate_says_how_compare_makes_one_value_of_several(
    name: str, expected: float, said: str
) -> None:
    """A recording of four words read right and one of one word read wrong: by their counts, or each the same."""
    references = {"r0": "a b c d", "r1": "a"}
    metric = getattr(sl.metrics, name.capitalize())(normalise="none")
    recordings = sl.Dataset.from_mapping({i: {"payload": {"text": t}} for i, t in references.items()})
    outputs = {i: _said(t) for i, t in {**references, "r1": "x"}.items()}
    result = compare({"given": outputs}, recordings, metric=metric, references=references, settings=FEW)
    assert result.scores[0].own.value == pytest.approx(expected)
    [line] = [line for line in sl.describe(f"metrics.{name}")["limits"] if "`senselab.evaluation.compare`" in line]
    assert said in line


def test_two_stacks_of_one_task_are_two_tools_and_a_stored_result_has_no_time() -> None:
    """Each stack's own output is scored; compared again, every item is marked reused and takes no time."""
    tools = {name: Tool(Talk(), stack=name) for name in ("one", "two")}
    first, again = (
        compare(tools, _recordings(), metric=sl.metrics.Wer(), references=TEXTS, settings=FEW) for _ in range(2)
    )
    assert [s.own.value for s in first.scores] == [0.0, 3 / 8] == [s.own.value for s in again.scores]
    assert [t.backend for t in first.tools] == ["talk-cpu-one@1", "talk-cpu-two@1"]
    assert [(t.computed, t.reused) for t in first.tools] == [(3, 0), (3, 0)]
    assert [(t.computed, t.reused, t.compute_s) for t in again.tools] == [(0, 3, None), (0, 3, None)]
    assert first.digest == again.digest


def test_a_tool_this_host_cannot_run_is_refused_and_the_others_go_on() -> None:
    """A backend that needs a GPU has every item refused, with the reason beside it."""
    result = compare(
        {"gpu": GpuTalk(), "cpu": Talk()}, _recordings(), metric=sl.metrics.Wer(), references=TEXTS, settings=FEW
    )
    gpu, cpu = result.scores
    assert (gpu.refused, gpu.own.value, cpu.scored) == (3, None, 3)
    assert "cuda" in (result.tools[0].refusal or "") and "cuda" in str(result)


def test_a_tool_that_an_offline_computer_lacks_is_refused_and_the_others_go_on() -> None:
    """Its row says what is missing and how to fetch it."""
    tools = {"far": FarTalk(), "near": Talk()}
    offline = ExecutionProfile.load("laptop", {"devices": ["cpu"], "network": "offline"})
    with sl.use(execution=offline):
        result = compare(tools, _recordings(), metric=sl.metrics.Wer(), references=TEXTS, settings=FEW)
    far, near = result.scores
    assert (far.refused, far.own.value, near.scored) == (3, None, 3)
    assert "environment 'far' for cpu" in (result.tools[0].refusal or "") and "senselab fetch" in str(result)


def test_a_tool_whose_interpreter_is_gone_says_so_wherever_it_is_run(tmp_path: Path) -> None:
    """The run, its record, `compare` and `check_robustness` each hold the error, the tool and the env."""

    def gone(backend: BackendSpec, profile: ExecutionProfile, device: str) -> EnvHandle:
        handle = _this_interpreter(backend, profile, device)
        return replace(handle, python=str(tmp_path / "python")) if backend.task == FAR_TALK.name else handle

    use_packaged(Packaged(Catalogue(entries=()), gone, TOYS, mit_lock_records))
    run = start_run(sl.plan(FarTalk(), _recordings()))
    with pytest.raises(QueueHeld) as held:
        run.wait()
    compared = compare({"far": FarTalk()}, _recordings(), metric=sl.metrics.Wer(), references=TEXTS, settings=FEW)
    checked = check_robustness({"far": FarTalk()}, _recordings())
    said = [
        str(held.value),
        run.status().held,
        *(i.message for i in compared.items),
        *(i.reason for i in checked.items),
    ]
    assert len(said) == 2 + 2 * len(TEXTS)
    for text in said:
        assert text is not None and "FileNotFoundError" in text and str(tmp_path) not in text
        assert "backend 'talk-cpu-one' of 'comparison_test.far_talk' in env 'far'" in text
    assert {i.status for i in checked.items} == {"blocked"}


def test_times_given_on_another_clock_are_read_on_the_recordings() -> None:
    """References and outputs a user made are the recording's, whatever clock they name; a wrong type is a failure."""

    def turns(clock: str, end: int) -> Intervals:
        return Intervals.model_validate(
            {"start_ns": [0], "end_ns": [end], "label": ["a"], "clock_id": clock, "time_step_ns": 1}
        )

    result = compare(
        {"a": {"r0": turns("mine", 50), "r1": _said("not intervals")}},
        _recordings(),
        metric=sl.metrics.Der(),
        references={"r0": turns("labels", 100), "r1": turns("labels", 100)},
        settings=FEW,
    )
    assert result.scores[0].own.value == 0.5
    [failed] = [i for i in result.items if i.outcome == "failed"]
    assert failed.item == "r1" and "Intervals" in failed.message


def test_a_file_that_cannot_be_read_fails_alone(tmp_path: Path) -> None:
    """The task runs on the other recordings, and what it gave for them is scored."""
    good, lost = tmp_path / "good.wav", tmp_path / "lost.wav"
    with wave.open(str(good), "wb") as file:
        file.setparams((1, 2, 16000, 0, "NONE", ""))
        file.writeframes(bytes(3200))
    rows = sl.Dataset.from_mapping({i: {"series": str(lost if i == "r0" else good)} for i in TEXTS})
    result = compare({"task": Listen(), "given": TEXTS}, rows, metric=sl.metrics.Wer(), references=TEXTS)
    task, given = result.scores
    assert (task.scored, task.failed, task.own.value, given.scored) == (2, 1, 0.5, 3)
    assert {i.fault_type for i in result.items if i.outcome == "failed"} == {"InputUnreadable"}
    assert str(tmp_path) not in str(result)


def test_a_task_that_takes_a_list_is_run_on_lists_and_refused_on_one_value() -> None:
    """A record can hold the list; one that holds a single text is refused before any tool runs."""
    lists = sl.Dataset.from_mapping({i: {"texts": t.split()} for i, t in TEXTS.items()})
    result = compare({"read": Read()}, lists, metric=sl.metrics.Wer(), references=TEXTS)
    assert (result.scores[0].scored, result.scores[0].own.value) == (3, 0)
    single = sl.Dataset.from_mapping({i: {"texts": t} for i, t in TEXTS.items()})
    with pytest.raises(ApiError, match="'texts' takes a list of json, got one str"):
        compare({"read": Read()}, single, metric=sl.metrics.Wer(), references=TEXTS)


def test_an_untyped_error_fails_its_recording_alone_with_the_real_error() -> None:
    """The tool is not refused, and what it gave for the other recordings is scored."""
    rows = _recordings(r1={"crash": True})
    result = compare({"task": Talk()}, rows, metric=sl.metrics.Wer(), references=TEXTS)
    [score], [tool] = result.scores, result.tools
    assert (score.scored, score.failed, tool.refusal) == (2, 1, None)
    [failed] = [i for i in result.items if i.outcome == "failed"]
    assert (failed.item, failed.fault_type, failed.message) == ("r1", "RuntimeError", "stereo unsupported")


def test_a_pool_that_was_given_keeps_its_hold_and_the_others_are_not_tried(tmp_path: Path) -> None:
    """The pool of the caller is not replaced: what ran is scored, and the rest is no failure of the tool."""
    profile = ExecutionProfile.load("laptop", {"devices": ["cpu"]})
    with PoolSession(profile, tmp_path / "pool", tmp_path / "store") as pool, sl.use(execution=profile, pool=pool):
        result = compare({"task": Talk()}, _recordings(r1={"crash": True}), metric=_words, references=TEXTS)
    [score] = result.scores
    assert (score.scored, score.failed, score.not_run) == (1, 0, 2)
    assert all("the pool that was given" in i.message for i in result.items if i.outcome == "not_run")


def test_what_an_earlier_comparison_stored_elsewhere_is_not_this_ones(tmp_path: Path) -> None:
    """The same recordings over another store: the tool now breaks on one, and gives the others itself."""
    cut = tmp_path / "cut"
    rows = _recordings(r1={"crash_after": str(cut)})
    for store, scored in ("one", 3), ("two", 2):
        with sl.use(store=tmp_path / store):
            result = compare({"task": Talk()}, rows, metric=sl.metrics.Wer(), references=TEXTS)
        assert [s.scored for s in result.scores] == [scored]
        cut.write_text("")
    [failed] = [i for i in result.items if i.outcome == "failed"]
    assert (failed.item, failed.fault_type, failed.message) == ("r1", "RuntimeError", "stereo unsupported")


def test_a_value_the_metric_task_cannot_take_loses_only_its_own_score() -> None:
    """Text that cannot be encoded has no score; the other recordings are scored in the one run."""
    odd = {**TEXTS, "r0": "half a pair \ud800"}
    result = compare({"odd": odd, "good": TEXTS}, _recordings(), metric=sl.metrics.Wer(), references=TEXTS)
    assert [(s.scored, s.failed + s.not_scorable) for s in result.scores] == [(2, 1), (3, 0)]


def test_a_metric_that_cannot_run_here_is_refused_before_any_tool() -> None:
    """No tool's work is spent on a comparison that cannot be scored."""

    def never(payload: object) -> str:
        raise AssertionError(payload)

    use_packaged(Packaged(Catalogue(entries=()), _this_interpreter, Registry(), mit_lock_records))
    with pytest.raises(ApiError, match="metrics.wer"):
        compare({"a": never}, _recordings(), metric=sl.metrics.Wer(), references=TEXTS)


def _table(result: Comparison) -> list[str]:
    """Return the first line and the scores of a comparison's text, a line each, with single spaces."""
    return [" ".join(line.split()) for line in str(result).split("Notes")[0].splitlines() if line.strip()]


def test_the_table_of_a_metric_with_one_direction_is_as_it_was() -> None:
    """The lines were printed before a metric could have a direction for each of its measures."""
    told = {"a": TEXTS, "b": TEXTS | {"r0": "red green blue"}}
    recordings = sl.Dataset.from_records({"id": i, "inputs": {"payload": t}} for i, t in TEXTS.items())
    unnamed = ["No interval", "- name the person of each recording with `group`, or say `group=ONE_RECORDING_EACH`"]
    assert _table(compare(told, recordings, sl.metrics.Wer(), TEXTS)) == [
        "metrics.wer@1 (lower is better) on 3 recordings",
        "tool value interval scored",
        "a 0 - 3",
        "b 0.125 - 3",
        "Differences, first minus second, on the recordings both have",
        "first second value interval recordings left out",
        "a b -0.125 - 3 0",
        *unnamed,
    ]
    beats = {i: Events(time_ns=[0, 10], label=["beat"] * 2, value=None, clock_id="c", time_step_ns=1) for i in TEXTS}
    metric = sl.metrics.EventDetection(measure="f1")
    assert _table(compare({"a": beats}, recordings, metric, beats)) == [
        "metrics.event_detection@1 (higher is better) on 3 recordings",
        "tool value interval scored",
        "a 1 - 3",
        *unnamed,
    ]


def test_two_finders_are_compared_on_labeled_boxes() -> None:
    """Counts pool over the recordings, and each measure says which way it is better."""
    a, b, far = (0, 0, 10, 10), (50, 0, 10, 10), (500, 0, 10, 10)
    labeled = {"r0": _boxes((0, a), (1, a), (1, b)), "r1": _boxes((0, b)), "r2": _boxes((0, NOBODY))}
    tools = {
        "slow": {"r0": _boxes((0, a)), "r1": _boxes((0, b)), "r2": _boxes((0, NOBODY))},
        "eager": {"r0": _boxes((0, a), (1, a), (1, far)), "r1": _boxes((0, b), (0, far)), "r2": _boxes((0, far))},
    }
    recordings = sl.Dataset.from_records({"id": i, "inputs": {"payload": i}} for i in labeled)
    found = {}
    for measure in ("recall", "precision", "false_per_frame", "frames"):
        result = compare(tools, recordings, sl.metrics.BoxDetection(measure=measure), labeled)
        found[measure] = (result.better, *(row.own.value for row in result.scores))
    assert found == {
        "recall": ("higher", 1.0, 3 / 4),
        "precision": ("higher", 1.0, 3 / 6),
        "false_per_frame": ("lower", 0.0, 3 / 4),
        "frames": ("higher", 3 / 4, 1.0),
    }


def test_two_pose_tools_are_compared_on_labeled_points() -> None:
    """A person without a pose counts as 0 in the mean, which pools over people, not recordings."""
    labeled = {"r0": _noses(10, 20, area=100), "r1": _noses(10, area=100)}
    tools = {
        "all": {"r0": _noses(10, 20), "r1": _noses(10)},
        "some": {"r0": _noses(10, NAN), "r1": _noses(NAN)},
    }
    recordings = sl.Dataset.from_records({"id": i, "inputs": {"payload": i}} for i in labeled)
    found = {}
    for measure in ("oks", "without_pose"):
        result = compare(tools, recordings, sl.metrics.PoseSimilarity(measure=measure), labeled)
        found[measure] = (result.better, *(row.own.value for row in result.scores))
        assert [note for note in result.notes if note.startswith("labeled frames looked at: all 3 of 3")]
    assert found == {"oks": ("higher", 1.0, 1 / 3), "without_pose": ("lower", 0.0, 2 / 3)}


def test_two_trackers_are_compared_on_labeled_people() -> None:
    """Swaps and breaks count over the labeled boxes of all recordings, and fewer are better."""
    a, b = (0, 0, 10, 10), (50, 0, 10, 10)
    where = [(0, a), (0, b), (1, a), (1, b)]
    given: dict[str, dict[str, tuple[float, ...]]] = {
        "keeps": {"r0": (1, 2, 1, 2), "r1": (1, 2, 1, 2)},
        "swaps": {"r0": (1, 2, 2, 1), "r1": (1, 2, 1, 3)},
    }
    boxes = _boxes(*where)
    labeled = {i: _with(boxes, "person", (7, 8, 7, 8)) for i in ("r0", "r1")}
    tools = {name: {i: _with(boxes, "track", held) for i, held in of.items()} for name, of in given.items()}
    recordings = sl.Dataset.from_records({"id": i, "inputs": {"payload": i}} for i in labeled)
    found = {}
    for measure in ("idf1", "swaps", "breaks"):
        result = compare(tools, recordings, sl.metrics.Tracking(measure=measure), labeled)
        found[measure] = (result.better, *(row.own.value for row in result.scores))
        assert [note for note in result.notes if note.startswith("labeled frames looked at: keeps 4 of 4")]
    assert found == {"idf1": ("higher", 1.0, 5 / 8), "swaps": ("lower", 0.0, 2 / 8), "breaks": ("lower", 0.0, 1 / 8)}


def _with(rows: Intervals, name: str, column: tuple[float, ...]) -> Intervals:
    """Return `rows` with one more column."""
    assert rows.values is not None
    held = {"value_names": (*rows.value_names, name), "value_units": (*rows.value_units, "1")}
    return rows.model_copy(update=held | {"values": numpy.column_stack([rows.values, column])})


def test_a_comparison_names_the_labeled_points_that_a_tool_never_gives() -> None:
    """Of two tools one has no nose in any recording; one that lacks it in one recording alone is not named."""
    two = {name: _noses(10, point=name) for name in ("nose", "left_ear")}
    both = two["nose"].model_copy(
        update={
            "value_names": (*two["nose"].value_names, *two["left_ear"].value_names, "area"),
            "value_units": ("px",) * 4 + ("px^2",),
            "values": [[10, 10, 10, 10, 100]],
        }
    )
    labeled = {"r0": both, "r1": both}
    tools = {"ears": {i: two["left_ear"] for i in labeled}, "mixed": {"r0": two["left_ear"], "r1": two["nose"]}}
    recordings = sl.Dataset.from_records({"id": i, "inputs": {"payload": i}} for i in labeled)
    result = compare(tools, recordings, sl.metrics.PoseSimilarity(measure="oks"), labeled)
    assert [note for note in result.notes if "nose" in note] == [
        "labeled points that a tool never gives, each of which scores 0: ears nose"
    ]


NAN = float("nan")
NOBODY = (NAN,) * 4


def _noses(*places: float, area: float | None = None, point: str = "nose") -> Intervals:
    """Return a frame for each place of a nose."""
    extra = () if area is None else (area,)
    return Intervals(
        start_ns=[frame * 1_000_000_000 for frame in range(len(places))],
        end_ns=[(frame + 1) * 1_000_000_000 for frame in range(len(places))],
        label=["camera"] * len(places),
        clock_id="c",
        time_step_ns=1,
        value_names=(f"{point}_x", f"{point}_y", "area")[: 2 + len(extra)],
        value_units=("px", "px", "px^2")[: 2 + len(extra)],
        values=[[place, place, *extra] for place in places],
    )


def test_a_comparison_says_how_much_of_the_labels_each_tool_looked_at() -> None:
    """A tool that looked at one labeled frame of three has a recall of 1 on it, and the text says on how many."""
    a = (0, 0, 10, 10)
    labeled = {"r0": _boxes((0, a), (1, a)), "r1": _boxes((0, a))}
    tools = {"often": {"r0": _boxes((0, a), (1, a)), "r1": _boxes((0, a))}, "once": {"r0": _boxes((1, a))}}
    recordings = sl.Dataset.from_records({"id": i, "inputs": {"payload": i}} for i in labeled)
    result = compare(tools, recordings, sl.metrics.BoxDetection(measure="recall"), labeled)
    assert [row.own.value for row in result.scores] == [1.0, 1.0]
    [said] = [note for note in result.notes if "looked at" in note]
    assert (
        said == "labeled frames looked at: often 3 of 3 (100 %), once 1 of 2 (50 %); the others are not in the scores"
    )
    assert said in " ".join(str(result).split())
    frames = compare(tools, recordings, sl.metrics.BoxDetection(measure="frames"), labeled)
    assert not [note for note in frames.notes if "looked at" in note]


def _boxes(*rows: tuple[int, tuple[float, ...]]) -> Intervals:
    """Return a row for each frame number and box."""
    return Intervals(
        start_ns=[frame * 1_000_000_000 for frame, _ in rows],
        end_ns=[(frame + 1) * 1_000_000_000 for frame, _ in rows],
        label=["camera"] * len(rows),
        clock_id="c",
        time_step_ns=1,
        value_names=("x", "y", "width", "height"),
        value_units=("px",) * 4,
        values=[list(box) for _, box in rows],
    )
