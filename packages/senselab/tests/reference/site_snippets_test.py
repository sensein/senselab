"""Every Python snippet on the docs pages plans: calls and runs are planned over a temporary tree, never run.

A run gives a `ResultSet` of sample outputs and one fault, so code that reads results runs too, and the rate and
channels of each file are followed to the tasks that take mono 16 kHz audio. What this cannot see: GPU memory, token
limits, and faults and real values of a model.
"""

import builtins
import contextvars
import inspect
import re
import shutil
import wave
from collections.abc import Iterator, Mapping, Sequence
from functools import cache
from pathlib import Path
from types import ModuleType
from typing import Any

import huggingface_hub
import numpy
import pytest
from huggingface_hub import constants
from senselab._api import facade
from senselab._api.call import ConfiguredTask, callable_names
from senselab._api.information import ABOUT
from senselab._api.packaged import packaged_registry
from senselab.evaluation import CompareSettings, Comparison, RobustnessCheck, check_robustness, compare, conditions
from senselab.evaluation.conditions import recordings_of
from senselab.reference import _site, _specs
from senselab.signal.tasks.group_embeddings import GroupEmbeddingsParams, group
from senselab.signal.tasks.synchrony import COLUMNS as SYNCHRONY_COLUMNS
from senselab.signal.tasks.synchrony import UNITS as SYNCHRONY_UNITS
from senselab.video.tasks.body_pose import movenet as body_pose
from senselab.video.tasks.face_boxes import metrika
from senselab.video.tasks.face_embeddings import sface
from senselab.video.tasks.facial_affect import pyfeat
from senselab.video.tasks.gaze import KEPT
from senselab.video.tasks.track import TrackParams, tracked
from senselab.video.tasks.track_people import transformers as people
from senselab.video.tile_rows import BOX
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.dataset import Record
from senselab_core.kernel.declare import TaskSpec
from senselab_core.kernel.graph import split
from senselab_core.kernel.results import Embedded, Embedding, EmbeddingRows, Intervals
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form
from senselab_core.kernel.word_comparison import WordComparison
from senselab_core.runtime.call import bind_input
from senselab_core.runtime.downloads import Fetched
from senselab_core.runtime.execution.executor import FaultRecord
from senselab_core.runtime.execution.results import Group, NotRun, Output, ResultSet
from senselab_core.runtime.hardware import GpuInfo, HardwareInfo
from senselab_core.runtime.planner import Plan, one_node_graph
from senselab_core.testing.contracts import _on_clock, contract_items
from senselab_core.testing.synth_video import write_avi
from senselab_core.testing.values import samples_of
from senselab_core.testing.wire_inputs import WIRE_INPUTS

import senselab

FENCE = re.compile(r"^```python\n(.*?)^```", re.MULTILINE | re.DOTALL)
FILE = re.compile(r"""["']([\w./-]*?(?:\.(?:wav|flac|mp4|mkv|avi|csv|txt|json|rttm|md)|path/to/\w+))["']""")
VIDEO_SUFFIXES = (".mp4", ".mkv", ".avi", "/video")
HOST = HardwareInfo(
    cpu_count=64,
    memory_bytes=10**12,
    gpus=(GpuInfo(name="a100", memory_bytes=80 * 10**9, driver="570.0", compute_capability="8.0"),),
    apple_silicon=False,
    platform="linux-x86_64",
)
"""A described host with a large GPU, so placement does not depend on the machine running the test."""
PACKAGED_REGISTRY = packaged_registry()


@cache
def _snippets() -> dict[str, str]:
    root = _specs.checkout_root()
    assert root is not None
    return {
        f"{page.path}#{n}": code for page in _site.pages(root) for n, code in enumerate(FENCE.findall(page.markdown))
    }


Shape = tuple[float, int]
"""The sampling rate and channel count of an audio value."""


def _check_shape(task: str, shape: Shape | None) -> None:
    """Fail when `task` takes mono 16 kHz audio and `shape` is another."""
    if shape is not None and any("mono 16 kHz" in limit for limit in ABOUT[task].limits):
        assert shape == (16000, 1), f"{task} takes mono 16 kHz audio, the snippet gives {shape}"


def _converted(task: str, params: Any, shape: Shape | None) -> Shape | None:  # noqa: ANN401 - a params mapping
    """Return the shape of what `task` gives from audio of `shape`."""
    if shape is None:
        return None
    rate, channels = shape
    given = params if isinstance(params, Mapping) else dict(params)
    if task == "signal.resample":
        return given["target_rate"], channels
    if task == "signal.channels":
        return rate, len(given["channels"]) if given["op"] in ("select", "rereference") else 1
    return shape


def _shape_of(value: object) -> Shape | None:
    rate = getattr(value, "sampling_rate", None)
    return None if rate is None else (rate, len(getattr(value, "channels")))  # noqa: B009 - an untyped value


def _file_shape(value: object) -> Shape | None:
    value = getattr(value, "value", value)  # a record holds a path as a value input
    if not isinstance(value, str) or not value.endswith(".wav"):
        return None
    with wave.open(value, "rb") as found:
        return found.getframerate(), found.getnchannels()


def _check_pipeline(plan: Any, records: list[Record]) -> None:  # noqa: ANN401 - a `Plan`
    """Follow each record's audio shape through the plan's nodes, checking what each task takes."""
    graph = plan.graph
    for record in records:
        shapes = {f"input.{port}": _file_shape(value) for port, value in record.inputs.items()}
        waiting = list(graph.nodes)
        while waiting:
            known = {e.target for e in graph.edges if e.source.startswith("input.") or e.source in shapes}
            ready = [n for n in waiting if all(e.target in known for e in graph.edges if split(e.target)[0] == n.id)]
            assert ready, "the plan's nodes have no order"
            for node in ready:
                feeds = [e.source for e in graph.edges if split(e.target)[0] == node.id]
                shape = next((shapes[s] for s in feeds if shapes.get(s) is not None), None)
                _check_shape(node.task, shape)
                made = _converted(node.task, node.node.params, shape)
                for port in PACKAGED_REGISTRY.spec(node.task).outputs:
                    shapes[f"{node.id}.{port}"] = made
                waiting.remove(node)


def _ran(plan: Any, records: list[Record]) -> ResultSet:  # noqa: ANN401 - a `Plan`
    """Return a sample of every graph output for each record or group, and one more record that failed and its group.

    Where the plan groups, one more record of the first group, and one more group, have no output: each is an `Absent`.
    """
    nodes = {node.id: node for node in plan.graph.nodes}
    outputs: dict[str, object] = {}
    grouped: dict[str, dict[str, object]] = {}
    for name, ref in plan.graph.outputs.items():
        node, port = split(ref)
        kind = PACKAGED_REGISTRY.spec(nodes[node].task).outputs[port]
        if (key := nodes[node].over) is not None:
            of_turns = any(n.task == "signal.crop" for n in nodes.values())
            grouped.setdefault(key, {})[name] = _groups(len(records) * (INTERVALS if of_turns else 1))
        elif kind == "RegularSeries":
            outputs[name] = Audio.from_array(numpy.zeros((1, 8000), numpy.float32), 8000)
        else:
            wire = WIRE_INPUTS.get("Intervals" if kind == "Timed" else kind)  # `Timed` is intervals or events
            outputs[name] = _value(wire("a", port) if wire else {})
    fault = FaultRecord(fault="content", type="ValueError", message="a sample fault", gap=False, charged=True)
    ids, stopped = tuple(r.id for r in records), NotRun("blocked", because=fault)
    silent = Absent(cause_class="content", cause="no-speech")
    without = [(Record(id="silent", inputs={}), Output(dict.fromkeys(outputs, silent)))] if grouped else []
    return ResultSet(
        [*((r, Output(outputs)) for r in records), *without, (Record(id="broken", inputs={}), fault)],
        groups={
            k: (
                tuple(held),
                [
                    (Group(k, "sample", (*ids, "silent")), Output(held)),
                    (Group(k, "silent", ("silent",)), Output(dict.fromkeys(held, silent))),
                    (Group(k, "stopped", ("broken",)), stopped),
                ],
            )
            for k, held in grouped.items()
        },
    )


INTERVALS = 2
"""How many rows the sample `Intervals` of a contract has."""


ONE = Embedding(vector=[1.0, 0.0], space="sample")
"""The sample embedding: every one is alike."""


def _alike(rows: int) -> EmbeddingRows:
    """Return `rows` rows of the sample embedding."""
    return EmbeddingRows(vectors=numpy.array([ONE.vector] * rows), missing=(None,) * rows, space=ONE.space)


def _grouped(embeddings: Sequence[Embedded]) -> object:
    """Return the groups of `embeddings`."""
    return group(list(embeddings), GroupEmbeddingsParams(band=(0.4, 0.6)))


def _groups(count: int) -> object:
    """Return the groups of `count` sample embeddings."""
    return _grouped([ONE] * count)


FOLLOWED = tracked(
    Intervals(
        start_ns=[0, 100_000_000],
        end_ns=[100_000_000, 200_000_000],
        label=["T0", "T0"],
        clock_id="sample",
        time_step_ns=1,
        value_names=BOX,
        value_units=("px",) * 4,
        values=[[0.0, 0.0, 100.0, 100.0]] * 2,
    ),
    TrackParams(),
)
"""Two boxes of one person, and their track."""
SAMPLES = {
    ("metrics.expected_words", "words"): samples_of(WordComparison)[0],
    ("video.gaze", "gaze"): Intervals(
        start_ns=numpy.arange(80, dtype=numpy.int64) * 125_000_000,
        end_ns=numpy.arange(1, 81, dtype=numpy.int64) * 125_000_000,
        label=numpy.array(["T0"] * 80),
        clock_id="sample",
        time_step_ns=1,
        value_names=("gaze_pitch", "gaze_yaw", "gaze_off_camera", *KEPT),
        value_units=("deg", "deg", "deg", "1", *("px",) * 4),
        values=numpy.zeros((80, 3 + len(KEPT))),
    ),
    ("signal.synchrony", "synchrony"): Intervals(
        start_ns=[0],
        end_ns=[1_000_000_000],
        label=[0],
        clock_id="sample",
        time_step_ns=1,
        value_names=SYNCHRONY_COLUMNS,
        value_units=SYNCHRONY_UNITS,
        values=numpy.zeros((1, len(SYNCHRONY_COLUMNS))),
    ),
    ("video.track", "boxes"): FOLLOWED[0],
    ("video.track", "tracks"): FOLLOWED[1],
    ("video.match_boxes", "rows"): FOLLOWED[0],
    ("video.tiles", "tiles"): Intervals(
        start_ns=[0],
        end_ns=[INTERVALS * 500_000_000],
        label=["T0"],
        clock_id="sample",
        time_step_ns=1,
        value_names=BOX,
        value_units=("px",) * 4,
        values=[[0.0, 0.0, 1280.0, 720.0]],
    ),
    **{
        output: Intervals(
            start_ns=numpy.arange(INTERVALS, dtype=numpy.int64) * 500_000_000,
            end_ns=numpy.arange(1, INTERVALS + 1, dtype=numpy.int64) * 500_000_000,
            label=numpy.array(["T0"] * INTERVALS),
            clock_id="sample",
            time_step_ns=1,
            value_names=tuple(columns),
            value_units=tuple(columns.values()),
            values=numpy.array([[100.0 if unit == "px" else 0.2 for unit in columns.values()]] * INTERVALS),
        )
        for output, columns in (
            (("video.body_pose", "poses"), body_pose.COLUMNS),
            (("video.face_boxes", "faces"), metrika.COLUMNS),
            (("video.face_embeddings", "faces"), sface.COLUMNS),
            (("video.facial_affect", "affect"), pyfeat.COLUMNS),
            (("video.kinematics", "measures"), {"left_elbow_angle": "deg", "left_wrist_speed": "px/s"}),
            (("video.track_people", "people"), people.COLUMNS),
            (("video.track_people", "tracks"), people.TRACKS),
        )
    },
}
"""The sample output of a task whose example reads rows and columns that a contract value does not have."""


class _Called:
    """A single call's result: a sample value on each output port, on the clock of the call's inputs.

    An output declared `like` an input is that input; audio that `signal.resample` or `signal.channels` gives has the
    rate and channels they give.
    """

    def __init__(self, task: str, params: Any, inputs: dict[str, Any], clock: str | None) -> None:  # noqa: ANN401
        spec = PACKAGED_REGISTRY.spec(task)
        self.outputs: dict[str, Any] = {}
        for port, kind in spec.outputs.items():
            if port in spec.like:
                like = inputs[spec.like[port]]
                shape = _converted(task, params, _shape_of(like))
                if shape is None:
                    self.outputs[port] = like
                else:
                    rate, channels = shape
                    self.outputs[port] = Audio.from_array(numpy.zeros((channels, int(rate)), numpy.float32), rate)
                continue
            if kind == "EmbeddingGroups":  # a row per embedding given, from the same place
                given = [_alike(len(e.missing)) if isinstance(e, EmbeddingRows) else ONE for e in inputs["embeddings"]]
                self.outputs[port] = _grouped(given)
                continue
            if kind == "EmbeddingRows":  # a row for each of the sample `Intervals`
                self.outputs[port] = _alike(INTERVALS)
                continue
            if kind not in WIRE_INPUTS:
                self.outputs[port] = SAMPLES.get((task, port)) or _Result()
                continue
            wire = WIRE_INPUTS[kind]("a", port)
            if clock is not None and isinstance(wire, dict) and "anchor" not in wire:
                wire = _on_clock(wire, clock)
            self.outputs[port] = SAMPLES.get((task, port)) or _value(wire)

    def __getattr__(self, name: str) -> "_Result":
        return _Result()


def _value(wire: Any) -> Any:  # noqa: ANN401 - a wire form or a list of them
    if isinstance(wire, list):
        return [_value(v) for v in wire]
    return from_wire_form(wire) if isinstance(wire, dict) and "format" in wire else wire


class _Result:
    """Stands for any result: attributes, items and calls give another, and it holds nothing to iterate."""

    def __getattr__(self, name: str) -> "_Result":
        return _Result()

    def __getitem__(self, key: object) -> "_Result":
        return _Result()

    def __call__(self, *args: object, **kwargs: object) -> "_Result":
        return _Result()

    def __iter__(self) -> Iterator["_Result"]:
        return iter(())


def _wav(path: Path, rate: int = 16000, channels: int = 1) -> None:
    with wave.open(str(path), "wb") as out:
        out.setnchannels(channels)
        out.setsampwidth(2)
        out.setframerate(rate)
        samples = (8000 * numpy.sin(numpy.arange(rate) / 6)).astype("<i2")
        out.writeframes(numpy.repeat(samples, channels).tobytes())


def _write(path: Path) -> None:
    """Write a small media or text file of the kind `path` names."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if str(path).endswith(VIDEO_SUFFIXES):
        write_avi(path, frames=4)
    elif path.suffix in (".wav", ".flac", ""):
        _wav(path)
    else:
        path.write_text('{"events": []}\n', encoding="utf-8")


def _tree(root: Path, code: str) -> None:
    """Write every file `code` names, a plain folder of recordings and of videos, and a BIDS-like tree.

    A file whose name says stereo, and the second of the recordings, are stereo at 44.1 kHz.
    """
    for name in FILE.findall(code):
        _write(root / name)
        if "stereo" in name:
            _wav(root / name, 44100, 2)
        if "audio.turn_taking(" in code:  # it takes a speaker in each of two channels
            _wav(root / name, 16000, 2)
    for n in (1, 2):
        _write(root / "recordings" / f"clip{n}.wav")
        _write(root / "videos" / f"clip{n}.mp4")
        _write(root / "study" / f"sub-0{n}" / "audio" / f"sub-0{n}_task-read_audio.wav")
        _write(root / "study" / f"sub-0{n}" / "video" / f"sub-0{n}_task-read_video.mp4")
    _wav(root / "recordings" / "clip2.wav", 44100, 2)


def _values(page: str) -> dict[str, Any]:
    """Return the values a task page's example names without defining them: what an earlier call returned."""
    name = page.removeprefix("tasks/").split(".html")[0]
    specs = [s for s in PACKAGED_REGISTRY.tasks() if page.startswith("tasks/") and s.name == name]
    if not specs:
        return {}
    [item] = contract_items(specs[0], ids=("a",))
    return {port: _value(wire) for port, wire in item["inputs"].items()}


class _StandIn:
    """Stands for `senselab`, or a namespace of it, in a snippet: `run`, `plan` and task calls are the test's.

    Everything else is the package's own.
    """

    def __init__(self, real: ModuleType, plans: list[Any]) -> None:
        self._real = real
        self._plans = plans

    def __getattr__(self, name: str) -> Any:  # noqa: ANN401 - whatever the package holds under `name`
        if self._real is senselab and name in ("run", "plan", "fetch"):
            return {"run": self._run, "plan": self._plan, "fetch": self._fetch}[name]
        found = getattr(self._real, name)
        if found is compare:
            return self._compare
        if found is check_robustness:
            return self._check
        if isinstance(found, ModuleType):
            return _StandIn(found, self._plans)
        if isinstance(found, type) and issubclass(found, ConfiguredTask):
            return self._answered(found)
        spec = next((s for s in PACKAGED_REGISTRY.tasks() if f"{self._real.__name__}.{name}" == _function(s)), None)
        return (
            found
            if spec is None
            else self._one_call(found, getattr(self._real, callable_names(spec)[0].split(".")[-1]), spec)
        )

    def _plan(self, target: Any, dataset: Any = None, **kwargs: Any) -> Any:  # noqa: ANN401
        if dataset is not None:
            assert any(dataset.records()), "the snippet's dataset has no record"
        self._plans.append(facade.plan(target, dataset, hardware=HOST, **kwargs))
        return self._plans[-1]

    def _fetch(self, planned: Plan) -> Fetched:
        """Download nothing: every model of the plan is said to be there."""
        return Fetched(present=tuple(f"model {m.ref}" for m in planned.model_refs()))

    def _run(self, target: Any, dataset: Any = None, **kwargs: Any) -> ResultSet:  # noqa: ANN401
        plan = self._plan(target, dataset, **kwargs)
        records = [Record(id="call", inputs={})] if dataset is None else list(dataset.records())
        _check_pipeline(plan, records)
        return _ran(plan, records)

    def _compare(self, tools: Mapping[str, Any], recordings: Any, **given: Any) -> Comparison:  # noqa: ANN401
        """Compare as the package does, with a sample output of each task for each recording in the task's place."""
        settings = given.pop("settings", None) or CompareSettings()

        def answers(task: ConfiguredTask) -> dict[str, Any]:
            [port] = task.spec.outputs if settings.port is None else [settings.port]
            each = one_node_graph(task._task_call(), task.registry, every_port=True)  # noqa: SLF001 - as `compare`
            ran = self._run(each, recordings)
            return {
                r.id: SAMPLES.get((task.name, port)) or _value(out.outputs[port])
                for r, out in ran
                if isinstance(out, Output)
            }

        held = {name: answers(tool) if isinstance(tool, ConfiguredTask) else tool for name, tool in tools.items()}
        made: Comparison = compare(held, recordings, settings=settings.model_copy(update={"port": None}), **given)
        return made

    def _check(self, tools: Mapping[str, Any], recordings: Any, **given: Any) -> RobustnessCheck:  # noqa: ANN401
        """Check the functions; a task is planned over the recordings, then a function stands for it."""
        made = isinstance(recordings, str)
        planned = recordings_of(conditions(recordings), Path.cwd())[0] if made else recordings
        for tool in tools.values():
            if isinstance(tool, ConfiguredTask):
                self._run(tool, planned)
        return check_robustness(
            {n: (lambda _: None) if isinstance(t, ConfiguredTask) else t for n, t in tools.items()},
            recordings,
            **given,
        )

    def _call(self, task: ConfiguredTask, inputs: Mapping[str, Any]) -> _Called:
        bound = task._call(inputs)  # noqa: SLF001
        self._plan(bound)
        values = {port: bind_input(port, task.spec.inputs[port], value)[1] for port, value in bound.inputs.items()}
        anchors = [getattr(v, "anchor", None) for v in values.values()]
        clocks = [a.clock_id for a in anchors if a is not None]
        for value in values.values():
            _check_shape(task.name, _shape_of(value))
        return _Called(task.name, bound.params, values, clocks[0] if clocks else None)

    def _answered(self, real: type[ConfiguredTask]) -> type[ConfiguredTask]:
        """Return the task class `real` with its calls and `map` answered here."""
        stand_in = self

        class Answered(real):  # type: ignore[misc, valid-type, unused-ignore]
            def _run(self, inputs: Mapping[str, Any]) -> Any:  # noqa: ANN401
                return stand_in._call(self, inputs)

            def _map(self, dataset: Any, bind: Mapping[str, str] | None, **given: Any) -> ResultSet:  # noqa: ANN401
                return stand_in._run(self, dataset, bind=bind, **given)

        return Answered

    def _one_call(self, function: Any, task: type, spec: TaskSpec) -> Any:  # noqa: ANN401
        """Return `function`, the one-call form of `task`, with its call answered here."""

        def call(*args: object, **kwargs: object) -> object:
            given = dict(inspect.signature(function).bind(*args, **kwargs).arguments)
            inputs = {port: given.pop(port) for port in spec.inputs if port in given}
            return self._answered(task)(**given)._run(inputs)  # noqa: SLF001

        vars(call).update(vars(function))  # its `models`
        return call


def _function(spec: TaskSpec) -> str:
    """Return the dotted name of the one-call function of the task `spec`."""
    return f"senselab.{callable_names(spec)[1]}"


def _namespace(values: Mapping[str, Any], plans: list[Any]) -> dict[str, Any]:
    """Return the globals a snippet runs in: `values`, and an import of `senselab` that gives its stand-in."""
    stand_in = _StandIn(senselab, plans)

    def imported(name: str, *args: Any) -> Any:  # noqa: ANN401 - as `__import__`
        found = builtins.__import__(name, *args)
        return stand_in if found is senselab else found

    return {**values, "__builtins__": {**vars(builtins), "__import__": imported}}


@pytest.fixture
def scratch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Run in an empty directory and cache, offline, with downloads written from nothing."""

    def download(repo: str, filename: str, **kwargs: object) -> str:
        _write(tmp_path / "dataset" / filename)
        return str(tmp_path / "dataset" / filename)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    return tmp_path


@pytest.mark.contract
@pytest.mark.parametrize("name", sorted(_snippets()))
def test_each_python_snippet_on_a_page_plans(name: str, scratch: Path) -> None:
    """A snippet runs as written up to planning: its paths, dataset, calls, params and graph are accepted."""
    code = _snippets()[name]
    _tree(scratch, code)
    plans: list[Any] = []
    namespace = _namespace(_values(name.split("#", maxsplit=1)[0]), plans)
    contextvars.copy_context().run(exec, compile(code, name, "exec"), namespace)
    assert plans, "the snippet plans nothing"
    shutil.rmtree(scratch / "cache", ignore_errors=True)


@pytest.mark.logic
def test_the_reads_in_the_quick_start_table_work(tmp_path: Path) -> None:
    """Each names an output of the step beside it, by a key a run gives: a file of a folder, a group or all records."""
    with wave.open(str(tmp_path / "visit1.wav"), "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", ""))
        out.writeframes(bytes(3200))
    records = list(senselab.Dataset.files(tmp_path).records())
    results = ResultSet(
        [(record, Output({"turns": "record"})) for record in records],
        shared={"mean": Output({"mean": "all"})},
        groups={"family": (["groups"], [(Group("family", "f1", ("visit1.wav",)), Output({"groups": "group"}))])},
    )
    root = _specs.checkout_root()
    assert root is not None
    page = (root / _site.SOURCES / "quickstart.md").read_text("utf-8")
    rows = re.findall(
        r'^\| once for .*?`sl\.\w+\.(\w+)\(.*`results\.outputs\("(\w+)"\)\["(.+?)"\]`', page, re.MULTILINE
    )
    assert [results.outputs(name)[key] for _, name, key in rows] == ["record", "group", "all"]
    for task, name, _ in rows:
        specs = [PACKAGED_REGISTRY.spec(full) for full in ABOUT if full.split(".")[1].replace("_", "") == task.lower()]
        assert [name in spec.outputs for spec in specs] == [True], task
