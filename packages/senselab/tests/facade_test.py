"""The run facade: `Dataset`, `use`, `plan`, `run`, `resume` and the `.map` of a configured task, on the fake stack."""

from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy
import pytest
import soundfile
from api_test import _echo_namespace, fake_stack  # noqa: F401 - `fake_stack` is the fixture of the fake stack
from senselab._api import facade, languages
from senselab._api.call import ApiError
from senselab._api.facade import PlanKwargs, session
from senselab_core.kernel._base import FrozenMapping
from senselab_core.kernel.dataset import Record
from senselab_core.kernel.declare import REGISTRY, Registry, TaskParams, TaskSpec
from senselab_core.kernel.graph import TaskNode
from senselab_core.kernel.pipeline import PipelineError
from senselab_core.kernel.results import Transcript, TranscriptNode
from senselab_core.runtime.execution.executor import FaultRecord, LanguageNote
from senselab_core.runtime.execution.results import NotRun, Output, ResultSet
from senselab_core.runtime.execution.run import InputsUnavailable, Run
from senselab_core.runtime.planner import Plan
from senselab_core.runtime.profiles import ExecutionProfile

import senselab as sl

SPEECH_TO_TEXT_PLAN = "8b24b7d9c7ff4fdc191e29b305e7d96aa5a79110344125e8ab8db59b5cbefd96"
"""The plan hash of `SpeechToText` over the one-recording layout tree of the layout binding test."""


def _records(count: int = 3) -> list[dict[str, object]]:
    return [{"id": f"r{i}", "entities": {"n": str(i)}, "inputs": {"payload": {"v": i}}} for i in range(count)]


@pytest.fixture(autouse=True)
def session_restored() -> Iterator[None]:
    """Leave the session defaults as they were."""
    before = session()
    yield
    sl.use(execution=before.execution, config=before.config, pool=before.pool, store=before.store)


@pytest.mark.contract
@pytest.mark.usefixtures("fake_stack")
def test_map_equals_per_record_calls() -> None:
    """`Task.map(dataset)` gives, per record, the keys, output identities and outputs `Task(...)(payload)` gives."""
    echo = _echo_namespace()["Echo"](salt="s")
    mapped = echo.map(sl.Dataset.from_records(_records()))
    assert isinstance(mapped, ResultSet) and [r.id for r, _ in mapped] == ["r0", "r1", "r2"]
    for i, (record, output) in enumerate(mapped):
        single = echo({"v": i})
        assert isinstance(output, Output) and record.entities["n"] == str(i)
        assert output.outputs == single.outputs
        assert output.entries == {"value": single.entry}
        assert output.identities == {"value": single.output_identity}
    assert mapped.outputs("value") == {f"r{i}": echo({"v": i}).outputs["value"] for i in range(3)}


@pytest.mark.contract
@pytest.mark.usefixtures("fake_stack")
def test_map_binds_a_port_from_the_record_input_bind_names() -> None:
    """`bind={"payload": "other"}` reads each record's `other` input for port `payload`."""
    echo = _echo_namespace()["Echo"]()
    rows = [{"id": "r0", "inputs": {"other": 5}}, {"id": "r1", "inputs": {"other": 6}}]
    mapped = echo.map(sl.Dataset.from_records(rows), bind={"payload": "other"})
    assert mapped.outputs("value") == {"r0": echo(5).outputs["value"], "r1": echo(6).outputs["value"]}


@pytest.mark.contract
@pytest.mark.usefixtures("fake_stack")
def test_facade_plan_run_and_resume_agree_with_map() -> None:
    """`sl.plan` gives the plan, `sl.run` and `sl.resume` its results; all equal `.map`, which is the same run."""
    echo = _echo_namespace()["Echo"](salt="s")
    dataset = sl.Dataset.from_records(_records(2))
    placed = sl.plan(echo, dataset)
    assert isinstance(placed, Plan) and len(placed.manifest.rows) == 2
    ran, resumed = sl.run(echo, dataset), sl.resume(placed)
    assert ran.outputs("value") == resumed.outputs("value") == echo.map(dataset).outputs("value")
    run = placed.run()
    run.wait(60)
    assert run.run_dir.name == placed.hash and sl.resume(run).outputs("value") == ran.outputs("value")


@pytest.mark.contract
@pytest.mark.usefixtures("fake_stack")
def test_a_session_store_is_where_runs_write_and_read(tmp_path: Path) -> None:
    """`sl.run` and `sl.resume` write and read the results in the session's store, not the default one."""
    echo = _echo_namespace()["Echo"](salt="s")
    dataset = sl.Dataset.from_records(_records(2))
    elsewhere = tmp_path / "elsewhere"
    with sl.use(store=elsewhere):
        ran = sl.run(echo, dataset)
        resumed = sl.resume(sl.plan(echo, dataset))
    expected = {f"r{i}": echo({"v": i}).outputs["value"] for i in range(2)}
    assert all(isinstance(o, Output) for _, o in ran) and ran.outputs("value") == expected
    assert resumed.outputs("value") == expected and any((tmp_path / "elsewhere").iterdir())


@pytest.mark.contract
@pytest.mark.usefixtures("fake_stack")
def test_a_call_given_an_object_runs_live_and_a_resume_from_disk_names_the_input() -> None:
    """An object input is admitted live and its job runs; resuming the `Run` from the directory raises, naming it."""
    echo = _echo_namespace()["Echo"](salt="s")
    held = FrozenMapping({"v": 7})
    placed = sl.plan(echo.call(held))
    assert placed.sources["rows"] == [{"payload": {"memory": placed.manifest.rows[0].inputs["payload"]}}]
    ran = placed.run()
    status = ran.wait(60)
    assert status.done and status.counts["done"] + status.counts["failed"] == 1
    with pytest.raises(InputsUnavailable, match="payload"):
        sl.resume(Run(ran.run_dir))


@pytest.mark.logic
@pytest.mark.usefixtures("fake_stack")
def test_use_sets_the_session_default_and_restores_it() -> None:
    """`with sl.use(execution=...)` changes the default profile `sl.plan` places under, and restores it on exit."""
    other = ExecutionProfile.load("laptop", {"devices": ["cpu"]})
    assert session().execution is None
    with sl.use(execution=other) as inside:
        assert session() is inside and inside.execution is other
        placed = sl.plan(_echo_namespace()["Echo"](), sl.Dataset.from_records(_records(1)))
        assert placed.execution is other
    assert session().execution is None
    assert PlanKwargs.__optional_keys__ >= {"execution", "bind", "inputs", "config"}


@pytest.mark.logic
def test_use_identity_policy_puts_the_policy_in_the_run_config() -> None:
    """`sl.use(identity_policy=...)` selects a packaged or registered policy; its document is in `config_hash`."""
    document = {"embedding@1": {"canonical": "quantised"}}
    sl.register_identity_policy("facade-mine", document)
    try:
        sl.register_identity_policy("facade-mine", document)
        with pytest.raises(ValueError, match="already registered"):
            sl.register_identity_policy("facade-mine", {"audio@5": {"canonical": "quantised"}})
        with sl.use(identity_policy="close") as packaged_close:
            assert packaged_close.config is not None and packaged_close.config.identity_policy.name == "close"
        with sl.use(identity_policy="facade-mine") as mine:
            assert mine.config is not None and mine.config.identity_policy.name == "facade-mine"
            assert dict(mine.config.config.identity.policies) == {"facade-mine": document}
            assert mine.config.config_hash != packaged_close.config.config_hash
    finally:
        sl.unregister_identity_policy("facade-mine")
    with pytest.raises(ValueError, match="no identity policy"):
        sl.unregister_identity_policy("facade-mine")
    assert session().config is None


@pytest.mark.logic
def test_sl_dataset_layout_builds_layout_dataset(tmp_path: Path) -> None:
    """`sl.Dataset.layout(root)` is `layout_dataset(root)`, and `sl.Dataset` is not instantiable."""
    from senselab_core.runtime.layout import LayoutDataset, layout_dataset  # noqa: PLC0415

    path = tmp_path / "bids" / "sub-01" / "audio" / "sub-01_task-read_audio.wav"
    path.parent.mkdir(parents=True)
    soundfile.write(path, numpy.zeros(160, dtype=numpy.float32), 16000)
    built = sl.Dataset.layout(tmp_path / "bids")
    assert isinstance(built, LayoutDataset)
    assert [(r.id, dict(r.entities)) for r in built.records()] == [
        (r.id, dict(r.entities)) for r in layout_dataset(tmp_path / "bids").records()
    ]
    assert [r.entities["task"] for r in built.records()] == ["read"]
    with pytest.raises(TypeError, match="namespace"):
        sl.Dataset()


@pytest.mark.logic
def test_a_task_over_a_layout_binds_its_single_input(tmp_path: Path) -> None:
    """`Resample` plans over a layout tree as with `bind={'series': 'audio'}`; `SpeechToText` binds `audio` by name."""
    path = tmp_path / "bids" / "sub-01" / "audio" / "sub-01_task-read_audio.wav"
    path.parent.mkdir(parents=True)
    soundfile.write(path, numpy.zeros(160, dtype=numpy.float32), 16000)
    dataset, resample = sl.Dataset.layout(tmp_path / "bids"), sl.signal.Resample(target_rate=8000)
    auto = sl.plan(resample, dataset)
    assert dict(auto.logical.bind) == {"series": "audio"}
    assert auto.hash == sl.plan(resample, dataset, bind={"series": "audio"}).hash
    by_name = sl.plan(sl.audio.SpeechToText(), dataset)
    assert dict(by_name.logical.bind) == {} and by_name.hash == SPEECH_TO_TEXT_PLAN


@pytest.mark.logic
@pytest.mark.parametrize("params", [{"window_s": 1.0}, {"layers": (2, 3)}, {"layers": "last"}, {"pool": "max"}])
def test_embeddings_params_refuse_what_they_do_not_name(params: dict[str, Any]) -> None:
    """`audio.embeddings` takes the output layer or all layers, pooled by mean or not at all; nothing else."""
    with pytest.raises(ApiError):
        sl.audio.Embeddings.from_mapping(params=params)


@pytest.mark.logic
@pytest.mark.parametrize(
    "params",
    [{}, {"layers": "all"}, {"pool": "none"}, {"layers": "all", "pool": "none"}],
    ids=["default", "all", "none", "both"],
)
def test_embeddings_params_admit_the_layers_and_pooling_they_name(params: dict[str, Any]) -> None:
    """Each choice of layers and pooling builds; the default is one vector from the output layer."""
    held = sl.audio.Embeddings(**params).params.model_dump()
    assert held == {"layers": "output", "pool": "mean"} | params


@pytest.mark.logic
def test_a_second_port_never_binds_to_the_input_the_first_reads() -> None:
    """`Wer` over records holding only `reference` refuses; `hypothesis` does not read `reference` too."""
    records = sl.Dataset.from_records([{"id": "r", "inputs": {"reference": "a b"}}])
    with pytest.raises(ApiError, match=r"no input 'hypothesis'.*another port reads \['reference'\]"):
        sl.metrics.Wer().map(records)


@pytest.mark.logic
def test_to_frame_indexed_by_entities() -> None:
    """The frame is indexed by the records' entities, one column per output, and a failed row holds its fault class."""
    import pandas  # noqa: PLC0415 - a test dependency of this package, imported so its absence fails the test

    records = [Record(id=f"sub-0{i}/a.wav", entities={"subject": f"0{i}", "task": "x"}) for i in (1, 2, 3)]
    fault = FaultRecord(fault="content", type="ContentFault", message="bad", gap=False, charged=True)
    results = ResultSet(
        [
            (records[0], Output({"score": 0.5, "label": "a"})),
            (records[1], fault),
            (records[2], Output({"score": 0.25, "label": "b"})),
        ]
    )
    frame = results.to_frame()
    assert list(frame.index.names) == ["subject", "task"]
    assert list(frame.index) == [("01", "x"), ("02", "x"), ("03", "x")]
    assert list(frame.columns) == ["id", "label", "score", "fault", "not_run"]
    assert frame.loc[("01", "x"), "score"] == 0.5 and frame.loc[("03", "x"), "label"] == "b"
    assert frame.loc[("02", "x"), "fault"] == "content" and pandas.isna(frame.loc[("02", "x"), "score"])
    plain = ResultSet([(Record(id="r0"), Output({"v": 1})), (Record(id="r1"), NotRun("cancelled"))]).to_frame()
    assert list(plain.index) == ["r0", "r1"] and plain.index.name == "id" and plain.loc["r1", "not_run"] == "cancelled"


@dataclass(frozen=True)
class _Declared:
    """A pipeline node over a declaration of a registry of its own."""

    spec: TaskSpec
    params: dict[str, Any] = field(default_factory=dict)
    backend_params: dict[str, Any] = field(default_factory=dict)
    model: str | None = None


def _resampled() -> sl.Pipeline:
    p = sl.Pipeline("resampled")
    resample = p.add(sl.signal.Resample(target_rate=16000), series=p.input("series", "RegularSeries"))
    p.output(series=resample.out.series)
    return p


@pytest.mark.logic
def test_a_configured_task_is_a_pipeline_node_and_validate_takes_every_form(tmp_path: Path) -> None:
    """A configured task is a pipeline node; `sl.validate` takes the pipeline, its graph, its JSON text or its file."""
    task = sl.signal.Resample(target_rate=16000, backend_params={"scipy": {"k": 1}}, model="org/m@main")
    assert all(hasattr(task, name) for name in ("spec", "params", "backend_params", "model"))
    assert dict(task.backend_params) == {"scipy": {"k": 1}}
    p = _resampled()
    node = p.graph().nodes[0]
    assert isinstance(node, TaskNode) and node.task == "signal.resample" and node.params == {"target_rate": 16000}
    configured = sl.Pipeline("configured")
    configured.add(task, series=configured.input("series", "RegularSeries"))
    carried = configured.graph(validate=False).nodes[0]
    assert isinstance(carried, TaskNode) and dict(carried.backend_params["scipy"]) == {"k": 1}
    assert carried.model == "org/m@main"
    text = p.graph().model_dump_json()
    path = tmp_path / "graph.json"
    path.write_text(text)
    assert sl.validate(p) == sl.validate(p.graph()) == sl.validate(text) == sl.validate(path) == []


@pytest.mark.logic
def test_validate_lists_a_pipelines_issues_without_raising() -> None:
    """`sl.validate(pipeline)` returns the issues `pipeline.graph()` raises, planning nothing."""
    listed = _resampled().graph().model_copy(update={"inputs": {"series": "list[RegularSeries]"}})
    p = sl.Pipeline.from_graph("bad", listed)
    assert [i.code for i in sl.validate(p)] == ["unmapped_list"]
    with pytest.raises(PipelineError):
        p.graph()


@pytest.mark.logic
def test_validate_checks_against_the_given_or_the_pipelines_registry() -> None:
    """The registry argument decides a graph's and a pipeline's issues; a pipeline's own registry is the default."""
    p = _resampled()
    assert [i.code for i in sl.validate(p, Registry())] == ["unknown_task"]
    assert [i.code for i in sl.validate(p.graph(), Registry())] == ["unknown_task"]
    spec = TaskSpec(
        name="mine.copy",
        version="1",
        kind="transform",
        inputs={"series": "RegularSeries"},
        outputs={"copy": "RegularSeries"},
        params=TaskParams,
    )
    own = Registry()
    own.add_task(spec)
    mine = sl.Pipeline("mine", registry=own)
    mine.add(_Declared(spec), series=mine.input("series", "RegularSeries"))
    assert sl.validate(mine) == []
    assert [i.code for i in sl.validate(mine, REGISTRY)] == ["unknown_task"]
    assert [i.code for i in sl.validate(mine.graph(), Registry())] == ["unknown_task"]


@pytest.mark.logic
def test_packaged_pipelines_lists_each_modules_ports_and_listing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`packaged_pipelines` lists each module of a package by its built pipeline's ports, with its listing."""
    package = tmp_path / "demo_pipelines"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "resampling.py").write_text(
        "import senselab as sl\n\n\ndef build(config=None):\n    p = sl.Pipeline('resampled')\n"
        "    r = p.add(sl.signal.Resample(target_rate=16000), series=p.input('series', 'RegularSeries'))\n"
        "    p.output(series=r.out.series)\n    return p\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    found = sl.packaged_pipelines("demo_pipelines")
    assert [(f["name"], f["inputs"], f["outputs"], f["optional"]) for f in found] == [
        ("resampling", {"series": "RegularSeries"}, {"series": "RegularSeries"}, [])
    ]
    assert found[0]["listing"] == _resampled().listing()
    assert "resampling" not in [f["name"] for f in sl.packaged_pipelines()]


@pytest.mark.logic
def test_a_pipeline_needing_settings_is_listed_from_its_example(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A module whose `build` needs run-config settings declares `EXAMPLE`, the settings its listing is built from."""
    package = tmp_path / "set_pipelines"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "resampling.py").write_text(
        "import senselab as sl\nfrom senselab.pipelines import run_config_section\n\n"
        "EXAMPLE = {'pipelines': {'resampling': {'rate': 8000}}}\n\n\n"
        "def build(config=None):\n"
        "    rate = run_config_section(config, 'resampling', ('rate',), ('rate',))['rate']\n"
        "    p = sl.Pipeline('resampled')\n"
        "    r = p.add(sl.signal.Resample(target_rate=rate), series=p.input('series', 'RegularSeries'))\n"
        "    p.output(series=r.out.series)\n    return p\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    [found] = sl.packaged_pipelines("set_pipelines")
    assert (found["name"], found["inputs"]) == ("resampling", {"series": "RegularSeries"})
    assert "8000" in found["listing"]


@pytest.mark.logic
@pytest.mark.usefixtures("fake_stack")
def test_plan_takes_a_pipeline_as_its_checked_graph() -> None:
    """`sl.plan(pipeline, dataset)` is the plan of `pipeline.graph()`."""
    p = sl.Pipeline("echoing")
    echo = p.add(_echo_namespace()["Echo"](salt="s"), payload=p.map(p.input("payload", "list[json]")))
    p.output(value=echo.out.value)
    dataset = sl.Dataset.from_records(_records(2))
    assert sl.plan(p, dataset).hash == sl.plan(p.graph(), dataset).hash


@pytest.mark.logic
def test_a_pipeline_with_its_input_in_a_list_is_run_over_records() -> None:
    """The input of each record keeps its place in the list, beside the result of a step on it."""
    own = Registry()
    made, listed = (
        TaskSpec(name=f"mine.{n}", version="1", kind="transform", inputs=i, outputs={"out": "json"}, params=TaskParams)
        for n, i in (("made", {"one": "json"}), ("listed", {"many": "list[json]"}))
    )
    own.add_task(made)
    own.add_task(listed)
    p = sl.Pipeline("mine", registry=own)
    one = p.input("one", "json")
    p.add(_Declared(listed), many=[one, p.add(_Declared(made), one=one, id="made").out.out], id="listed")
    graph = facade._over_records(p)
    assert graph.inputs == {"one": "list[json]"} and sl.validate(graph, own) == []
    edges = {(e.source, e.target, e.kind, e.position) for e in graph.edges}
    assert edges == {
        ("input.one", "made.one", "map", None),
        ("input.one", "listed.many", "map", 0),
        ("made.out", "listed.many", "collect", 1),
    }


class _Unreadable:
    """An ended run, its own results too, whose plan cannot be read."""

    def __init__(self, error: Exception) -> None:
        self.run, self.error = self, error

    def wait(self) -> None:
        """Return at once."""

    def results(self) -> "_Unreadable":
        """Return itself."""
        return self

    @property
    def plan(self) -> Plan:
        """Raise the error."""
        raise self.error


def _said(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if "English was assumed" in r.getMessage()]


@pytest.mark.contract
@pytest.mark.usefixtures("fake_stack")
def test_a_run_that_took_recordings_for_english_says_so_in_one_line(caplog: pytest.LogCaptureFixture) -> None:
    """One line with the count and what to set, not one per recording; none when each names its language."""
    segments = (TranscriptNode(text="yes we did"),)
    for language, lines in ((None, 1), ("en", 0)):
        caplog.clear()
        spoken = Transcript(segments=segments, language=language)
        records = {f"r{i}": {"reference": spoken, "hypothesis": spoken} for i in range(3)}
        assert len(sl.metrics.Wer().map(sl.Dataset.from_mapping(records))) == 3
        said = _said(caplog)
        assert len(said) == lines
        assert not said or ("3 of metrics.wer" in said[0] and "`language=`" in said[0])


@pytest.mark.contract
@pytest.mark.usefixtures("fake_stack")
def test_calls_in_a_loop_say_once_that_english_was_assumed(caplog: pytest.LogCaptureFixture) -> None:
    """The result holds the note each time, and the process says it once for the task."""
    languages._SAID.clear()
    spoken = Transcript(segments=(TranscriptNode(text="yes we did"),))
    results = [sl.metrics.Wer()(reference=spoken, hypothesis=spoken) for _ in range(3)]
    assert [note.language_from for r in results for note in r.language] == ["assumed"] * 3
    [said] = _said(caplog)
    assert "a call of metrics.wer" in said


@pytest.mark.logic
def test_a_task_that_takes_no_language_does_not_warn(caplog: pytest.LogCaptureFixture) -> None:
    """Nothing the caller gives `audio.embeddings` could name one, so a note on its result is not logged."""
    languages._SAID.clear()
    note = LanguageNote(backend="b", language_from="assumed", languages=("en",))
    languages.warn_of_call("audio.embeddings", (note,))
    assert _said(caplog) == []
    languages.warn_of_call("audio.align", (note,))
    assert len(_said(caplog)) == 1


@pytest.mark.logic
@pytest.mark.parametrize("error", [OSError("gone"), ValueError("no JSON"), KeyError("counts")])
def test_results_are_returned_when_the_unread_answers_cannot_be_counted(
    error: Exception, caplog: pytest.LogCaptureFixture
) -> None:
    """A store that cannot be read costs the notice, not the results of the run, and a warning says so."""
    ended = _Unreadable(error)
    assert cast(object, facade._ended(cast(Run, ended))) is ended
    [said] = [r.getMessage() for r in caplog.records]
    assert "were not counted" in said and str(error) in said
