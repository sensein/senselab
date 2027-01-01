"""The diagram of each packaged pipeline: every step has a plain name, and the arrows follow the wires."""

from pathlib import Path

import numpy
import pytest
from senselab._api.describe import built_pipelines
from senselab._api.information.diagrams import DIAGRAMS
from senselab.reference._diagram import EACH, flowchart, provenance, ran_flowchart
from senselab_core.kernel.dataset import Dataset
from senselab_core.kernel.graph import Graph
from senselab_core.kernel.signals import Audio

import senselab as sl


def _pipeline() -> sl.Pipeline:
    """A sound mixed to one channel, then resampled, with both given."""
    pipeline = sl.Pipeline("demo")
    mono = pipeline.add(sl.signal.Channels(op="mean"), id="mono", series=pipeline.input("audio", "Audio"))
    rate = pipeline.add(sl.signal.Resample(target_rate=16000), id="rate", series=mono.out.channels)
    pipeline.output(sound=rate.out.series, first=mono.out.channels)
    return pipeline


def _graph() -> Graph:
    return _pipeline().graph()


NAMES = {"input.audio": "In", "mono": "Mix", "rate": "Rate", "output.sound": "Out", "output.first": "Out"}


@pytest.mark.contract
def test_every_packaged_pipeline_has_a_diagram_that_names_each_step() -> None:
    """A step added to a pipeline, or taken out, fails here until its diagram has a plain name for it."""
    built = dict(built_pipelines())
    assert set(DIAGRAMS) == set(built)
    for name, pipeline in built.items():
        drawn = flowchart(pipeline.graph(), DIAGRAMS[name], name)
        assert all(f'"{said}"' in drawn for said in DIAGRAMS[name].values())


@pytest.mark.logic
def test_places_of_one_name_are_one_box_and_a_shortcut_is_left_out() -> None:
    """Both outputs are one box, reached through the last step only, as the wire from the first adds nothing."""
    assert flowchart(_graph(), NAMES, "demo").splitlines() == [
        "flowchart TB",
        "  accTitle: The steps of demo",
        '  s0(["In"])',
        '  s1["Mix"]',
        '  s2["Rate"]',
        '  s3(["Out"])',
        "  s0 --> s1",
        "  s1 --> s2",
        "  s2 --> s3",
    ]
    together = flowchart(_graph(), {**NAMES, "rate": "Mix"}, "demo")
    assert "  s1 --> s1" not in together and "  s0 --> s1" in together and "  s1 --> s2" in together


@pytest.mark.contract
def test_a_step_run_for_each_piece_says_so() -> None:
    """The step that runs once per window of a video is reached by an arrow with those words."""
    built = dict(built_pipelines())
    assert f"-->|{EACH}| " in flowchart(
        built["localize_events"].graph(), DIAGRAMS["localize_events"], "localize_events"
    )


@pytest.mark.logic
@pytest.mark.parametrize(
    ("names", "said"),
    [
        ({k: v for k, v in NAMES.items() if k != "rate"}, "rate"),
        ({**NAMES, "gone": "Gone"}, "gone"),
        ({**NAMES, "rate": 'The "rate"'}, "double quote"),
    ],
)
def test_names_that_do_not_fit_the_graph_are_refused(names: dict[str, str], said: str) -> None:
    """A missing step, one that is gone, and a quote that would break the diagram are each named."""
    with pytest.raises(ValueError, match=said):
        flowchart(_graph(), names, "demo")


@pytest.mark.contract
def test_the_provenance_of_a_run_is_drawn_with_the_boxes_of_its_plan(tmp_path: Path) -> None:
    """Two recordings run each step twice; the run has the arrows of the plan, and its boxes name the tools."""
    noise = numpy.random.default_rng(0).normal(scale=0.1, size=(2, 2, 32000)).astype(numpy.float32)
    given = [{"id": str(n), "inputs": {"audio": Audio.from_array(sound, 32000)}} for n, sound in enumerate(noise)]
    with sl.use(store=tmp_path / "store"):
        made = provenance(sl.run(_pipeline(), sl.Dataset.from_records(given)))
    assert made["steps"] == {
        "mono": {"task": "signal.channels", "model": None, "runs": 2},
        "rate": {"task": "signal.resample", "model": None, "runs": 2},
    }
    planned, ran = (flowchart(_graph(), NAMES, "demo"), ran_flowchart(made, NAMES, "demo"))
    assert [line for line in ran.splitlines() if "-->" in line] == [
        line for line in planned.splitlines() if "-->" in line
    ]
    assert '  s1["Mix<br/><small>signal.channels, 2 times</small>"]' in ran and '  s3(["Out"])' in ran


@pytest.mark.logic
def test_a_box_of_a_run_names_its_model_and_a_step_that_did_not_run_has_none() -> None:
    """The model is given by the last part of its id, and a place the diagram does not name is refused."""
    step = {"task": "audio.speech_to_text", "model": 'org/Model-1.5"]', "runs": 1}
    arrows = [["input.audio", "mono"], ["mono", "output.first"]]
    made = {"steps": {"mono": step}, "arrows": arrows}
    drawn = ran_flowchart(made, NAMES, "demo")
    assert '"Mix<br/><small>audio.speech_to_text</small><br/><small>Model-1.5</small>"' in drawn and "Rate" not in drawn
    turned = {**made, "arrows": arrows[::-1]}
    assert ran_flowchart(turned, NAMES, "demo") == drawn
    with pytest.raises(ValueError, match="gone"):
        ran_flowchart({"steps": {"gone": step}, "arrows": []}, NAMES, "demo")


def _recordings(*sounds: numpy.ndarray) -> Dataset:
    """A record for each of `sounds`, of id its position."""
    return sl.Dataset.from_records(
        [{"id": str(n), "inputs": {"audio": Audio.from_array(sound, 32000)}} for n, sound in enumerate(sounds)]
    )


def _sound(seed: int) -> numpy.ndarray:
    return numpy.random.default_rng(seed).normal(scale=0.1, size=(2, 32000)).astype(numpy.float32)


@pytest.mark.contract
def test_a_run_answered_from_the_store_is_drawn_with_its_own_steps(tmp_path: Path) -> None:
    """The entries were first stored by a pipeline of other step names; the run is drawn with its own."""
    other = sl.Pipeline("other")
    first = other.add(sl.signal.Channels(op="mean"), id="other_a", series=other.input("audio", "Audio"))
    second = other.add(sl.signal.Resample(target_rate=16000), id="other_b", series=first.out.channels)
    other.output(sound=second.out.series, first=first.out.channels)
    with sl.use(store=tmp_path / "store"):
        sl.run(other, _recordings(_sound(0))).outputs("sound")
        results = sl.run(_pipeline(), _recordings(_sound(0)))
        results.outputs("sound")
        made = provenance(results)
    assert set(made["steps"]) == {"mono", "rate"}
    assert {place for arrow in made["arrows"] for place in arrow} == set(NAMES)


@pytest.mark.contract
def test_two_records_of_the_same_sound_count_as_two_runs(tmp_path: Path) -> None:
    """The records share their entries, and each ran its own jobs."""
    with sl.use(store=tmp_path / "store"):
        made = provenance(sl.run(_pipeline(), _recordings(_sound(0), _sound(0))))
    assert {place: step["runs"] for place, step in made["steps"].items()} == {"mono": 2, "rate": 2}


@pytest.mark.logic
def test_what_a_record_says_of_a_step_cannot_end_a_label() -> None:
    """The task keeps the characters of a name, and the number of runs is a number."""
    step = {"task": 'audio.diarize"]<b>', "model": None, "runs": "2"}
    drawn = ran_flowchart({"steps": {"mono": step}, "arrows": []}, NAMES, "demo")
    assert '"Mix<br/><small>audio.diarizeb, 2 times</small>"' in drawn
    with pytest.raises(ValueError, match="invalid literal"):
        ran_flowchart({"steps": {"mono": {**step, "runs": '"]'}}, "arrows": []}, NAMES, "demo")
