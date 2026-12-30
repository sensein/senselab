"""The diagram of each packaged pipeline: every step has a plain name, and the arrows follow the wires."""

import pytest
from senselab._api.describe import built_pipelines
from senselab._api.information.diagrams import DIAGRAMS
from senselab.reference._diagram import EACH, flowchart
from senselab_core.kernel.graph import Graph

import senselab as sl


def _graph() -> Graph:
    """A sound mixed to one channel, resampled, and mixed again with the first copy still read by the last step."""
    pipeline = sl.Pipeline("demo")
    mono = pipeline.add(sl.signal.Channels(op="mean"), id="mono", series=pipeline.input("audio", "Audio"))
    rate = pipeline.add(sl.signal.Resample(target_rate=16000), id="rate", series=mono.out.channels)
    pipeline.output(sound=rate.out.series, first=mono.out.channels)
    return pipeline.graph()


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
