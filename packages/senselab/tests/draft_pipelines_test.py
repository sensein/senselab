"""The draft pipelines that have no packaged counterpart: `mask_all` and `masked_activity`."""

from pathlib import Path
from typing import Any

import pytest
from names_heard_fixture import HEARD, LASTS_S
from pipeline_fixture import every_step, names_heard, recording
from senselab._api.call import ApiError
from senselab.pipelines.draft.mask_all import mask_all
from senselab.pipelines.draft.masked_activity import masked_activity
from senselab.pipelines.draft.speech_pii import speech_pii
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.graph import TaskNode
from senselab_core.kernel.pipeline import PipelineError
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form
from senselab_core.testing.synth_video import synth_video

import senselab as sl

__all__ = ["every_step", "names_heard"]
pytestmark = pytest.mark.logic
PAD_S = 0.1


@pytest.mark.usefixtures("names_heard")
def test_a_name_that_only_one_model_heard_is_masked(tmp_path: Path) -> None:
    """Each of two models hears another name; both are masked in each recording, over a dataset and in a call."""
    for name in ("a", "b"):
        recording(tmp_path / "r" / f"{name}.wav")
    both = mask_all.with_params(pad_s=PAD_S, expand_to_neighbors=False)
    results = sl.run(both, sl.Dataset.files(tmp_path / "r"))
    assert not results.failures
    expected = [(at - PAD_S, at + LASTS_S + PAD_S) for _, at in HEARD.values()]
    over: dict[str, Any] = results.outputs("masked")
    for given in (*map(from_wire_form, over.values()), both(tmp_path / "r" / "a.wav").masked):
        assert isinstance(given, Intervals)
        assert [t / 1e9 for t in given.start_ns] == pytest.approx([start for start, _ in expected])
        assert [t / 1e9 for t in given.end_ns] == pytest.approx([end for _, end in expected])
    alone = both(tmp_path / "r" / "a.wav", recognizers=next(iter(HEARD)))
    assert len(alone.masked.start_ns) == 1


@pytest.mark.usefixtures("every_step")
def test_settings_reach_the_pipelines_inside(tmp_path: Path) -> None:
    """`masked_activity` runs on a video, and gives its settings to `speech_pii`."""
    video = synth_video(tmp_path / "v.avi", frames=4)
    toned = masked_activity.with_params(pad_s=0.25, fill="bleep", bleep_hz=1000.0)
    [redact] = [n for n in toned.write().graph.nodes if isinstance(n, TaskNode) and n.id == "speech_pii__redact"]
    assert {"pad_s": 0.25, "fill": "bleep", "bleep_hz": 1000.0}.items() <= dict(redact.params).items()
    result = toned(video)
    assert {name: origin.step for name, origin in result.origins.items()} == {
        "audio": "speech_pii__redact",
        "masked": "speech_pii__redact",
        "voice": "voice_activity__spans",
    }


def test_an_unknown_recognizer_is_named_with_its_own_pipeline() -> None:
    """The error says which pipeline has the setting."""
    with pytest.raises(PipelineError, match=r"pipelines\.draft\.mask_all\.recognizers: "):
        mask_all.with_params(recognizers="nobody/model").write()


def test_an_aligner_that_replaces_the_words_is_refused() -> None:
    """As by the packaged `speech_pii`: names would not be found, and would stay in the sound."""
    [replacing, *_] = [m for b in REGISTRY.backends("audio.align") if b.replaces_text for m in b.models]
    with pytest.raises(PipelineError, match="names would not be found"):
        speech_pii.with_params(align_model=replacing).write()


def test_a_setting_without_a_default_must_be_given(tmp_path: Path) -> None:
    """The message names it, before anything is read."""

    @sl.pipeline
    def louder(audio: Audio, *, gain: float) -> Any:  # noqa: ANN401, ARG001
        return {"turns": sl.audio.diarize(audio).turns}

    with pytest.raises(ApiError, match="missing a required keyword-only argument: 'gain'"):
        louder(tmp_path / "none.wav")


def test_the_drafts_are_not_listed_as_packaged() -> None:
    """`packaged_pipelines` has the finished ones only."""
    assert "draft" not in {found["name"] for found in sl.packaged_pipelines()}
