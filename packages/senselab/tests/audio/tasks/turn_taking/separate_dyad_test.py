"""`audio.separate_dyad`: one channel per speaker of a mix, under a smooth mask of the speaker's turns."""

from typing import Any

import numpy
import pytest
import turn_taking_fixture as fx
from hypothesis import given, settings
from hypothesis import strategies as st
from senselab.audio.tasks.turn_taking import dyad
from senselab.signal.tasks import series
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio, RegularGroup, audio_channels
from senselab_core.kernel.time import TimeAnchor
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_worker.faults import ContentFault

RATE = 1000
RAMP_S = 0.01
RAMP = 10


def _mix(samples: numpy.ndarray, channels: int = 1) -> Audio:
    x = numpy.tile(numpy.asarray(samples, dtype=numpy.float32), (channels, 1))
    group = RegularGroup(channels=audio_channels(channels), sampling_rate=RATE, data=x)
    audio: Audio = series.recording_of(Audio, group, TimeAnchor(clock_id=fx.CLOCK, absolute_start_ns=None))
    return audio


def _separated(turns: Intervals, frames: int = 1000, **params: Any) -> tuple[tuple[str, ...], numpy.ndarray]:  # noqa: ANN401
    """Return the channel names and samples made of a mix of ones, whose samples are then the masks."""
    out = fx.run(dyad, {"audio": _mix(numpy.ones(frames)), "turns": turns}, {"ramp_s": RAMP_S, **params})["audio"]
    assert out.anchor.clock_id == fx.CLOCK and out.sampling_rate == RATE
    return tuple(c.name for c in out.channels), numpy.asarray(series.samples_of(out))


@pytest.mark.logic
def test_each_channel_is_the_mix_inside_its_speaker_s_turns_and_ramps_out_of_them() -> None:
    """A mask is 1 in a turn, falls by a raised cosine over the ramp on both sides and is 0 beyond it."""
    names, x = _separated(fx.intervals(("a", 0.1, 0.3), ("b", 0.5, 0.8)))
    assert names == ("a", "b") and x.shape == (2, 1000)
    ramp = 0.5 - 0.5 * numpy.cos(numpy.pi * numpy.arange(1, RAMP + 1) / (RAMP + 1))
    for channel, (first, stop) in enumerate(((100, 300), (500, 800))):
        assert (x[channel, first:stop] == 1).all()
        assert numpy.allclose(x[channel, first - RAMP : first], ramp, atol=1e-6)
        assert numpy.allclose(x[channel, stop : stop + RAMP], ramp[::-1], atol=1e-6)
        assert not x[channel, : first - RAMP].any() and not x[channel, stop + RAMP :].any()


@pytest.mark.logic
def test_overlapped_speech_is_in_both_channels() -> None:
    """Where both speak each channel holds the whole mix: masking removes nothing inside a turn."""
    _, x = _separated(fx.intervals(("a", 0.1, 0.4), ("b", 0.3, 0.6)))
    assert (x[:, 300:400] == 1).all()


@pytest.mark.logic
def test_the_two_speakers_with_most_speech_come_in_order_of_their_first_turn() -> None:
    """A third speaker with less speech is left out; the first to speak is the first channel."""
    turns = fx.intervals(("late", 0.5, 0.95), ("short", 0.0, 0.05), ("early", 0.1, 0.3))
    assert _separated(turns)[0] == ("early", "late")


@pytest.mark.logic
def test_given_speakers_choose_the_channels_and_their_order() -> None:
    """`speakers` names the channels, a third speaker's included, in the order given."""
    turns = fx.intervals(("a", 0.0, 0.4), ("b", 0.4, 0.8), ("c", 0.8, 0.9))
    names, x = _separated(turns, speakers=["c", "a"])
    assert names == ("c", "a") and x[0, 850] == 1 and x[1, 200] == 1


@pytest.mark.logic
def test_integer_labels_name_channels_by_their_digits() -> None:
    """Turns labelled by integers give channels named by the same digits."""
    assert _separated(fx.intervals((0, 0.0, 0.4), (1, 0.4, 0.8)))[0] == ("0", "1")


@pytest.mark.logic
@pytest.mark.parametrize(
    ("turns", "params", "text"),
    [
        (fx.intervals(("a", 0.0, 0.4)), {}, "two speakers"),
        (fx.intervals(), {}, "two speakers"),
        (fx.intervals(("a", 0.0, 0.4), ("b", 0.4, 0.8)), {"speakers": ["a", "z"]}, "no turn"),
    ],
    ids=["one speaker", "no turn", "unknown speaker"],
)
def test_turns_that_hold_no_dyad_are_a_content_fault(turns: Intervals, params: dict[str, Any], text: str) -> None:
    """Fewer than two speakers, or a named speaker with no turn, fails the item."""
    with pytest.raises(ContentFault, match=text):
        _separated(turns, **params)


@pytest.mark.logic
def test_a_turn_past_the_audio_is_cut_at_its_end() -> None:
    """A turn running past the end fills the channel to its last sample; one wholly past it adds nothing."""
    _, x = _separated(fx.intervals(("a", 0.0, 0.4), ("b", 0.9, 1.4), ("a", 1.0, 2.0)))
    assert (x[1, 900:] == 1).all() and not x[0, 400 + RAMP :].any()


@pytest.mark.logic
def test_a_recording_of_several_channels_is_refused() -> None:
    """The mix is one channel; the fault names the task that gives one."""
    turns = fx.intervals(("a", 0.0, 0.4), ("b", 0.4, 0.8))
    with pytest.raises(ContentFault, match="signal.channels"):
        fx.run(dyad, {"audio": _mix(numpy.ones(1000), channels=2), "turns": turns}, {})


@pytest.mark.logic
@pytest.mark.parametrize("speakers", [["a"], ["a", "a"], ["a", "b", "c"]])
def test_speakers_are_two_distinct_labels(speakers: list[str]) -> None:
    """`speakers` that are not a pair of distinct labels are refused before anything runs."""
    with pytest.raises(ValueError, match="speakers"):
        dyad.SeparateDyadParams.model_validate({"speakers": speakers})


@pytest.mark.logic
@settings(deadline=None)
@given(
    turns=st.lists(st.tuples(st.integers(0, 199), st.integers(1, 80)), min_size=1, max_size=8),
    ramp=st.integers(0, 60),
)
def test_a_mask_is_the_largest_gain_any_turn_gives_a_sample(turns: list[tuple[int, int]], ramp: int) -> None:
    """The gain of a sample is that of its distance to the nearest turn, whatever turns overlap or touch."""
    starts = numpy.array([a for a, _ in turns])
    stops = numpy.minimum(starts + numpy.array([n for _, n in turns]), 200)
    gain = dyad.turn_gain(starts, stops, 200, ramp)
    at = numpy.arange(200)
    away = numpy.min(
        [numpy.maximum(numpy.maximum(a - at, at - b + 1), 0) for a, b in zip(starts, stops, strict=True)], axis=0
    )
    want = numpy.where(away > ramp, 0.0, 0.5 + 0.5 * numpy.cos(numpy.pi * away / (ramp + 1)))
    assert gain.dtype == numpy.float32 and numpy.allclose(gain, want, atol=1e-6)


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in fx.names(
            contract_cases(REGISTRY, lock_records=packaged_lock_records("senselab")), "audio.separate_dyad"
        )
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()
