"""Shared helpers of the `audio.enhance` workers: the residual, and the wire form of samples."""

from typing import Any

import numpy
import pytest
from senselab.audio.tasks.enhancement.common import audio_like, residual_of
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form, wire_form


@pytest.mark.logic
def test_residual_is_input_minus_enhanced_sample_by_sample() -> None:
    """`residual_of` subtracts in float32, in order, and keeps the length."""
    original = numpy.array([0.5, -0.25, 1.0, 0.0], dtype=numpy.float32)
    enhanced = numpy.array([0.25, -0.25, 0.5, 0.25], dtype=numpy.float32)
    residual = residual_of(original, enhanced)
    assert residual.dtype == numpy.float32
    assert numpy.array_equal(residual, numpy.array([0.25, 0.0, 0.5, -0.25], dtype=numpy.float32))


@pytest.mark.logic
@pytest.mark.parametrize("enhanced_size", [3, 5])
def test_residual_refuses_another_length(enhanced_size: int) -> None:
    """A model output of another length is refused, not padded or trimmed to fit."""
    with pytest.raises(ValueError, match="one length"):
        residual_of(numpy.zeros(4, dtype=numpy.float32), numpy.zeros(enhanced_size, dtype=numpy.float32))


@pytest.mark.logic
def test_residual_refuses_more_than_one_channel() -> None:
    """The residual is of one channel; a two-channel array is not one sample stream."""
    with pytest.raises(ValueError, match="one-dimensional"):
        residual_of(numpy.zeros((2, 4), dtype=numpy.float32), numpy.zeros(4, dtype=numpy.float32))


def _wire() -> dict[str, Any]:
    audio = Audio.from_array(numpy.zeros((1, 4), dtype=numpy.float32), 16_000)
    return wire_form(audio)


@pytest.mark.logic
def test_audio_like_keeps_rate_clock_and_one_channel() -> None:
    """A one-channel result round-trips as `Audio` with the input's rate and anchor."""
    out = from_wire_form(audio_like(_wire(), numpy.ones((1, 4), dtype=numpy.float32)))
    assert isinstance(out, Audio)
    assert out.sampling_rate == 16_000 and out.frames == 4 and len(out.channels) == 1


@pytest.mark.logic
def test_audio_like_names_each_channel_when_the_count_changes() -> None:
    """Two channels from a mono input get `ch0` and `ch1`, of the input channel's type and units."""
    out = from_wire_form(audio_like(_wire(), numpy.ones((2, 4), dtype=numpy.float32)))
    assert isinstance(out, Audio)
    assert [c.name for c in out.channels] == ["ch0", "ch1"]
    assert [(c.type, c.units) for c in out.channels] == [("audio", "FS")] * 2
