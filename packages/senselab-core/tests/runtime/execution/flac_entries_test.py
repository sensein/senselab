"""The samples of a sound are FLAC in a store entry, and come back equal to the bit."""

import tracemalloc
from typing import Any

import numpy
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from senselab_core.kernel.signals import Accelerometry, Audio, ChannelInfo, RegularGroup, RegularRecording
from senselab_core.kernel.wire import wire_form
from senselab_core.runtime import flac_entries, pcm
from senselab_core.runtime.store import output_identity

pytestmark = pytest.mark.logic


def _form(samples: numpy.ndarray, rate: float = 8000.0) -> Any:  # noqa: ANN401 - a wire form
    return wire_form(Audio.from_array(pcm.held(samples.astype(numpy.float32)).samples, rate))


def _group(form: Any) -> Any:  # noqa: ANN401 - a wire form's one group
    [group] = form["groups"].values()
    return group


def _noise(channels: int, frames: int, seed: int = 0) -> numpy.ndarray:
    return numpy.random.default_rng(seed).uniform(-1, 1, (channels, frames))


@settings(max_examples=60, deadline=None)
@given(
    channels=st.integers(1, 8),
    frames=st.integers(1, 40),
    power=st.integers(-149, 127),
    seed=st.integers(0, 2**32 - 1),
    rate=st.sampled_from([1.0, 8000.0, 44_100.0, 96_000.0, 192_000.0]),
)
def test_the_samples_come_back_equal(channels: int, frames: int, power: int, seed: int, rate: float) -> None:
    """Sound of any level, from the smallest float32 numbers to the largest, is the same array with one identity."""
    form = _form(_noise(channels, frames, seed) * 2.0**power, rate)
    entry = flac_entries.as_entry({"audio": form})
    held = _group(entry["audio"])["data"]
    assert held["flac"].startswith(b"fLaC") and (held["format"], held["frames"]) == (flac_entries.FORMAT, frames)
    back = flac_entries.resolved(entry)
    read, was = _group(back["audio"])["data"], _group(form)["data"]
    assert read.dtype == was.dtype and read.shape == was.shape and read.tobytes() == was.tobytes()
    assert output_identity(back) == output_identity({"audio": form})


def test_sound_longer_than_a_block_in_a_list_comes_back_equal() -> None:
    """Every sound of a list is held so, over the ends of the blocks it is read and written in."""
    forms = [_form(_noise(2, pcm.BLOCK * 2 + 3, seed) * 0.5) for seed in range(2)]
    back = flac_entries.resolved(flac_entries.as_entry({"clips": forms}))["clips"]
    for read, was in zip(back, forms, strict=True):
        numpy.testing.assert_array_equal(_group(read)["data"], _group(was)["data"])


def test_sound_of_a_16_bit_file_takes_less_room() -> None:
    """The empty bits of 16-bit numbers cost nothing: noise at that depth is about half of its float32 array."""
    group = _group(_form(numpy.rint(_noise(1, 50_000) * 2**15 * 0.9) / 2**15))
    form = {**_form(numpy.zeros((1, 1))), "groups": {Audio.GROUP: group}}
    held = _group(flac_entries.as_entry({"audio": form})["audio"])["data"]
    assert len(held["flac"]) < 0.52 * group["data"].nbytes


def test_no_second_copy_of_the_sound_is_held() -> None:
    """Writing adds the FLAC and some blocks to the caller's array, and reading some blocks to the array it gives."""
    form = _form(_noise(1, pcm.BLOCK * 60))
    blocks = 8 * pcm.BLOCK * numpy.dtype(numpy.float64).itemsize
    tracemalloc.start()
    try:
        entry = flac_entries.as_entry({"audio": form})
        written = tracemalloc.get_traced_memory()[1]
        tracemalloc.reset_peak()
        before = tracemalloc.get_traced_memory()[0]
        flac_entries.resolved(entry)
        read = tracemalloc.get_traced_memory()[1] - before
    finally:
        tracemalloc.stop()
    spare = 1.13  # invariant: a growing buffer has room for an eighth more than it holds
    assert written < spare * len(_group(entry["audio"])["data"]["flac"]) + blocks
    assert read < _group(form)["data"].nbytes + blocks


_MOVEMENT = RegularGroup(
    channels=(ChannelInfo(name="x", type="accel", units="g"),),
    sampling_rate=100.0,
    data=_noise(1, 20).astype(numpy.float32),
)


@pytest.mark.parametrize(
    "form",
    [
        _form(_noise(9, 20)),
        _form(_noise(1, 20), 8000.5),
        _form(_noise(1, 20), 2.0**40),
        wire_form(RegularRecording.from_group(Audio.from_array(_noise(1, 20).astype(numpy.float32), 8000).group)),
        wire_form(Accelerometry.from_group(_MOVEMENT)),
    ],
    ids=["nine channels", "a rate with a fraction", "a rate above any file's", "a level", "movement"],
)
def test_what_flac_cannot_hold_or_is_no_sound_stays_an_array(form: Any) -> None:  # noqa: ANN401 - a wire form
    """It is held as it was, and read as it was."""
    entry = flac_entries.as_entry({"audio": form, "other": 3})
    assert isinstance(_group(entry["audio"])["data"], numpy.ndarray)
    assert output_identity(flac_entries.resolved(entry)) == output_identity({"audio": form, "other": 3})


def test_sound_that_is_not_rounded_is_refused() -> None:
    """Samples that FLAC would change never reach a store."""
    form = wire_form(Audio.from_array((_noise(1, 50) / 3).astype(numpy.float32), 8000))
    with pytest.raises(ValueError, match="not rounded"):
        flac_entries.as_entry({"audio": form})


def test_a_later_form_is_not_read_as_this_one() -> None:
    """An entry of a senselab with another form of it is refused by the name of that form."""
    entry = flac_entries.as_entry({"audio": _form(_noise(1, 20))})
    _group(entry["audio"])["data"]["format"] = "flac-samples@2.0"
    with pytest.raises(ValueError, match="flac-samples@2.0"):
        flac_entries.resolved(entry)
