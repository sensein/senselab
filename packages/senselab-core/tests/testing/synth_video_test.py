"""The synthetic AVI takes the frame size, rate, missing frames and sound it is asked for."""

import struct
from pathlib import Path

import numpy
import pytest
from senselab_core.testing.synth_video import AVI_FPS, sound_form, write_avi

pytestmark = pytest.mark.logic


def _index(data: bytes) -> list[tuple[bytes, int]]:
    """Return the tag and size of each entry of the file's index."""
    at = data.index(b"idx1") + 8
    return [(data[i : i + 4], struct.unpack("<I", data[i + 12 : i + 16])[0]) for i in range(at, len(data), 16)]


def test_a_frame_has_the_width_and_height_given(tmp_path: Path) -> None:
    """Each frame holds `side * height` pixels, and the default is a square of `side`."""
    wide = _index(write_avi(tmp_path / "wide.avi", frames=2, side=32, height=8).read_bytes())
    square = _index(write_avi(tmp_path / "square.avi", frames=2, side=8).read_bytes())
    assert [size for tag, size in wide if tag == b"00db"] == [32 * 8 * 3] * 2
    assert [size for tag, size in square if tag == b"00db"] == [8 * 8 * 3] * 2


def test_a_silent_file_has_no_audio_stream(tmp_path: Path) -> None:
    """Without sound there is one stream, and no audio chunk."""
    data = write_avi(tmp_path / "silent.avi", frames=3, sound=False).read_bytes()
    assert b"auds" not in data and {tag for tag, _ in _index(data)} == {b"00db"}
    assert b"auds" in write_avi(tmp_path / "sound.avi", frames=3).read_bytes()


def test_a_missing_frame_keeps_its_time_and_has_no_picture(tmp_path: Path) -> None:
    """A dropped frame is an empty chunk, so the frames after it keep their times and the sound is whole."""
    index = _index(write_avi(tmp_path / "uneven.avi", frames=4, dropped={1, 2}).read_bytes())
    assert [size > 0 for tag, size in index if tag == b"00db"] == [True, False, False, True]
    assert all(size > 0 for tag, size in index if tag == b"01wb")


def test_the_sound_has_the_rate_and_channels_given(tmp_path: Path) -> None:
    """Every channel holds the same tone, and the picture keeps its rate."""
    path = write_avi(tmp_path / "phone.avi", frames=1, fps=10, audio_rate=48000, audio_channels=2)
    _, samples = path.read_bytes().split(b"01wb", 2)[:2]
    sound = numpy.frombuffer(samples[4 : 4 + 4 * 4800], dtype="<i2").reshape(-1, 2)
    assert (sound[:, 0] == sound[:, 1]).all() and sound.any()
    assert sound_form(path) == (48000, 2) and sound_form(write_avi(tmp_path / "plain.avi", frames=1)) == (8000, 1)


def test_the_tone_is_the_one_given(tmp_path: Path) -> None:
    """Two files that differ in it alone hold other sound."""
    low, high = (write_avi(tmp_path / f"{hz}.avi", frames=2, tone_hz=hz).read_bytes() for hz in (300, 600))
    plain = write_avi(tmp_path / "plain.avi", frames=2).read_bytes()
    assert len({low, high, plain}) == 3 and len(low) == len(high)
    assert write_avi(tmp_path / "same.avi", frames=2, tone_hz=440).read_bytes() == plain


def test_a_rate_that_leaves_part_of_a_sound_sample_per_frame_is_refused(tmp_path: Path) -> None:
    """The sound of a frame is a whole number of samples."""
    write_avi(tmp_path / "slow.avi", frames=1, fps=AVI_FPS // 5)
    with pytest.raises(ValueError, match="fps"):
        write_avi(tmp_path / "bad.avi", frames=1, fps=7)
