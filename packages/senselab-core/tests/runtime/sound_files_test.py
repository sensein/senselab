"""Sound written to a file: FLAC of 16 or 24 bits, WAV for what FLAC cannot hold, and nothing changed in silence."""

import io
from pathlib import Path
from typing import Any, Literal

import numpy
import pytest
import soundfile
from senselab_core.kernel.signals import Audio, RegularRecording
from senselab_core.kernel.wire import wire_form
from senselab_core.runtime import pcm, sound_files
from senselab_core.runtime.audio_io import READER, open_audio
from senselab_core.runtime.sound_files import AudioWriteReport, prepared, write_audio

STEP_24 = 2.0**-23
pytestmark = pytest.mark.logic


def _noise(frames: int, channels: int = 1, rate: float = 16_000, scale: float = 0.1) -> Audio:
    samples = numpy.random.default_rng(0).normal(0, scale, (channels, frames)).clip(-0.99 * 10 * scale, 9.9 * scale)
    return Audio.from_array(samples.astype(numpy.float32), float(rate))


def _whole(frames: int, channels: int = 1, rate: float = 16_000) -> Audio:
    """Return noise of 16-bit numbers, with the lowest and the highest there is."""
    samples = numpy.random.default_rng(0).integers(-(2**15), 2**15, (channels, frames), dtype=numpy.int16)
    samples[:, 0], samples[:, -1] = -(2**15), 2**15 - 1
    return Audio.from_array(samples, float(rate))


def _read(path: Path) -> numpy.ndarray:
    return open_audio(path).read(reader=READER)


@pytest.mark.parametrize("rate", [8_000, 11_025, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000, 96_000, 192_000])
@pytest.mark.parametrize("channels", range(1, 9))
def test_flac_holds_16_bit_sound_as_it_is_and_decimals_to_half_a_step(tmp_path: Path, rate: int, channels: int) -> None:
    """At every rate and channel count, sound of 16-bit numbers reads back equal, and the report of the rest is true."""
    whole, noise = _whole(3_000, channels, rate), _noise(3_000, channels, rate)
    report = write_audio(whole, tmp_path / "whole.flac")
    assert (report.format, report.subtype, report.gain, report.moved) == ("FLAC", "PCM_16", 1.0, 0.0)
    numpy.testing.assert_array_equal(_read(tmp_path / "whole.flac"), whole.read())
    info = soundfile.info(tmp_path / "whole.flac")
    assert (info.samplerate, info.channels, info.frames, info.subtype) == (rate, channels, 3_000, "PCM_16")

    report = write_audio(noise, tmp_path / "noise.flac")
    moved = float(numpy.abs(_read(tmp_path / "noise.flac").astype(float) - noise.read().astype(float)).max())
    assert report.subtype == "PCM_24" and 0 < report.moved <= STEP_24 / 2 and report.moved == moved


def test_a_16_bit_file_is_written_as_16_bits(tmp_path: Path) -> None:
    """A sound read from a 16-bit file is of 16-bit numbers, and one of a 24-bit file is kept exactly in 24."""
    for subtype in ("PCM_16", "PCM_24"):
        source = tmp_path / f"{subtype}.wav"
        soundfile.write(source, _noise(5_000).read().T, 16_000, subtype=subtype)
        report = write_audio(open_audio(source), tmp_path / f"{subtype}.flac")
        assert (report.subtype, report.moved) == (subtype, 0.0)
        numpy.testing.assert_array_equal(_read(tmp_path / f"{subtype}.flac"), _read(source))


def test_a_long_sound_is_rounded_block_by_block(tmp_path: Path) -> None:
    """What is found of a sound longer than a block is of all of it: one late decimal, or one late peak."""
    frames = 3 * pcm.BLOCK + 5
    samples = numpy.array(_whole(frames).read())
    samples[0, -2] = 2.0**-20
    assert write_audio(Audio.from_array(samples, 16_000.0), tmp_path / "a.flac").subtype == "PCM_24"
    numpy.testing.assert_array_equal(_read(tmp_path / "a.flac"), samples)
    samples[0, -2] = 1.5
    with pytest.raises(ValueError, match="peak 1.5"):
        write_audio(Audio.from_array(samples, 16_000.0), tmp_path / "b.flac")


def _loud() -> Audio:
    return Audio.from_array(numpy.array([[0.25, -2.0, 1.5, 1.0]], dtype=numpy.float32), 16_000.0)


def test_sound_above_full_scale_is_refused_and_no_file_is_left(tmp_path: Path) -> None:
    """By default the message says how much is above, and what to pass."""
    with pytest.raises(ValueError, match=r"50% of the samples of 'a.flac'.*peak 2.*'normalize'.*'warn'"):
        write_audio(_loud(), tmp_path / "a.flac")
    assert list(tmp_path.iterdir()) == []


def test_sound_above_full_scale_is_scaled_or_cut_off_when_asked(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """`normalize` gives the gain that undoes it, `warn` cuts off; both say so, and the report has the numbers."""
    report = write_audio(_loud(), tmp_path / "n.flac", out_of_range="normalize")
    assert report[3:6] == (2.0, 0.5, 0.5) and "multiplied by 0.5" in caplog.text
    numpy.testing.assert_allclose(_read(tmp_path / "n.flac") / report.gain, _loud().read(), atol=2 * STEP_24)
    report = write_audio(_loud(), tmp_path / "w.flac", out_of_range="warn")
    assert report[3:] == (2.0, 0.5, 1.0, 1.0) and "cut off" in caplog.text
    numpy.testing.assert_array_equal(_read(tmp_path / "w.flac"), [[0.25, -1.0, 1 - STEP_24, 1 - STEP_24]])
    with pytest.raises(ValueError, match="out_of_range is one of"):
        write_audio(_loud(), tmp_path / "x.flac", out_of_range="clip")  # type: ignore[arg-type]


def test_full_scale_itself_moves_by_one_step_and_the_report_says_so(tmp_path: Path) -> None:
    """The highest whole number is one step below 1; -1 is one."""
    report = write_audio(Audio.from_array(numpy.array([1.0, -1.0], numpy.float32), 8_000.0), tmp_path / "a.flac")
    assert (report.peak, report.out_of_range_fraction, report.moved) == (1.0, 0.0, STEP_24)


def test_sound_that_is_no_number_or_has_no_sample_is_refused(tmp_path: Path) -> None:
    """NaN and infinity cannot be held in an `Audio`; a file that has them, or no sample at all, is refused."""
    for name, samples in (("nan", [0.1, numpy.nan]), ("inf", [0.1, numpy.inf]), ("empty", [])):
        source = tmp_path / f"{name}.wav"
        soundfile.write(source, numpy.array(samples, dtype=numpy.float32), 16_000, subtype="FLOAT")
        with pytest.raises(ValueError, match="no samples" if name == "empty" else "finite"):
            write_audio(open_audio(source), tmp_path / f"{name}.flac")
        assert not (tmp_path / f"{name}.flac").exists()
    with pytest.raises(ValueError, match="finite"):
        pcm.measure(numpy.array([[numpy.nan]]))


@pytest.mark.parametrize(("channels", "rate"), [(9, 16_000), (1, 700_000)])
def test_what_flac_cannot_hold_is_written_as_wav_only_when_asked(tmp_path: Path, channels: int, rate: int) -> None:
    """The refusal names WAV; a WAV holds decimals above full scale as they are, and 16-bit numbers in 16 bits."""
    loud = _noise(100, channels, rate, scale=1.0)
    with pytest.raises(ValueError, match=rf"FLAC cannot hold {channels} channels at {rate} Hz.*\.wav"):
        write_audio(loud, tmp_path / "a.flac")
    report = write_audio(loud, tmp_path / "a.wav")
    assert (report.format, report.subtype, report.gain, report.moved) == ("WAV", "FLOAT", 1.0, 0.0)
    assert report.peak > 1 and report.out_of_range_fraction > 0
    numpy.testing.assert_array_equal(_read(tmp_path / "a.wav"), loud.read())
    whole = _whole(100, channels, rate)
    assert write_audio(whole, tmp_path / "b.wav").subtype == "PCM_16"
    numpy.testing.assert_array_equal(_read(tmp_path / "b.wav"), whole.read())


def test_a_name_that_asks_for_another_format_is_refused(tmp_path: Path) -> None:
    """WAV is for what FLAC cannot hold, and no other format is written."""
    for name, said in (("a.wav", "FLAC can hold"), ("a.mp3", "written as FLAC"), ("a", "written as FLAC")):
        with pytest.raises(ValueError, match=said):
            write_audio(_noise(10), tmp_path / name)
    with pytest.raises(ValueError, match="whole rate"):
        write_audio(_noise(10, rate=8000.5), tmp_path / "a.flac")


def test_a_wav_holds_less_than_4_gigabytes() -> None:
    """A WAV states its size in 32 bits, which 2**30 floats and their header are above; 16-bit numbers take half."""
    assert not sound_files.wav_holds(2**30, "FLOAT") and sound_files.wav_holds(2**30, "PCM_16")
    assert sound_files.wav_holds(2**30 - 2**10, "FLOAT") and not sound_files.wav_holds(2**31, "PCM_16")


def test_a_file_that_is_there_is_kept_unless_asked(tmp_path: Path) -> None:
    """A name taken and a folder that is missing are refused; `replace` writes over the file."""
    path = tmp_path / "a.flac"
    write_audio(_whole(10), path)
    before = path.read_bytes()
    with pytest.raises(FileExistsError, match="replace=True"):
        write_audio(_whole(20), path)
    assert path.read_bytes() == before
    write_audio(_whole(20), path, replace=True)
    assert soundfile.info(path).frames == 20  # noqa: PLR2004
    with pytest.raises(FileNotFoundError, match="no folder"):
        write_audio(_whole(10), tmp_path / "none" / "a.flac")


def test_a_folder_is_never_replaced(tmp_path: Path) -> None:
    """A folder with the name of the file, or a file where its folder should be, stops the write; both are kept."""
    (tmp_path / "a.flac").mkdir()
    (tmp_path / "a.flac" / "kept").write_text("x")
    for replace in (True, False):
        with pytest.raises(IsADirectoryError, match="is a folder"):
            write_audio(_whole(10), tmp_path / "a.flac", replace=replace)
    assert (tmp_path / "a.flac" / "kept").read_text() == "x"


@pytest.mark.parametrize("name", ["é" * 100, "a\\b", "a\nb"])
def test_a_name_that_cannot_be_written_is_refused_before_the_sound_is_read(tmp_path: Path, name: str) -> None:
    """The check knows the name of the temporary file too, which is longer than the file's own."""
    with pytest.raises(ValueError, match="path component|longer than|not a name"):
        prepared(_whole(10), tmp_path / f"{name}.flac", out_of_range="raise", replace=False)


@pytest.mark.parametrize("bits", [16, 24])
def test_a_bit_depth_is_taken_when_asked(tmp_path: Path, bits: Literal[16, 24]) -> None:
    """Decimals are rounded to the bits asked for and the report says by how much; 16-bit numbers fit both exactly."""
    report = write_audio(_noise(3_000), tmp_path / "a.flac", bits=bits)
    moved = float(numpy.abs(_read(tmp_path / "a.flac").astype(float) - _noise(3_000).read().astype(float)).max())
    assert report.subtype == f"PCM_{bits}" and 0 < report.moved == moved <= 2.0**-bits
    whole = write_audio(_whole(100), tmp_path / "w.flac", bits=bits)
    assert (whole.subtype, whole.moved) == (f"PCM_{bits}", 0.0)
    loud = _noise(100, channels=9, scale=1.0)
    with pytest.raises(ValueError, match="above full scale"):
        write_audio(loud, tmp_path / "b.wav", bits=bits)
    assert write_audio(loud, tmp_path / "b.wav", bits=bits, out_of_range="normalize").subtype == f"PCM_{bits}"


def test_a_choice_that_is_none_is_refused(tmp_path: Path) -> None:
    """For WAV of decimals too, where no range has to be kept."""
    loud = _noise(100, channels=9, scale=1.0)
    with pytest.raises(ValueError, match="out_of_range is one of"):
        write_audio(loud, tmp_path / "a.wav", out_of_range="clip")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bits is 16, 24 or None"):
        write_audio(loud, tmp_path / "a.wav", bits=32)  # type: ignore[arg-type]


def test_sound_just_above_full_scale_shows_that_it_is(tmp_path: Path) -> None:
    """The peak in the message is not rounded to 1."""
    just = numpy.nextafter(numpy.float32(1), numpy.float32(2))
    with pytest.raises(ValueError, match=r"peak 1\.0000001"):
        write_audio(Audio.from_array(numpy.array([just]), 16_000.0), tmp_path / "a.flac")


def test_a_rate_no_file_can_state_is_refused(tmp_path: Path) -> None:
    """The highest rate a file is written with is that of a 32-bit number with a sign."""
    for name in ("a.flac", "a.wav"):
        with pytest.raises(ValueError, match="no sound file states a rate of"):
            write_audio(_noise(10, rate=3e9), tmp_path / name)


def test_the_file_names_its_sound_and_senselab(tmp_path: Path) -> None:
    """The tags hold the identity of the sound and the version that wrote it."""
    write_audio(_noise(10), tmp_path / "a.flac")
    with soundfile.SoundFile(tmp_path / "a.flac") as f:
        assert f.comment == _noise(10).identity and f.software.startswith("senselab ")


def test_the_json_form_of_a_sound_is_a_sound_and_nothing_else_is(tmp_path: Path) -> None:
    """A run's results hold a sound in its wire form."""
    report = write_audio(wire_form(_whole(10)), tmp_path / "a.flac")
    assert isinstance(report, AudioWriteReport) and report.path == str(tmp_path / "a.flac")
    others: list[Any] = [{"format": "intervals@3.0"}, "a.wav", None]
    for other in others:
        with pytest.raises(TypeError, match="not one sound"):
            write_audio(other, tmp_path / "b.flac")


def test_what_flac_holds_is_what_the_library_writes() -> None:
    """The answer is libsndfile's own, for every rate and count."""
    for rate, channels in ((1, 1), (96_000, 8), (655_350, 1), (96_001, 1), (700_000, 1), (16_000, 9)):
        try:
            soundfile.write(io.BytesIO(), numpy.zeros((5, channels)), rate, "PCM_24", format="FLAC")
            wrote = True
        except soundfile.LibsndfileError:
            wrote = False
        assert sound_files.flac_holds(rate, channels) == wrote


def test_a_level_is_refused_by_name() -> None:
    """An envelope, as a call or a run gives it, is named as what it is, not as a mapping."""
    level = RegularRecording.from_group(Audio.from_array(numpy.zeros(8, dtype=numpy.float32), 8000).group)
    for value, name in ((level, "RegularRecording"), (wire_form(level), "regular-recording@1.0")):
        with pytest.raises(TypeError, match=f"{name}.*envelope"):
            sound_files.sound_of(value)
