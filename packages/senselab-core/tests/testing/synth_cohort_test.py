"""The synthetic cohort: deterministic recordings, a two-voice mix, a tree and in-memory records of the same files."""

from pathlib import Path

import numpy
import pytest
import soundfile
from senselab_core.testing import synth_cohort

pytestmark = pytest.mark.logic


def _spectrum(samples: numpy.ndarray) -> numpy.ndarray:
    return numpy.abs(numpy.fft.rfft(samples))


def test_recordings_are_deterministic_and_peak_limited() -> None:
    """A label gives the same samples every time, within `PEAK`; labels give different samples."""
    seen = []
    for cell in synth_cohort.cells():
        samples = synth_cohort.recording(*cell)
        assert numpy.array_equal(samples, synth_cohort.recording(*cell))
        assert samples.dtype == numpy.float32 and abs(float(numpy.abs(samples).max()) - synth_cohort.PEAK) < 1e-6
        seen.append(samples.tobytes())
    assert len(set(seen)) == len(seen)


def test_the_mix_holds_two_voices_and_the_tone_one() -> None:
    """The mix has energy at both fundamentals of its participant; the tone only at the first."""
    resolution = synth_cohort.RATE / round(synth_cohort.DURATION_SECONDS * synth_cohort.RATE)
    first, second = synth_cohort.VOICE_BASE_HZ, synth_cohort.VOICE_BASE_HZ * synth_cohort.SECOND_VOICE_RATIO

    def level(spectrum: numpy.ndarray, hz: float) -> float:
        return float(spectrum[round(hz / resolution)])

    mix, tone = (_spectrum(synth_cohort.recording("001", "1", a)) for a in ("mix", "tone"))
    assert level(mix, first) > 10 * numpy.median(mix) and level(mix, second) > 10 * numpy.median(mix)
    assert level(tone, first) > 10 * numpy.median(tone) and level(tone, second) < level(tone, first) / 10


def test_the_tree_and_the_records_name_the_same_files(tmp_path: Path) -> None:
    """`write_tree` writes each recording and its sidecar once, and `dataset` holds one record for each file."""
    root = synth_cohort.write_tree(tmp_path / "cohort")
    files = sorted(p.relative_to(root).as_posix() for p in root.rglob("*.wav"))
    records = list(synth_cohort.dataset(root).records())
    assert files == [r.id for r in records] == sorted(synth_cohort.relative_path(*c) for c in synth_cohort.cells())
    assert len(list(root.rglob("*.json"))) == len(files)
    samples, rate = soundfile.read(root / files[0], dtype="float32")
    assert rate == synth_cohort.RATE and len(samples) == round(synth_cohort.DURATION_SECONDS * rate)


def test_an_unknown_activity_is_refused() -> None:
    """An activity outside the cohort's is a `ValueError` naming the cohort's."""
    with pytest.raises(ValueError, match="not one of"):
        synth_cohort.recording("001", "1", "singing")
