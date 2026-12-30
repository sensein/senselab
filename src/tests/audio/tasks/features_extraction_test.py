"""This script contains unit tests for the features extraction tasks."""

from pathlib import Path
from typing import Any, Dict

import numpy as np
import parselmouth
import pytest
import torch

from senselab.audio.data_structures import Audio
from senselab.audio.tasks.features_extraction import extract_features_from_audios
from senselab.audio.tasks.features_extraction.opensmile import extract_opensmile_features_from_audios
from senselab.audio.tasks.features_extraction.ppg import (
    PPGS_SAMPLE_RATE,
    extract_mean_phoneme_durations,
    extract_ppg_segments,
    extract_ppgs_from_audios,
    plot_ppg_phoneme_timeline,
    to_frame_major_posteriorgram,
)
from senselab.audio.tasks.features_extraction.praat_parselmouth import (
    DEFAULT_CPPS_SETTINGS,
    DEFAULT_PITCH_CEILING_QUARTILE_MULTIPLIER,
    DEFAULT_PITCH_EXCURSION_MULTIPLIER,
    DEFAULT_PITCH_FLOOR_DIVISOR,
    DEFAULT_PITCH_PINNED_OCTAVE_RATIO,
    DEFAULT_PITCH_PINNED_PERCENTILE,
    DEFAULT_VOICED_INTERVAL_CPP_SETTINGS,
    CppsSettings,
    VoicedIntervalCppSettings,
    _robust_line_fit,
    extract_audio_duration,
    extract_cpp_descriptors,
    extract_cpp_descriptors_voiced_intervals,
    extract_harmonicity_descriptors,
    extract_intensity_descriptors,
    extract_jitter,
    extract_pitch_descriptors,
    extract_pitch_values,
    extract_praat_parselmouth_features_from_audios,
    extract_shimmer,
    extract_slope_tilt,
    extract_spectral_moments,
    extract_speech_rate,
    get_sound,
    measure_f1f2_formants_bandwidths,
)
from senselab.audio.tasks.features_extraction.sparc import SparcFeatureExtractor
from senselab.audio.tasks.features_extraction.torchaudio import (
    extract_mel_filter_bank_from_audios,
    extract_mel_spectrogram_from_audios,
    extract_mfcc_from_audios,
    extract_pitch_from_audios,
    extract_spectrogram_from_audios,
    extract_torchaudio_features_from_audios,
)
from senselab.audio.tasks.features_extraction.torchaudio_squim import (
    extract_objective_quality_features_from_audios,
    extract_subjective_quality_features_from_audios,
)
from senselab.audio.tasks.phonation import derive_f0_range

try:
    import ppgs

    PPGS_AVAILABLE = True
except ModuleNotFoundError:
    PPGS_AVAILABLE = False


@pytest.mark.skip(reason="opensmile is a core dependency and always installed; missing-dep path cannot be tested")
def test_missing_opensmile_dependency() -> None:
    """Test that a ModuleNotFoundError is raised when openSMILE is not installed."""
    with pytest.raises(ModuleNotFoundError):
        from senselab.audio.tasks.features_extraction.opensmile import OpenSmileFeatureExtractorFactory

        OpenSmileFeatureExtractorFactory.get_opensmile_extractor("eGeMAPSv02", "Functionals")


def test_extract_opensmile_features_from_audios(resampled_mono_audio_sample: Audio) -> None:
    """Test extraction of openSMILE features from audio."""
    # Perform eGeMAPSv02 and Functionals features extraction
    result = extract_opensmile_features_from_audios([resampled_mono_audio_sample])
    # Assert the result is a list of dictionaries, and check each dictionary
    assert isinstance(result, list)
    assert all(isinstance(features, dict) for features in result)

    # Ensure that each dictionary contains the expected keys (e.g., certain features from eGeMAPS)
    expected_keys = {"F0semitoneFrom27.5Hz_sma3nz_amean", "jitterLocal_sma3nz_amean", "shimmerLocaldB_sma3nz_amean"}
    for features in result:
        assert set(map(str.lower, features.keys())).issuperset(map(str.lower, expected_keys))

    # Check the types of the values to ensure they are either floats or integers
    for features in result:
        assert all(isinstance(value, (float, int)) for value in features.values())


@pytest.mark.skip(reason="torchaudio is a core dependency and always installed; missing-dep path cannot be tested")
def test_missing_torchaudio_dependency() -> None:
    """Test that a ModuleNotFoundError is raised when torchaudio is not installed."""
    with pytest.raises(ModuleNotFoundError):
        extract_torchaudio_features_from_audios([Audio(waveform=torch.rand(1, 16000), sampling_rate=16000)])


def test_extract_spectrogram_from_audios(resampled_mono_audio_sample: Audio) -> None:
    """Test extraction of spectrogram from audio."""
    result = extract_spectrogram_from_audios([resampled_mono_audio_sample])
    assert isinstance(result, list)
    assert all(isinstance(spec, dict) for spec in result)
    assert all("spectrogram" in spec for spec in result)
    assert all(isinstance(spec["spectrogram"], torch.Tensor) for spec in result)
    # Spectrogram shape is (freq, time)
    assert all(spec["spectrogram"].dim() == 2 for spec in result)
    assert all(spec["spectrogram"].shape[0] == 513 for spec in result)


def test_extract_torchaudio_features_from_audios(resampled_mono_audio_sample: Audio) -> None:
    """Test extraction of torchaudio features from audio."""
    result = extract_torchaudio_features_from_audios([resampled_mono_audio_sample])
    print(result[0].keys())
    assert isinstance(result, list)
    assert all(isinstance(spec, dict) for spec in result)
    assert set(["pitch", "mel_filter_bank", "mfcc", "mel_spectrogram", "spectrogram"]).issubset(set(result[0].keys()))


def test_extract_spectrogram_from_audios_specify_n_fft(resampled_mono_audio_sample: Audio) -> None:
    """Test extraction of spectrogram from audio."""
    n_fft = 400
    result = extract_spectrogram_from_audios([resampled_mono_audio_sample], n_fft)
    assert isinstance(result, list)
    assert all(isinstance(spec, dict) for spec in result)
    assert all("spectrogram" in spec for spec in result)
    assert all(isinstance(spec["spectrogram"], torch.Tensor) for spec in result)
    # Spectrogram shape is (freq, time)
    assert all(spec["spectrogram"].dim() == 2 for spec in result)
    assert all(spec["spectrogram"].shape[0] == 201 for spec in result)


def test_extract_mel_spectrogram_from_audios(resampled_mono_audio_sample: Audio) -> None:
    """Test extraction of mel spectrogram from audio."""
    result = extract_mel_spectrogram_from_audios([resampled_mono_audio_sample])
    assert isinstance(result, list)
    assert all(isinstance(spec, dict) for spec in result)
    assert all("mel_spectrogram" in spec for spec in result)
    assert all(isinstance(spec["mel_spectrogram"], torch.Tensor) for spec in result)
    # Mel spectrogram shape is (n_mels, time)
    assert all(spec["mel_spectrogram"].dim() == 2 for spec in result)
    assert all(spec["mel_spectrogram"].shape[0] == 128 for spec in result)


def test_extract_mfcc_from_audios(resampled_mono_audio_sample: Audio) -> None:
    """Test extraction of MFCC from audio."""
    result = extract_mfcc_from_audios([resampled_mono_audio_sample])
    assert isinstance(result, list)
    assert all(isinstance(mfcc, dict) for mfcc in result)
    assert all("mfcc" in mfcc for mfcc in result)
    assert all(isinstance(mfcc["mfcc"], torch.Tensor) for mfcc in result)
    # MFCC shape is (n_mfcc, time)
    assert all(mfcc["mfcc"].dim() == 2 for mfcc in result)
    assert all(mfcc["mfcc"].shape[0] == 40 for mfcc in result)


def test_extract_mel_filter_bank(resampled_mono_audio_sample: Audio) -> None:
    """Test extraction of mel filter bank from audio."""
    result = extract_mel_filter_bank_from_audios([resampled_mono_audio_sample])
    assert isinstance(result, list)
    assert all(isinstance(mel_fb, dict) for mel_fb in result)
    assert all("mel_filter_bank" in mel_fb for mel_fb in result)
    assert all(isinstance(mel_fb["mel_filter_bank"], torch.Tensor) for mel_fb in result)
    # Mel filter bank shape is (n_mels, time)
    assert all(mel_fb["mel_filter_bank"].dim() == 2 for mel_fb in result)
    assert all(mel_fb["mel_filter_bank"].shape[0] == 128 for mel_fb in result)


def test_extract_pitch_from_audios(resampled_mono_audio_sample: Audio) -> None:
    """Test extraction of pitch from audio."""
    result = extract_pitch_from_audios([resampled_mono_audio_sample])
    assert isinstance(result, list)
    assert all(isinstance(pitch, dict) for pitch in result)
    assert all("pitch" in pitch for pitch in result)
    assert all(isinstance(pitch["pitch"], torch.Tensor) for pitch in result)
    # Pitch shape is (time)
    assert all(pitch["pitch"].dim() == 1 for pitch in result)


def test_extract_objective_quality_features_from_audios(resampled_mono_audio_sample: Audio) -> None:
    """Test extraction of objective quality features from audio."""
    result = extract_objective_quality_features_from_audios([resampled_mono_audio_sample])
    assert isinstance(result, list)
    assert isinstance(result[0], dict)
    assert "stoi" in result[0]
    assert "pesq" in result[0]
    assert "si_sdr" in result[0]
    assert isinstance(result[0]["stoi"], float)
    assert isinstance(result[0]["pesq"], float)
    assert isinstance(result[0]["si_sdr"], float)
    assert result[0]["windows_n"] == len(result[0]["windows"]) >= 1
    [single] = extract_objective_quality_features_from_audios([resampled_mono_audio_sample], window_s=None)
    assert single["windows_n"] == 1 and isinstance(single["pesq"], float)


def test_extract_objective_quality_features_from_audios_invalid_audio(mono_audio_sample: Audio) -> None:
    """Test extraction of objective quality features from invalid audio."""
    with pytest.raises(ValueError, match="Only 16000 Hz sampling rate is supported by Torchaudio-Squim model."):
        extract_objective_quality_features_from_audios([mono_audio_sample])


def test_extract_subjective_quality_features_from_audios(resampled_mono_audio_sample: Audio) -> None:
    """Test extraction of subjective quality features from audio."""
    result = extract_subjective_quality_features_from_audios(
        audios=[resampled_mono_audio_sample], non_matching_references=[resampled_mono_audio_sample]
    )
    assert isinstance(result, list)
    assert isinstance(result[0], dict)
    assert "mos" in result[0]
    assert isinstance(result[0]["mos"], float)


def test_extract_subjective_quality_features_invalid_audio(mono_audio_sample: Audio) -> None:
    """Test extraction of subjective quality features from invalid audio."""
    with pytest.raises(ValueError, match="Only 16000 Hz sampling rate is supported by Torchaudio-Squim model."):
        extract_subjective_quality_features_from_audios(
            audios=[mono_audio_sample], non_matching_references=[mono_audio_sample]
        )


@pytest.mark.skip(reason="parselmouth is a core dependency and always installed; missing-dep path cannot be tested")
def test_missing_parselmouth_dependency() -> None:
    """Test that a ModuleNotFoundError is raised when Praat-Parselmouth is not installed."""
    with pytest.raises(ModuleNotFoundError):
        get_sound(audio=Path("path/to/audio.wav"))


def test_extract_audio_duration(resampled_mono_audio_sample: Audio) -> None:
    """Test extraction of audio durations."""
    result = extract_audio_duration(resampled_mono_audio_sample)
    assert isinstance(result, dict)
    assert "duration" in result
    assert isinstance(result["duration"], float)


def test_extract_speech_rate(resampled_mono_audio_sample: Audio) -> None:
    """Test extraction of speech rate features."""
    result = extract_speech_rate(resampled_mono_audio_sample)
    assert isinstance(result, dict)
    expected_keys = ["speaking_rate", "articulation_rate", "phonation_ratio", "pause_rate", "mean_pause_dur"]
    assert all(key in result for key in expected_keys), f"Missing keys: {set(expected_keys) - set(result.keys())}"
    assert all(isinstance(result[key], float) for key in result)


def test_extract_pitch_values(resampled_mono_audio_sample: Audio) -> None:
    """Test extraction of pitch values."""
    result = extract_pitch_values(resampled_mono_audio_sample)
    assert isinstance(result, dict)
    assert "pitch_floor" in result
    assert "pitch_ceiling" in result

    assert isinstance(result["pitch_floor"], float)
    assert isinstance(result["pitch_ceiling"], float)


def _buzz(f0: float, seconds: float = 1.0) -> Audio:
    """Return a harmonic buzz at the given F0."""
    t = np.arange(int(seconds * 16000)) / 16000
    wave = sum((0.3 / (h + 1) * np.sin(2 * np.pi * f0 * (h + 1) * t) for h in range(6)), np.zeros_like(t))
    return Audio(waveform=wave.astype(np.float32)[None, :], sampling_rate=16000)


class TestPitchRangeNarrowing:
    """The range is this recording's own, narrowed off a wide search — never one of two sex-typed presets.

    One case returns the search range unnarrowed: the pinned-contour fallback. That is the wide bracket
    the narrowing starts from, not a preset, and ``pitch_range_fell_back`` says when it was taken.
    """

    def test_no_discontinuity_at_the_retired_170_hz_boundary(self) -> None:
        """The retired rule stepped floor/ceiling from 60/250 to 100/500 across mean F0 = 170 Hz."""
        below = extract_pitch_values(_buzz(165.0), search_floor_hz=50.0, search_ceiling_hz=600.0)
        above = extract_pitch_values(_buzz(175.0), search_floor_hz=50.0, search_ceiling_hz=600.0)
        assert below["pitch_ceiling"] == pytest.approx(above["pitch_ceiling"], rel=0.15)
        assert below["pitch_floor"] == pytest.approx(above["pitch_floor"], rel=0.15)

    def test_the_derived_range_rises_monotonically_with_source_f0(self) -> None:
        """A preset bin is a step function of F0; a narrowing is monotone in it.

        The F0 set avoids two traps: below 100 Hz the pinned-contour fallback fires and every ceiling is
        the search ceiling, and above about 240 Hz the 2.5x q3 term clamps at 600 — either would make a
        monotonicity assertion pass on a constant.
        """
        ceilings = [
            extract_pitch_values(_buzz(f0), search_floor_hz=50.0, search_ceiling_hz=600.0)["pitch_ceiling"]
            for f0 in (110.0, 130.0, 150.0, 180.0, 220.0)
        ]
        assert ceilings == pytest.approx([275.0, 325.0, 375.0, 450.0, 550.0], rel=0.02), (
            f"measured ceilings for (110, 130, 150, 180, 220) Hz; a bin would give two values: {ceilings}"
        )

    def test_a_55_hz_source_yields_finite_perturbation(self) -> None:
        """The retired 60 Hz floor placed zero pulses here, so jitter and shimmer were NaN.

        Asserting the outcome, not the floor: ``pitch_floor < 60`` is satisfied by ``max(50.0, …)``
        for any voice whose p5 is under 90 Hz, so it would pass without this source being tracked.
        """
        audio = _buzz(55.0)
        floor, ceiling = derive_f0_range(
            audio,
            search_floor_hz=50.0,
            search_ceiling_hz=600.0,
            pitch_floor_divisor=DEFAULT_PITCH_FLOOR_DIVISOR,
            pitch_ceiling_quartile_multiplier=DEFAULT_PITCH_CEILING_QUARTILE_MULTIPLIER,
            pitch_pinned_percentile=DEFAULT_PITCH_PINNED_PERCENTILE,
            pitch_excursion_multiplier=DEFAULT_PITCH_EXCURSION_MULTIPLIER,
            pitch_pinned_octave_ratio=DEFAULT_PITCH_PINNED_OCTAVE_RATIO,
        )
        assert np.isfinite(extract_jitter(audio, floor=floor, ceiling=ceiling)["local_jitter"])
        assert np.isfinite(extract_shimmer(audio, floor=floor, ceiling=ceiling)["local_shimmer"])

    def test_a_45_hz_source_records_where_the_exclusion_moved_to(self) -> None:
        """The exclusion moved from 60 Hz to the search floor; it did not go away.

        45 Hz places no pitch at a 50 Hz search floor, so the range is an absence and VOICE reads
        'no phonation found' for a voice that is plainly phonating. The binding constraint is now
        ``voice.f0_search_range_hz[0]``, and this test is the record of that.
        """
        derived = extract_pitch_values(_buzz(45.0), search_floor_hz=50.0, search_ceiling_hz=600.0)
        assert derived["pitch_frames"] == 0.0
        assert derived["pitch_failed"] == 0.0, "an out-of-search-range voice is an absence, not a crash"

    def test_a_420_hz_source_gets_a_floor_that_follows_it(self) -> None:
        """Measured: 420 Hz gives [280.0, 600.0]; the retired bin gave this voice a fixed 100 Hz floor.

        A 420 Hz mean picks the bin's high branch, ``(100, 500)`` -- so what the bin got wrong here is the
        **floor**, nearly two octaves under the voice, and the ceiling assertion is the weaker half. Above
        roughly 240 Hz the 2.5x q3 term reaches the search ceiling, so 600 is the clamp and not a narrowing,
        which is why the monotonicity test above stops at 220.
        """
        derived = extract_pitch_values(_buzz(420.0), search_floor_hz=50.0, search_ceiling_hz=600.0)
        assert derived["pitch_floor"] == pytest.approx(280.0, rel=0.02)
        assert derived["pitch_ceiling"] == pytest.approx(600.0)

    def test_a_clean_90_hz_voice_takes_the_fallback_and_that_is_expected(self) -> None:
        """Measured: p95 = 90 is under 2 x 50, so an ordinary low male voice gets the wide range.

        Recorded because it is a larger population than the hum case the fallback was designed for. It is
        safe -- a wide range never excludes the voice -- but those recordings lose narrowing's
        octave-error robustness, and the behaviour moves if the search floor moves.
        """
        derived = extract_pitch_values(_buzz(90.0), search_floor_hz=50.0, search_ceiling_hz=600.0)
        assert derived["pitch_range_fell_back"] == 1.0
        assert (derived["pitch_floor"], derived["pitch_ceiling"]) == (50.0, 600.0)

    def test_a_hum_does_not_capture_the_range_away_from_the_voice(self) -> None:
        """A one-pass narrowing returned [50, 90] for this source — a range the voice never enters.

        The retired bin was accidentally robust here, so this is the one case where the replacement
        would have been worse than what it replaced.
        """
        voice = _buzz(120.0, seconds=2.0).waveform.numpy()[0]
        t = np.arange(voice.size) / 16000
        hum = (10 ** (-22 / 20)) * np.sin(2 * np.pi * 60.0 * t)
        audio = Audio(waveform=(voice + hum).astype(np.float32)[None, :], sampling_rate=16000)

        derived = extract_pitch_values(audio, search_floor_hz=50.0, search_ceiling_hz=600.0)
        assert derived["pitch_floor"] <= 120.0 <= derived["pitch_ceiling"], (
            f"the speaker's F0 must lie inside its own derived range, got "
            f"[{derived['pitch_floor']}, {derived['pitch_ceiling']}]"
        )
        assert derived["pitch_range_fell_back"] == 1.0, "the pinned-contour fallback is what caught it"

    def test_a_noisy_source_does_not_capture_the_range(self) -> None:
        """Measured at 0 dB broadband SNR: 389 frames, median 120.06, range [78.6, 302.9]."""
        voice = _buzz(120.0, seconds=2.0).waveform.numpy()[0]
        rng = np.random.default_rng(0)
        noisy = voice + rng.standard_normal(voice.size).astype(np.float32) * float(np.sqrt((voice**2).mean()))
        audio = Audio(waveform=noisy.astype(np.float32)[None, :], sampling_rate=16000)

        derived = extract_pitch_values(audio, search_floor_hz=50.0, search_ceiling_hz=600.0)
        assert derived["pitch_frames"] > 0.0, "measured 389 frames; a guard here would hide a real change"
        assert derived["pitch_floor"] <= 120.0 <= derived["pitch_ceiling"]
        assert derived["pitch_range_fell_back"] == 0.0, "p95 = 122 clears twice the floor, so no fallback"

    def test_a_glide_is_bracketed_rather_than_clipped(self) -> None:
        """An exponential 100 to 400 Hz sweep measured [72.8, 600.0] against produced extremes 102/392."""
        t = np.arange(2 * 16000) / 16000
        f0 = 100.0 * (4.0 ** (t / t[-1]))
        wave = np.sin(2 * np.pi * np.cumsum(f0) / 16000).astype(np.float32)
        audio = Audio(waveform=wave[None, :], sampling_rate=16000)

        derived = extract_pitch_values(audio, search_floor_hz=50.0, search_ceiling_hz=600.0)
        assert derived["pitch_floor"] < 100.0 and derived["pitch_ceiling"] > 400.0

    def test_the_range_reports_the_frames_it_rests_on(self) -> None:
        """A range derived from four voiced frames is not the same claim as one from four hundred."""
        derived = extract_pitch_values(_buzz(150.0, seconds=2.0), search_floor_hz=50.0, search_ceiling_hz=600.0)
        assert derived["pitch_frames"] > 0.0
        assert derived["pitch_failed"] == 0.0

    def test_silence_is_an_absence_and_not_a_failure(self) -> None:
        """No pitch placed is a real answer about the recording; the analysis did not fail."""
        silence = Audio(waveform=np.zeros((1, 16000), dtype=np.float32), sampling_rate=16000)
        derived = extract_pitch_values(silence, search_floor_hz=50.0, search_ceiling_hz=600.0)
        assert np.isnan(derived["pitch_floor"]) and np.isnan(derived["pitch_ceiling"])
        assert derived["pitch_frames"] == 0.0
        assert derived["pitch_failed"] == 0.0, "silence is an absence, not a crash"

    def test_a_failed_analysis_is_reported_rather_than_returned_as_an_absence(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The crash return was byte-identical to the no-pitch return; a caller could not tell them apart."""

        def _boom(*_args: object, **_kwargs: object) -> object:
            raise RuntimeError("parselmouth exploded")

        monkeypatch.setattr(parselmouth.Sound, "to_pitch_ac", _boom, raising=False)
        derived = extract_pitch_values(_buzz(150.0), search_floor_hz=50.0, search_ceiling_hz=600.0)
        assert derived["pitch_failed"] == 1.0
        assert np.isnan(derived["pitch_floor"])

    def test_the_forty_scalars_carry_the_range_they_were_measured_under(self) -> None:
        """Per-recording ranges make two recordings' scalars incomparable; the range must travel."""
        [features] = extract_praat_parselmouth_features_from_audios([_buzz(150.0, seconds=2.0)])
        for key in ("pitch_floor", "pitch_ceiling", "pitch_frames", "pitch_failed", "pitch_range_fell_back"):
            assert key in features, f"{key} must travel with the scalars it conditioned"
        assert features["pitch_floor"] < 150.0 < features["pitch_ceiling"]


def test_extract_pitch_descriptors(resampled_mono_audio_sample: Audio) -> None:
    """Test extraction of pitch features."""
    result = extract_pitch_descriptors(resampled_mono_audio_sample, floor=75.0, ceiling=500.0, frame_shift=0.01)
    assert isinstance(result, dict)
    assert all(key in result for key in ["mean_f0_hertz", "stdev_f0_hertz"])
    assert all(isinstance(result[key], float) for key in result)


def test_extract_intensity_descriptors(resampled_mono_audio_sample: Audio) -> None:
    """Test extraction of intensity features."""
    result = extract_intensity_descriptors(resampled_mono_audio_sample, floor=75.0, frame_shift=0.01)
    assert isinstance(result, dict)
    assert "mean_db" in result
    assert "range_db_ratio" in result
    assert isinstance(result["mean_db"], float)
    assert isinstance(result["range_db_ratio"], float)


def test_extract_harmonicity_descriptors(resampled_mono_audio_sample: Audio) -> None:
    """Test extraction of harmonicity features."""
    result = extract_harmonicity_descriptors(resampled_mono_audio_sample, floor=75.0, frame_shift=0.01)
    assert isinstance(result, dict)
    assert "hnr_db_mean" in result
    assert "hnr_db_std_dev" in result
    assert isinstance(result["hnr_db_mean"], float)
    assert isinstance(result["hnr_db_std_dev"], float)


def test_extract_slope_tilt(resampled_mono_audio_sample: Audio) -> None:
    """Test extraction of spectral slope and tilt features."""
    result = extract_slope_tilt(resampled_mono_audio_sample, floor=75.0, ceiling=500.0)
    assert isinstance(result, dict)
    assert "spectral_slope" in result
    assert "spectral_tilt" in result
    assert isinstance(result["spectral_slope"], float)
    assert isinstance(result["spectral_tilt"], float)


def test_extract_cpp_descriptors(resampled_mono_audio_sample: Audio) -> None:
    """Test extraction of cepstral peak prominence (CPP) features."""
    result = extract_cpp_descriptors(resampled_mono_audio_sample)
    assert isinstance(result, dict)
    assert set(result) == {"mean_cpp", "std_dev_cpp", "cpp_frames"}
    assert all(isinstance(value, float) for value in result.values())


def _rough_buzz(f0: float, seconds: float, *, jitter: float = 0.0, noise: float = 0.0, seed: int = 7) -> np.ndarray:
    """Return a harmonic buzz with frequency jitter and additive noise, as bare samples."""
    generator = np.random.default_rng(seed)
    t = np.arange(int(seconds * 16000)) / 16000
    if jitter:
        phase = 2 * np.pi * np.cumsum(f0 * (1.0 + jitter * generator.standard_normal(t.size))) / 16000
    else:
        phase = 2 * np.pi * f0 * t
    wave = sum((0.3 / (h + 1) * np.sin((h + 1) * phase) for h in range(6)), np.zeros_like(t))
    return wave + noise * generator.standard_normal(t.size) if noise else wave


def _as_audio(samples: np.ndarray) -> Audio:
    """Wrap bare samples as a 16 kHz mono Audio."""
    return Audio(waveform=np.asarray(samples, dtype=np.float32)[None, :], sampling_rate=16000)


class TestCppsIsMeasuredDirectly:
    """CPPS is computed frame-wise over the whole recording, not per voiced interval.

    What the incumbent did instead, and what each of these guards, is in
    ``specs/20260817-triage-workflow-dag/praat-instrument-audit.md`` under step 4.
    """

    def test_a_dysphonic_value_below_4_db_is_reported(self) -> None:
        """The retired ``> 4`` cut returned this recording as NaN, indistinguishable from a crash."""
        measured = extract_cpp_descriptors(_as_audio(_rough_buzz(150.0, 2.0, jitter=0.02, noise=0.5)))
        assert measured["cpp_frames"] > 0.0
        assert 0.0 < measured["mean_cpp"] < 4.0, (
            f"this source must land inside the band the cut deleted, not beside it: {measured['mean_cpp']}"
        )

    def test_an_aperiodic_source_is_measured_rather_than_skipped(self) -> None:
        """No pitch is placed on noise, so the voicing gate found no interval and returned nothing."""
        measured = extract_cpp_descriptors(_as_audio(0.3 * np.random.default_rng(3).standard_normal(2 * 16000)))
        assert measured["cpp_frames"] > 0.0
        assert np.isfinite(measured["mean_cpp"])

    def test_the_mean_is_duration_weighted_across_unequal_stretches(self) -> None:
        """A 1.6 s clean stretch and a 0.25 s rough one are not worth the same.

        Asserts against the unweighted mean of the two stretches' own means, which is what averaging
        per interval computes, and against the frame-weighted mean, which is what pooling frames does.
        """
        clean = _rough_buzz(150.0, 1.6, seed=11)
        rough = _rough_buzz(150.0, 0.25, jitter=0.05, noise=0.45, seed=12)
        whole = extract_cpp_descriptors(_as_audio(np.concatenate([clean, np.zeros(int(0.4 * 16000)), rough])))
        parts = [extract_cpp_descriptors(_as_audio(part)) for part in (clean, rough)]
        unweighted = float(np.mean([part["mean_cpp"] for part in parts]))
        weighted = float(
            np.average([part["mean_cpp"] for part in parts], weights=[part["cpp_frames"] for part in parts])
        )
        assert whole["mean_cpp"] == pytest.approx(weighted, abs=0.6), (
            f"pooling frames must reproduce the frame-weighted combination: {whole['mean_cpp']} vs {weighted}"
        )
        assert abs(weighted - unweighted) > 4.0, "the two stretches must differ enough for the weighting to show"

    def test_each_smoothing_window_smooths(self) -> None:
        """Without the two windows this is CPP, a differently-named quantity.

        The time window is asserted through the frame-to-frame spread it narrows, over three window
        widths so a single noisy comparison cannot carry it; the quefrency window through the value
        itself, which it moves by about 8 dB.
        """
        audio = _as_audio(_rough_buzz(150.0, 2.0, jitter=0.03, noise=0.3))
        spreads = [
            extract_cpp_descriptors(audio, CppsSettings(time_averaging_s=window))["std_dev_cpp"]
            for window in (0.002, 0.01, 0.05)
        ]
        assert spreads[0] > spreads[1] > spreads[2], f"a wider time window must smooth strictly more: {spreads}"
        unsmoothed = extract_cpp_descriptors(audio, CppsSettings(quefrency_averaging_s=0.0001))
        assert abs(unsmoothed["mean_cpp"] - extract_cpp_descriptors(audio)["mean_cpp"]) > 1.0

    def test_the_trend_fit_is_robust_to_an_outlying_stretch(self) -> None:
        """A real cepstrum carries a low-quefrency excursion; least squares follows it and CPPS drops."""
        quefrency = np.linspace(0.001, 0.05, 400)
        decibels = (-300.0 * quefrency + 5.0)[None, :].copy()
        decibels[0, :20] += 40.0
        [slope], _ = _robust_line_fit(quefrency, decibels, 0.05)
        least_squares = float(np.polyfit(quefrency, decibels[0], 1)[0])
        assert abs(slope - (-300.0)) < 10.0, f"the robust fit must ignore the excursion: {slope}"
        assert abs(least_squares - (-300.0)) > 100.0, "the comparison is only meaningful if least squares fails"

    def test_the_frame_count_travels_with_the_two_scalars(self) -> None:
        """Without it a reader cannot tell a mean over 2 frames from one over 900."""
        short = extract_cpp_descriptors(_as_audio(_rough_buzz(150.0, 0.5)))
        long = extract_cpp_descriptors(_as_audio(_rough_buzz(150.0, 2.0)))
        assert short["cpp_frames"] > 0.0
        assert long["cpp_frames"] > 3 * short["cpp_frames"]

    def test_a_high_voice_is_not_truncated_by_the_retired_330_hz_ceiling(self) -> None:
        """A 420 Hz source's peak sits at 2.4 ms, outside a band that stops at 330 Hz."""
        audio = _as_audio(_rough_buzz(420.0, 2.0))
        wide = extract_cpp_descriptors(audio)
        narrow = extract_cpp_descriptors(audio, CppsSettings(peak_search_ceiling_hz=330.0))
        assert wide["mean_cpp"] - narrow["mean_cpp"] > 2.0

    def test_the_peak_band_is_fixed_rather_than_derived_from_this_recording(self) -> None:
        """Two voices an octave apart must be scored against the same band, or neither is comparable."""
        low = extract_cpp_descriptors(_as_audio(_rough_buzz(110.0, 2.0)))
        high = extract_cpp_descriptors(_as_audio(_rough_buzz(220.0, 2.0)))
        assert np.isfinite(low["mean_cpp"]) and np.isfinite(high["mean_cpp"])
        assert DEFAULT_CPPS_SETTINGS.peak_search_floor_hz == 60.0
        assert DEFAULT_CPPS_SETTINGS.peak_search_ceiling_hz == 700.0

    def test_a_recording_shorter_than_one_window_is_an_absence_not_a_value(self) -> None:
        """The window is 0.1 s; a 0.05 s recording places no frame, and no frame is not a zero."""
        measured = extract_cpp_descriptors(_as_audio(_rough_buzz(150.0, 0.05)))
        assert measured["cpp_frames"] == 0.0
        assert np.isnan(measured["mean_cpp"])

    @pytest.mark.parametrize(
        "settings",
        [
            CppsSettings(tilt_line_type="exponential decay"),
            CppsSettings(peak_interpolation="none"),
            CppsSettings(subtract_tilt_before_smoothing=True),
        ],
    )
    def test_a_setting_this_function_does_not_implement_is_refused(self, settings: CppsSettings) -> None:
        """A silently ignored setting in a provenance record is worse than no setting."""
        with pytest.raises(ValueError):
            extract_cpp_descriptors(_as_audio(_rough_buzz(150.0, 1.0)), settings)

    def test_the_wrapper_publishes_the_support_count_beside_the_scalars(self) -> None:
        """One of thirteen Praat functions returned a count; this is the second."""
        [features] = extract_praat_parselmouth_features_from_audios([_as_audio(_rough_buzz(150.0, 2.0))])
        assert features["cepstral_peak_prominence_frames"] > 0.0
        assert np.isfinite(features["cepstral_peak_prominence_mean"])


def test_measure_f1f2_formants_bandwidths(resampled_mono_audio_sample: Audio) -> None:
    """Test extraction of formant frequency features."""
    result = measure_f1f2_formants_bandwidths(resampled_mono_audio_sample, floor=75.0, ceiling=500.0, frame_shift=0.01)
    assert isinstance(result, dict)
    assert all(
        key in result for key in ["f1_mean", "f1_std", "b1_mean", "b1_std", "f2_mean", "f2_std", "b2_mean", "b2_std"]
    )
    assert all(isinstance(result[key], float) for key in result)


def test_extract_spectral_moments(resampled_mono_audio_sample: Audio) -> None:
    """Test extraction of spectral moments."""
    result = extract_spectral_moments(
        resampled_mono_audio_sample, floor=75.0, ceiling=500.0, window_size=0.025, frame_shift=0.01
    )
    assert isinstance(result, dict)
    assert all(
        key in result for key in ["spectral_gravity", "spectral_std_dev", "spectral_skewness", "spectral_kurtosis"]
    )
    assert all(isinstance(result[key], float) for key in result)


def test_extract_jitter(resampled_mono_audio_sample: Audio) -> None:
    """Test extraction of jitter descriptors."""
    result = extract_jitter(resampled_mono_audio_sample, floor=75.0, ceiling=500.0)
    assert isinstance(result, dict)
    assert all(
        key in result for key in ["local_jitter", "localabsolute_jitter", "rap_jitter", "ppq5_jitter", "ddp_jitter"]
    )
    assert all(isinstance(result[key], float) for key in result)


def test_extract_shimmer(resampled_mono_audio_sample: Audio) -> None:
    """Test extraction of shimmer descriptors."""
    result = extract_shimmer(resampled_mono_audio_sample, floor=75.0, ceiling=500.0)
    assert isinstance(result, dict)
    assert all(
        key in result
        for key in ["local_shimmer", "localDB_shimmer", "apq3_shimmer", "apq5_shimmer", "apq11_shimmer", "dda_shimmer"]
    )
    assert all(isinstance(result[key], float) for key in result)


def test_extract_praat_parselmouth_features_from_audios(resampled_mono_audio_sample: Audio) -> None:
    """Test extraction of openSMILE features from audio."""
    # Extract Praat-Parselmouth features
    result = extract_praat_parselmouth_features_from_audios([resampled_mono_audio_sample])
    # Assert the result is a list of dictionaries, and check each dictionary
    assert isinstance(result, list)
    assert all(isinstance(features, dict) for features in result)


@pytest.mark.skip(reason="ppgs is now auto-provisioned via subprocess venv — no missing dep scenario")
def test_missing_ppg_dependency() -> None:
    """Test is obsolete — ppgs runs in isolated subprocess venv."""
    pass


def test_extract_ppgs_from_audios(resampled_mono_audio_sample: Audio) -> None:
    """Test extraction of ppgs from audio."""
    result = extract_ppgs_from_audios([resampled_mono_audio_sample])
    # Assert the result is a list of tensors
    assert isinstance(result, list)
    assert all(isinstance(features, torch.Tensor) for features in result)


def test_extract_ppgs_refuses_an_off_rate_audio(mono_audio_sample: Audio) -> None:
    """The worker reads every waveform at the model's rate, so an off-rate one is refused, not resampled.

    Refused before the venv is touched, which is what lets this run without building one.
    """
    assert mono_audio_sample.sampling_rate != PPGS_SAMPLE_RATE
    with pytest.raises(ValueError, match=str(PPGS_SAMPLE_RATE)):
        extract_ppgs_from_audios([mono_audio_sample])


@pytest.mark.skip(reason="sparc runs in subprocess venv; missing-dep path cannot be tested")
def test_missing_sparc_dependency() -> None:
    """Test that a ModuleNotFoundError is raised when sparc is not installed."""
    with pytest.raises(ModuleNotFoundError):
        SparcFeatureExtractor.extract_sparc_features([Audio(waveform=torch.rand(1, 16000), sampling_rate=16000)])


def test_extract_sparc_features(resampled_mono_audio_sample: Audio) -> None:
    """Test extraction of sparc from audio."""
    result = SparcFeatureExtractor.extract_sparc_features([resampled_mono_audio_sample])
    # Assert the result is a list of dicts
    assert isinstance(result, list)
    for features in result:
        assert isinstance(features, dict)
        assert all(
            key in features for key in ["ema", "loudness", "pitch", "periodicity", "pitch_stats", "spk_emb", "ft_len"]
        )


def test_extract_sparc_features_resample() -> None:
    """Test extraction of sparc from audio."""
    result = SparcFeatureExtractor.extract_sparc_features(
        [Audio(waveform=torch.rand(1, 44100), sampling_rate=44100)], resample=True
    )
    # Assert the result is a list of dicts
    assert isinstance(result, list)
    for features in result:
        assert isinstance(features, dict)
        assert all(
            key in features for key in ["ema", "loudness", "pitch", "periodicity", "pitch_stats", "spk_emb", "ft_len"]
        )


def test_extract_sparc_features_wrong_sample_rate() -> None:
    """Test that a ValueError is raised when sparc has wrong sampling rate."""
    with pytest.raises(ValueError):
        SparcFeatureExtractor.extract_sparc_features([Audio(waveform=torch.rand(1, 44100), sampling_rate=44100)])


# ---------------------------------------------------------------------------
# PPG phoneme duration analysis tests (use synthetic posteriorgrams)
# ---------------------------------------------------------------------------


def _make_synthetic_ppg(
    phoneme_pattern: list[int],
    num_phonemes: int = 40,
) -> torch.Tensor:
    """Build a synthetic PPG tensor with a known argmax sequence.

    Args:
        phoneme_pattern: Per-frame dominant phoneme index.
        num_phonemes: Total number of phoneme classes.

    Returns:
        Tensor of shape ``(1, num_phonemes, num_frames)``.
    """
    num_frames = len(phoneme_pattern)
    # Start with a uniform-ish floor and set the argmax phoneme high
    ppg = torch.full((num_phonemes, num_frames), 0.01)
    for frame_idx, phoneme_idx in enumerate(phoneme_pattern):
        ppg[phoneme_idx, frame_idx] = 0.95
    return ppg.unsqueeze(0)  # (1, phonemes, frames)


def test_to_frame_major_posteriorgram_3d() -> None:
    """Test to_frame_major_posteriorgram with a (1, phonemes, frames) input."""
    ppg = torch.rand(1, 40, 100)
    result = to_frame_major_posteriorgram(ppg)
    assert result.shape == (100, 40)


def test_to_frame_major_posteriorgram_2d() -> None:
    """Test to_frame_major_posteriorgram with a (phonemes, frames) input."""
    ppg = torch.rand(40, 100)
    result = to_frame_major_posteriorgram(ppg)
    assert result.shape == (100, 40)


def test_to_frame_major_posteriorgram_already_frame_major() -> None:
    """Test to_frame_major_posteriorgram when input is already (frames, phonemes)."""
    ppg = torch.rand(100, 40)
    result = to_frame_major_posteriorgram(ppg)
    assert result.shape == (100, 40)


def test_to_frame_major_posteriorgram_too_few_dims() -> None:
    """Test that a 1-D tensor raises ValueError."""
    ppg = torch.rand(40)
    with pytest.raises(ValueError, match="Expected at least a 2-D"):
        to_frame_major_posteriorgram(ppg)


def test_extract_ppg_segments_basic() -> None:
    """Test segment extraction with a simple known pattern."""
    # Pattern: 10 frames of phoneme 0, then 5 frames of phoneme 1
    pattern = [0] * 10 + [1] * 5
    ppg = _make_synthetic_ppg(pattern)
    audio = Audio(waveform=torch.rand(1, 16000), sampling_rate=16000)
    frame_major = to_frame_major_posteriorgram(ppg)
    segments = extract_ppg_segments(audio, frame_major)

    assert len(segments) == 2
    assert segments[0]["phoneme_index"] == 0
    assert segments[0]["frame_count"] == 10
    assert segments[1]["phoneme_index"] == 1
    assert segments[1]["frame_count"] == 5
    # Total frame count
    assert segments[0]["frame_count"] + segments[1]["frame_count"] == 15
    # Duration should sum to total audio duration
    total_dur = sum(s["duration_seconds"] for s in segments)
    expected_dur = 16000 / 16000  # 1 second
    assert abs(total_dur - expected_dur) < 1e-6


def test_extract_ppg_segments_single_phoneme() -> None:
    """Test segment extraction when only one phoneme is active."""
    pattern = [5] * 20
    ppg = _make_synthetic_ppg(pattern)
    audio = Audio(waveform=torch.rand(1, 32000), sampling_rate=16000)
    frame_major = to_frame_major_posteriorgram(ppg)
    segments = extract_ppg_segments(audio, frame_major)

    assert len(segments) == 1
    assert segments[0]["phoneme_index"] == 5
    assert segments[0]["frame_count"] == 20


def test_extract_ppg_segments_empty() -> None:
    """Test segment extraction with zero frames."""
    ppg = torch.rand(40, 0)
    audio = Audio(waveform=torch.rand(1, 16000), sampling_rate=16000)
    segments = extract_ppg_segments(audio, ppg)
    assert segments == []


def test_extract_mean_phoneme_durations_basic() -> None:
    """Test mean phoneme duration analysis with a known pattern."""
    # 20 frames of phoneme 0, 10 frames of phoneme 1, 20 frames of phoneme 0
    pattern = [0] * 20 + [1] * 10 + [0] * 20
    ppg = _make_synthetic_ppg(pattern)
    audio = Audio(waveform=torch.rand(1, 16000), sampling_rate=16000)

    result = extract_mean_phoneme_durations(audio, ppg)

    assert result["frame_count"] == 50
    assert result["phoneme_count"] == 40
    assert abs(result["analysis_duration_seconds"] - 1.0) < 1e-6

    # Phoneme "aa" (index 0) should appear twice, phoneme "ae" (index 1) once
    dur_map = {d["phoneme"]: d for d in result["phoneme_durations"]}
    assert "aa" in dur_map
    assert dur_map["aa"]["count"] == 2
    assert "ae" in dur_map
    assert dur_map["ae"]["count"] == 1

    # Mean segment duration: 3 segments, total 1 second
    assert abs(result["mean_segment_duration_seconds"] - 1.0 / 3) < 1e-6


def test_extract_mean_phoneme_durations_nan() -> None:
    """Test that a NaN posteriorgram returns an empty dict."""
    ppg = torch.tensor(float("nan"))
    audio = Audio(waveform=torch.rand(1, 16000), sampling_rate=16000)
    result = extract_mean_phoneme_durations(audio, ppg)
    assert result == {}


def test_extract_mean_phoneme_durations_empty() -> None:
    """Test that an empty posteriorgram returns an empty dict."""
    ppg = torch.empty(0)
    audio = Audio(waveform=torch.rand(1, 16000), sampling_rate=16000)
    result = extract_mean_phoneme_durations(audio, ppg)
    assert result == {}


def test_extract_mean_phoneme_durations_total_duration() -> None:
    """Verify that per-phoneme total durations sum to audio duration."""
    pattern = [2] * 10 + [5] * 15 + [2] * 5 + [10] * 20
    ppg = _make_synthetic_ppg(pattern)
    audio = Audio(waveform=torch.rand(1, 48000), sampling_rate=16000)  # 3 seconds

    result = extract_mean_phoneme_durations(audio, ppg)
    total_phoneme_dur = sum(d["total_duration_seconds"] for d in result["phoneme_durations"])
    assert abs(total_phoneme_dur - 3.0) < 1e-6


def test_plot_ppg_phoneme_timeline_returns_figure() -> None:
    """Test that plot_ppg_phoneme_timeline returns a matplotlib Figure."""
    import matplotlib
    import matplotlib.pyplot as plt

    matplotlib.use("Agg")  # non-interactive backend

    pattern = [0] * 10 + [1] * 5 + [2] * 10
    ppg = _make_synthetic_ppg(pattern)
    audio = Audio(waveform=torch.rand(1, 16000), sampling_rate=16000)

    fig = plot_ppg_phoneme_timeline(audio, ppg, show=False)
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_plot_ppg_phoneme_timeline_nan_raises() -> None:
    """Test that NaN posteriorgram raises ValueError in plotting."""
    ppg = torch.tensor(float("nan"))
    audio = Audio(waveform=torch.rand(1, 16000), sampling_rate=16000)
    with pytest.raises(ValueError, match="empty or NaN"):
        plot_ppg_phoneme_timeline(audio, ppg, show=False)


def test_extract_features_from_audios(resampled_mono_audio_sample: Audio) -> None:
    """Simple test for extract_features_from_audios.

    This test verifies that given a valid list of audio samples,
    the extract_features_from_audios function returns a list of dictionaries (one per audio)
    containing non-empty feature data.
    """
    audios = [resampled_mono_audio_sample]
    features = extract_features_from_audios(
        audios=audios, opensmile=True, parselmouth=True, torchaudio=True, torchaudio_squim=True, ppgs=True, sparc=True
    )

    # Check that the output is a list and that it has one feature dict per audio.
    assert isinstance(features, list)
    assert len(features) == len(audios)

    # Check that each feature extraction result is a non-empty dictionary.
    for feat in features:
        assert isinstance(feat, dict)
        assert feat, "The feature dictionary should not be empty."


class TestTheWorkerTimeoutScalesWithTheBatch:
    """A flat timeout loses a whole batch when one batch happens to hold the long recordings."""

    def test_the_budget_grows_with_the_audio_in_the_batch(self) -> None:
        """Two batches of the same count but different duration do not get the same budget."""
        from senselab.audio.tasks.features_extraction.ppg import _worker_timeout_s

        assert _worker_timeout_s(600.0) > _worker_timeout_s(60.0)

    def test_an_empty_batch_still_allows_the_worker_to_start(self) -> None:
        """The startup allowance stands on its own; a zero-length batch is not a zero budget."""
        from senselab.audio.tasks.features_extraction.ppg import WORKER_STARTUP_S, _worker_timeout_s

        assert _worker_timeout_s(0.0) == WORKER_STARTUP_S

    def test_the_batch_that_timed_out_on_the_corpus_now_fits(self) -> None:
        """471 recordings averaging 15 s exceeded the flat 600 s on four of the 128 array tasks."""
        from senselab.audio.tasks.features_extraction.ppg import _worker_timeout_s

        assert _worker_timeout_s(471 * 15.0) > 600.0


SENSELAB_1_3_PRAAT_RULES: Dict[str, Any] = {
    "pitch_range_rule": "binned",
    "search_floor_hz": 50.0,
    "search_ceiling_hz": 600.0,
    "cpp_method": "voiced_intervals",
}


def _vibrato_buzz(f0: float, seconds: float = 1.0, depth: float = 0.02) -> Audio:
    """Return a harmonic buzz whose F0 swings by ``depth`` at 5 Hz, so its contour is never one value."""
    t = np.arange(int(seconds * 16000)) / 16000
    phase = 2 * np.pi * np.cumsum(f0 * (1 + depth * np.sin(2 * np.pi * 5 * t))) / 16000
    wave = sum((0.3 / (h + 1) * np.sin((h + 1) * phase) for h in range(6)), np.zeros_like(t))
    return Audio(waveform=wave.astype(np.float32)[None, :], sampling_rate=16000)


class TestSenselab13Rules:
    """senselab 1.3's Praat rules, the binned pitch range and voiced-interval CPP, stay selectable."""

    def test_binned_rule_picks_the_low_range_for_a_low_voice(self) -> None:
        """1.3's rule: a trimmed mean under 170 Hz gives 60-250 Hz."""
        derived = extract_pitch_values(_vibrato_buzz(120.0), pitch_range_rule="binned")
        assert (derived["pitch_floor"], derived["pitch_ceiling"]) == (60.0, 250.0)
        assert derived["pitch_frames"] > 0.0

    def test_binned_rule_picks_the_high_range_for_a_high_voice(self) -> None:
        """1.3's rule: a trimmed mean at or above 170 Hz gives 100-500 Hz."""
        derived = extract_pitch_values(_vibrato_buzz(220.0), pitch_range_rule="binned")
        assert (derived["pitch_floor"], derived["pitch_ceiling"]) == (100.0, 500.0)

    def test_binned_rule_gives_the_high_range_to_silence_as_1_3_did(self) -> None:
        """1.3 had no empty-contour guard: NaN < 170 is False, so silence got 100-500 Hz."""
        silence = Audio(waveform=np.zeros((1, 16000), dtype=np.float32), sampling_rate=16000)
        derived = extract_pitch_values(silence, pitch_range_rule="binned")
        assert (derived["pitch_floor"], derived["pitch_ceiling"]) == (100.0, 500.0)
        assert derived["pitch_frames"] == 0.0
        narrowed = extract_pitch_values(silence)
        assert np.isnan(narrowed["pitch_floor"]), "the default rule keeps its guard"

    def test_binned_rule_parameters_move_the_choice(self) -> None:
        """The threshold and both ranges are parameters, defaulting to 1.3's values."""
        derived = extract_pitch_values(
            _buzz(120.0), pitch_range_rule="binned", binned_threshold_hz=100.0, binned_high_range_hz=(75.0, 400.0)
        )
        assert (derived["pitch_floor"], derived["pitch_ceiling"]) == (75.0, 400.0)

    def test_fixed_rule_returns_the_search_range(self) -> None:
        """A caller can run one wide range, e.g. 50-1200 Hz, with no narrowing."""
        derived = extract_pitch_values(
            _buzz(150.0), search_floor_hz=50.0, search_ceiling_hz=1200.0, pitch_range_rule="fixed"
        )
        assert (derived["pitch_floor"], derived["pitch_ceiling"]) == (50.0, 1200.0)
        assert derived["pitch_range_fell_back"] == 0.0

    def test_unknown_rule_is_refused(self) -> None:
        """A misspelled rule is the caller's error: refused, not recorded as a failed analysis."""
        with pytest.raises(ValueError, match="pitch_range_rule"):
            extract_pitch_values(_buzz(150.0), pitch_range_rule="bined")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="pitch_range_rule"):
            extract_praat_parselmouth_features_from_audios([_buzz(150.0)], pitch_range_rule="bined")  # type: ignore[arg-type]

    def test_unknown_cpp_method_is_refused(self) -> None:
        """A misspelled CPP method is the caller's error, like a misspelled pitch rule."""
        with pytest.raises(ValueError, match="cpp_method"):
            extract_praat_parselmouth_features_from_audios([_buzz(150.0)], cpp_method="voiced")  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "settings, match",
        [
            ({"search_floor_hz": 600.0, "search_ceiling_hz": 50.0}, "search range"),
            ({"pitch_range_rule": "fixed", "search_floor_hz": 0.0}, "search range"),
            ({"pitch_range_rule": "binned", "binned_low_range_hz": (250.0, 60.0)}, "binned_low_range_hz"),
            ({"pitch_voicing_threshold": 1.5}, "pitch_voicing_threshold"),
            ({"pitch_silence_threshold": -0.1}, "pitch_silence_threshold"),
        ],
    )
    def test_settings_no_analysis_can_use_are_refused(self, settings: Dict[str, Any], match: str) -> None:
        """An inverted range or a threshold outside 0-1 raises, rather than coming back as NaN features."""
        with pytest.raises(ValueError, match=match):
            extract_pitch_values(_buzz(150.0), **settings)
        with pytest.raises(ValueError, match=match):
            extract_praat_parselmouth_features_from_audios([_buzz(150.0)], **settings)

    def test_voiced_interval_cpp_on_silence_is_nan(self) -> None:
        """With no voiced interval, 1.3's CPP has nothing to pool: NaN, not an error."""
        silence = Audio(waveform=np.zeros((1, 16000), dtype=np.float32), sampling_rate=16000)
        measured = extract_cpp_descriptors_voiced_intervals(silence, 100.0, 500.0, 0.005)
        assert np.isnan(measured["mean_cpp"])
        assert not measured["cpp_frames"] > 0.0

    def test_voiced_interval_cpp_measures_a_voiced_buzz(self) -> None:
        """1.3's CPP: one value per voiced interval, Praat's own Get CPPS."""
        measured = extract_cpp_descriptors_voiced_intervals(_buzz(150.0, seconds=2.0), 100.0, 500.0, 0.005)
        assert measured["cpp_frames"] >= 1.0
        assert measured["mean_cpp"] > DEFAULT_VOICED_INTERVAL_CPP_SETTINGS.drop_at_or_below_db

    def test_voiced_interval_cpp_drops_values_at_or_below_the_cut(self) -> None:
        """Raising the cut above every interval's value leaves nothing, as in 1.3."""
        settings = VoicedIntervalCppSettings(drop_at_or_below_db=1000.0)
        measured = extract_cpp_descriptors_voiced_intervals(_buzz(150.0, seconds=2.0), 100.0, 500.0, 0.005, settings)
        assert measured["cpp_frames"] == 0.0
        assert np.isnan(measured["mean_cpp"])

    def test_the_1_3_rules_select_both_1_3_methods(self) -> None:
        """The 1.3 options pick the binned range and the voiced-interval CPP."""
        audio = _buzz(120.0, seconds=2.0)
        [rules_1_3] = extract_praat_parselmouth_features_from_audios([audio], **SENSELAB_1_3_PRAAT_RULES)
        assert (rules_1_3["pitch_floor"], rules_1_3["pitch_ceiling"]) == (60.0, 250.0)
        expected = extract_cpp_descriptors_voiced_intervals(audio, 60.0, 250.0, 0.005)
        assert rules_1_3["cepstral_peak_prominence_mean"] == expected["mean_cpp"]
        [default] = extract_praat_parselmouth_features_from_audios([audio])
        assert default["cepstral_peak_prominence_mean"] != rules_1_3["cepstral_peak_prominence_mean"]

    def test_voicing_defaults_are_praats(self) -> None:
        """Passing Praat's own voicing and silence thresholds changes nothing."""
        audio = _buzz(150.0, seconds=2.0)
        [default] = extract_praat_parselmouth_features_from_audios([audio])
        [explicit] = extract_praat_parselmouth_features_from_audios(
            [audio], pitch_voicing_threshold=0.45, pitch_silence_threshold=0.03
        )
        assert default["mean_f0_hertz"] == explicit["mean_f0_hertz"]
        assert default["pitch_frames"] == explicit["pitch_frames"]

    def test_a_higher_voicing_threshold_voices_fewer_noisy_frames(self) -> None:
        """On a buzz buried in noise, a stricter voicing threshold keeps fewer frames voiced."""
        rng = np.random.default_rng(0)
        buzz = _buzz(150.0, seconds=2.0).waveform.numpy()
        noisy = Audio(waveform=(buzz + rng.normal(0.0, 0.25, buzz.shape)).astype(np.float32), sampling_rate=16000)
        loose = extract_pitch_values(noisy, pitch_voicing_threshold=0.3)
        strict = extract_pitch_values(noisy, pitch_voicing_threshold=0.8)
        assert strict["pitch_frames"] < loose["pitch_frames"]

    def test_a_higher_silence_threshold_drops_quiet_voiced_frames(self) -> None:
        """Frames quieter than the silence threshold (relative to the peak) are unvoiced; raising it drops them."""
        loud = _buzz(150.0, seconds=1.0).waveform.numpy()
        quiet = 0.05 * _buzz(150.0, seconds=1.0).waveform.numpy()
        audio = Audio(waveform=np.concatenate([loud, quiet], axis=1), sampling_rate=16000)
        praats = extract_pitch_values(audio, pitch_range_rule="fixed")
        strict = extract_pitch_values(audio, pitch_range_rule="fixed", pitch_silence_threshold=0.2)
        assert strict["pitch_frames"] < praats["pitch_frames"]

    def test_the_cache_answers_identical_settings(self, tmp_path: Path) -> None:
        """Identical settings hit the same cache entry; a key that changed on every call would add one."""

        def entries() -> int:
            return len(list(tmp_path.rglob("output.pkl")))

        audio = _buzz(120.0, seconds=2.0)
        [first] = extract_praat_parselmouth_features_from_audios(
            [audio], cache_dir=tmp_path, **SENSELAB_1_3_PRAAT_RULES
        )
        assert entries() == 1
        [again] = extract_praat_parselmouth_features_from_audios(
            [audio], cache_dir=tmp_path, **dict(reversed(list(SENSELAB_1_3_PRAAT_RULES.items())))
        )
        assert entries() == 1, "the same settings, given in another order, must hit the cache"
        assert again == first
        extract_praat_parselmouth_features_from_audios([audio], cache_dir=tmp_path)
        assert entries() == 2, "other settings get their own entry"

    def test_the_api_cache_separates_settings(self, tmp_path: Path) -> None:
        """extract_features_from_audios' own cache must not answer for other Praat settings either."""
        audio = _buzz(120.0, seconds=2.0)
        off = dict(opensmile=False, torchaudio=False, torchaudio_squim=False, sparc=False, ppgs=False)
        [default] = extract_features_from_audios([audio], cache_dir=tmp_path, **off)
        [rules_1_3] = extract_features_from_audios(
            [audio], parselmouth={**SENSELAB_1_3_PRAAT_RULES}, cache_dir=tmp_path, **off
        )
        assert (rules_1_3["praat_parselmouth"]["pitch_floor"], rules_1_3["praat_parselmouth"]["pitch_ceiling"]) == (
            60.0,
            250.0,
        )
        default_range = (default["praat_parselmouth"]["pitch_floor"], default["praat_parselmouth"]["pitch_ceiling"])
        assert default_range != (60.0, 250.0)

    def test_the_cache_separates_settings(self, tmp_path: Path) -> None:
        """A cache filled under the default settings must not answer for the 1.3 rules."""
        audio = _buzz(120.0, seconds=2.0)
        [default] = extract_praat_parselmouth_features_from_audios([audio], cache_dir=tmp_path)
        [rules_1_3] = extract_praat_parselmouth_features_from_audios(
            [audio], cache_dir=tmp_path, **SENSELAB_1_3_PRAAT_RULES
        )
        assert (rules_1_3["pitch_floor"], rules_1_3["pitch_ceiling"]) == (60.0, 250.0)
        assert (default["pitch_floor"], default["pitch_ceiling"]) != (60.0, 250.0)
