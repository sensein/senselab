"""Backend `praat` of `audio.voice_features`: FCPE for pitch, Praat for the rest, in one locked isolated env."""

from pathlib import Path

from pydantic import Field, model_validator
from senselab_core.kernel.companions import Companion
from senselab_core.kernel.declare import BackendParams
from senselab_core.kernel.offers import Fixed

from senselab.audio.tasks.voice_features.declaration import voice_backend
from senselab.audio.tasks.voice_features.praat import EXPECTED_RATE, OFFERED, PITCH_MODEL, WORKER_MODULE

_HERE = Path(__file__).parent
_WORKER_SOURCES = {
    WORKER_MODULE: str(_HERE / "praat.py"),
    "senselab.audio.tasks.voice_features.common": str(_HERE / "common.py"),
    "senselab.item_faults": str(_HERE.parents[2] / "item_faults.py"),
}


class PraatParams(BackendParams):
    """Backend params of `praat`: FCPE's voicing and the f0 range taken from it, the narrowing, and the formants."""

    fcpe_voicing_threshold: float = Field(
        default=0.3, ge=0, le=1, description="A frame is voiced where FCPE's latent peak is over this."
    )
    fcpe_range_low_percentile: float = Field(
        default=1.0, ge=0, lt=100, description="The percentile of FCPE's voiced f0 that the range floor is taken from."
    )
    fcpe_range_high_percentile: float = Field(
        default=99.0,
        gt=0,
        le=100,
        description="The percentile of FCPE's voiced f0 that the range ceiling is taken from.",
    )
    fcpe_range_margin: float = Field(
        default=1.2, ge=1.0, description="Divides the floor percentile and multiplies the ceiling percentile."
    )
    fcpe_chunk_s: float = Field(
        default=240.0,
        gt=0,
        description="Seconds of audio per FCPE pass; results for an item longer than this depend on it.",
    )
    fcpe_overlap_s: float = Field(
        default=1.0,
        ge=0.96,
        description="Seconds of context either side of a chunk, over the receptive field of FCPE's convolutions.",
    )
    search_floor_hz: float = Field(default=50.0, gt=0, description="Lowest f0 of the range and of the wide search.")
    search_ceiling_hz: float = Field(default=600.0, gt=0, description="Highest f0 of the range and of the wide search.")
    pitch_floor_divisor: float = Field(
        default=1.5, gt=0, description="Where FCPE finds no voiced frame: divides the 5th percentile to give the floor."
    )
    pitch_ceiling_quartile_multiplier: float = Field(
        default=2.5, gt=0, description="Multiplies the upper quartile in the ceiling's first term."
    )
    pitch_pinned_percentile: float = Field(
        default=95.0,
        gt=0,
        lt=100,
        description="The percentile the pinned test reads and the ceiling's second term scales.",
    )
    pitch_excursion_multiplier: float = Field(
        default=1.5, gt=0, description="Multiplies that percentile in the ceiling's second term."
    )
    pitch_pinned_octave_ratio: float = Field(
        default=2.0,
        gt=0,
        description="Multiple of the search floor that percentile must clear for the narrowing to apply.",
    )
    max_formants: int = Field(default=5, ge=1, description="Praat's maximum number of formants.")
    maximum_formant_hz: float = Field(default=5000.0, gt=0, description="Praat's formant ceiling.")
    pre_emphasis_from_hz: float = Field(default=50.0, gt=0, description="Praat's pre-emphasis corner.")
    cpp_pitch_floor_hz: float = Field(
        default=60.0, gt=0, description="CPP: the pitch floor that sets the analysis window, in Hz."
    )
    cpp_time_step_s: float = Field(default=0.002, gt=0, description="CPP: the hop between cepstrogram frames, in s.")
    cpp_max_frequency_hz: float = Field(
        default=5000.0, gt=0, description="CPP: the upper edge of the analyzed band, in Hz."
    )
    cpp_preemphasis_from_hz: float = Field(
        default=50.0, gt=0, description="CPP: the pre-emphasis corner before framing, in Hz."
    )
    cpp_time_averaging_s: float = Field(
        default=0.01, ge=0, description="CPP: the first smoothing window, across frames, in s."
    )
    cpp_quefrency_averaging_s: float = Field(
        default=0.001, ge=0, description="CPP: the second smoothing window, across quefrency, in s."
    )
    cpp_peak_search_floor_hz: float = Field(
        default=60.0, gt=0, description="CPP: the lowest f0 the peak is searched for, in Hz."
    )
    cpp_peak_search_ceiling_hz: float = Field(
        default=700.0, gt=0, description="CPP: the highest f0 the peak is searched for, in Hz."
    )
    cpp_trend_start_s: float = Field(
        default=0.001, ge=0, description="CPP: the lowest quefrency the trend line is fitted over, in s."
    )
    cpp_trend_end_s: float = Field(
        default=0.0, ge=0, description="CPP: the highest quefrency the trend line is fitted over, in s; 0 is the end."
    )
    cpp_robust_tolerance: float = Field(
        default=0.05, gt=0, description="CPP: relative slope change below which the robust fit has converged."
    )
    speech_rate_silence_db: float = Field(
        default=-25.0, description="Speech rate: the silence threshold, in dB below the 99th-percentile intensity."
    )
    speech_rate_min_pause_s: float = Field(
        default=0.3, ge=0, description="Speech rate: the shortest pause counted as silent, in s."
    )
    speech_rate_min_sounding_s: float = Field(
        default=0.1, ge=0, description="Speech rate: the shortest sounding interval, in s."
    )
    speech_rate_minimum_pitch_hz: float = Field(
        default=50.0, gt=0, description="Speech rate: the minimum pitch of the intensity, in Hz."
    )
    speech_rate_time_step_s: float = Field(
        default=0.016, gt=0, description="Speech rate: the intensity frame step, in s."
    )
    speech_rate_silence_quantile: float = Field(
        default=0.99, gt=0, lt=1, description="Speech rate: the intensity quantile the silence threshold is set from."
    )
    speech_rate_min_dip_db: float = Field(
        default=4.0, ge=0, description="Speech rate: the smallest intensity dip beside a peak, in dB."
    )
    speech_rate_noisy_min_dip_db: float = Field(
        default=2.0, ge=0, description="Speech rate: the smallest dip, in dB, when the mean HNR is below its threshold."
    )
    speech_rate_hnr_threshold_db: float = Field(
        default=60.0, description="Speech rate: the mean HNR, in dB, below which the noisy dip is used."
    )
    speech_rate_pitch_time_step_s: float = Field(
        default=0.02, gt=0, description="Speech rate: the frame step of the pitch used to voice a peak, in s."
    )
    speech_rate_pitch_floor_hz: float = Field(default=30.0, gt=0, description="Speech rate: the pitch floor, in Hz.")
    speech_rate_pitch_ceiling_hz: float = Field(
        default=450.0, gt=0, description="Speech rate: the pitch ceiling, in Hz."
    )
    speech_rate_pitch_candidates: int = Field(
        default=4, ge=1, description="Speech rate: the maximum number of pitch candidates."
    )
    speech_rate_silence_threshold: float = Field(
        default=0.03, ge=0, description="Speech rate: the silence threshold of the pitch search."
    )
    speech_rate_voicing_threshold: float = Field(
        default=0.25, ge=0, description="Speech rate: the voicing threshold of the pitch search."
    )
    speech_rate_voiced_unvoiced_cost: float = Field(
        default=0.25, ge=0, description="Speech rate: the voiced/unvoiced cost of the pitch search."
    )
    speech_rate_octave_cost: float = Field(
        default=0.01, ge=0, description="Speech rate: the octave cost of the pitch search."
    )
    speech_rate_octave_jump_cost: float = Field(
        default=0.35, ge=0, description="Speech rate: the octave-jump cost of the pitch search."
    )

    @model_validator(mode="after")
    def _check(self) -> "PraatParams":
        if not self.fcpe_range_low_percentile < self.fcpe_range_high_percentile:
            raise ValueError("fcpe_range_low_percentile must be under fcpe_range_high_percentile")
        if not self.fcpe_chunk_s > 2 * self.fcpe_overlap_s:
            raise ValueError("fcpe_chunk_s must be over twice fcpe_overlap_s")
        if not self.cpp_peak_search_floor_hz < self.cpp_peak_search_ceiling_hz:
            raise ValueError("cpp_peak_search_floor_hz must be under cpp_peak_search_ceiling_hz")
        if self.cpp_trend_end_s and self.cpp_trend_end_s < self.cpp_trend_start_s:
            raise ValueError("cpp_trend_end_s must not be under cpp_trend_start_s")
        return self


_F0_STEP = Fixed(
    names=("f0_hz", "f0_strength"),
    param="hop_length_s",
    values=(None,),
    reason="FCPE's frame step is fixed at 10 ms, so the f0 track takes no hop_length_s",
)


_FCPE = Companion(
    role=PITCH_MODEL,
    model="package:torchfcpe==0.0.4/torchfcpe/assets/fcpe_c_v001.pt"
    "#sha256=b9aeaeb673436eeda50ceafd632aa681aa63417e52eae4207503d180c9b10015",
)


@voice_backend(
    "praat",
    "8",
    WORKER_MODULE,
    _WORKER_SOURCES,
    OFFERED,
    params=PraatParams,
    fixed=(_F0_STEP,),
    companions=(_FCPE,),
    audio_rate=EXPECTED_RATE,
)
class Praat:
    """FCPE's f0 and Praat's measures of mono 16 kHz audio.

    The default backend. Praat measures over an f0 range taken from FCPE's voiced f0, except CPP and speech rate,
    which take their own settings. parselmouth is GPL-3.0-or-later and torchfcpe and its bundled weights are MIT; both
    run only in this backend's own env.
    """
