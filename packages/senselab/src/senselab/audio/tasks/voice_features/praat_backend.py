"""Backend `praat` of `audio.voice_features`: Praat through parselmouth in its locked isolated env (GPL-3.0)."""

from pathlib import Path

from pydantic import Field
from senselab_core.kernel.declare import BackendParams

from senselab.audio.tasks.voice_features.declaration import voice_backend
from senselab.audio.tasks.voice_features.praat import OFFERED, WORKER_MODULE

_HERE = Path(__file__).parent
_WORKER_SOURCES = {
    WORKER_MODULE: str(_HERE / "praat.py"),
    "senselab.audio.tasks.voice_features.common": str(_HERE / "common.py"),
    "senselab.item_faults": str(_HERE.parents[2] / "item_faults.py"),
}


class PraatParams(BackendParams):
    """Backend params of `praat`: the wide f0 search and its narrowing, and the formant analysis."""

    search_floor_hz: float = Field(default=50.0, gt=0, description="Lowest pitch of the wide search.")
    search_ceiling_hz: float = Field(default=600.0, gt=0, description="Highest pitch of the wide search.")
    pitch_floor_divisor: float = Field(default=1.5, gt=0, description="Divides the 5th percentile to give the floor.")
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
    pitch_range_margin: float | None = Field(
        default=None,
        ge=1.0,
        description=(
            "Unset, the derived range is the narrowing of the wide pass. Set, the range is widened to reach this "
            "factor past the lowest and highest voiced frame of the wide pass, inside the search range."
        ),
    )
    max_formants: int = Field(default=5, ge=1, description="Praat's maximum number of formants.")
    maximum_formant_hz: float = Field(default=5000.0, gt=0, description="Praat's formant ceiling.")
    pre_emphasis_from_hz: float = Field(default=50.0, gt=0, description="Praat's pre-emphasis corner.")


@voice_backend("praat", "3", WORKER_MODULE, _WORKER_SOURCES, OFFERED, params=PraatParams)
class Praat:
    """Praat's pitch, intensity, harmonicity, spectral, formant, jitter and shimmer measures of mono 16 kHz audio.

    The default backend. parselmouth is GPL-3.0-or-later and runs only in this backend's own env.
    """
