"""What the `signal.*` tasks give you: preparing, cutting, timing and summarising series of any modality."""

from senselab._api.information.types import About, Output

_NO_MODEL = {"numpy": "The only backend: plain signal processing, no model."}
_PYAV = "Cuts a video without re-encoding it, in its own PyAV environment."
_SERIES = "The series' own units, as the input."


def _series(measures: str, example: str) -> Output:
    return Output(measures=measures, units=_SERIES, resolution="Sample by sample.", example=example)


def _spans(measures: str, example: str, units: str = "Times in seconds on the input's clock.") -> Output:
    return Output(measures=measures, units=units, resolution="Sample-exact edges.", example=example)


ABOUT: dict[str, About] = {
    "signal.resample": About(
        questions=("preparation",),
        outputs={"series": _series("The series at a new sampling rate.", "Audio(sampling_rate=16000, ...)")},
        use="Bringing recordings to the rate a model or a measure expects, such as 16 kHz for most speech models.",
        limits=("Downsampling removes everything above half the new rate.",),
        backends={"numpy-sinc": "The only backend: a windowed-sinc resampler computed in float64."},
    ),
    "signal.channels": About(
        questions=("preparation",),
        outputs={
            "channels": _series(
                "One channel mixed from several (mean or vector magnitude), or re-referenced channels.",
                "Audio(channels=1, ...)  # stereo mixed to mono",
            )
        },
        use="Mixing stereo audio to mono, or taking the magnitude of three-axis accelerometry.",
        limits=("Mixing two microphones can cancel or blur sound picked up at different delays.",),
        backends=_NO_MODEL,
    ),
    "signal.filter": About(
        questions=("preparation",),
        outputs={
            "filtered": _series(
                "The series filtered (low-pass, high-pass, band-pass, notch or detrend) without shifting it in time.",
                "Audio(...)  # 60 Hz hum removed",
            )
        },
        use="Removing hum, drift or out-of-band noise before measuring.",
        limits=("Filtering changes the signal that voice measures are computed from; record the settings used.",),
        backends=_NO_MODEL,
    ),
    "signal.rescale": About(
        questions=("preparation",),
        outputs={"rescaled": _series("The series converted to other units of the same kind.", "g to m/s^2")},
        use="Putting sensor data from different devices into common units.",
        limits=("Only units of one family convert; full-scale audio has no physical unit.",),
        backends=_NO_MODEL,
    ),
    "signal.crop": About(
        questions=("preparation", "video"),
        outputs={
            "clips": Output(
                measures="One piece of the recording or video per interval, each on its own timeline from zero.",
                units="As the input.",
                resolution="Sample- or frame-exact.",
                example="[Audio 0.0-2.0 s, Audio 5.0-7.5 s]",
            ),
            "extents": _spans(
                "The intervals actually cut, to put results back in place with `signal.place`.",
                "0.000-2.000 s; 5.000-7.500 s",
            ),
        },
        use="Measuring only the participant's turns, a task segment or the windows of interest.",
        limits=("An interval outside the recording is refused.",),
        backends={"numpy": "Cuts a series in memory.", "pyav": _PYAV},
    ),
    "signal.place": About(
        questions=("preparation",),
        outputs={
            "placed": Output(
                measures="Results computed on clips, joined back on the original recording's timeline.",
                units="Times in seconds on the original clock.",
                resolution="The coarsest grid of the joined results.",
                example="words of clip 2 moved from 0.4 s to 5.4 s",
            )
        },
        use="Analysing pieces separately and reporting times in the whole recording.",
        limits=("Takes the `extents` of `signal.crop`, in order.",),
        backends=_NO_MODEL,
    ),
    "signal.envelope": About(
        questions=("voice", "production"),
        outputs={
            "envelope": _series(
                "How loud the signal is over time (Hilbert or RMS envelope), optionally in dB relative to full scale.",
                "-23.5 dBFS at 1.20 s",
            )
        },
        use="Loudness contours, and finding where sound starts and stops with `signal.activity`.",
        limits=("Full-scale dB depends on recording gain; it is not sound pressure level.",),
        backends=_NO_MODEL,
    ),
    "signal.windows": About(
        questions=("preparation", "video"),
        outputs={"windows": _spans("Fixed-length windows across a recording or video.", "0-1 s, 0.5-1.5 s, 1-2 s")},
        use="Windowed analyses: scores, spectra or embeddings every few seconds.",
        limits=("The last partial window follows the `tail` rule.",),
        backends={"numpy": "Windows a series.", "pyav": "Windows a video by its frame times."},
    ),
    "signal.spectrum": About(
        questions=("voice", "quality"),
        outputs={
            "measures": Output(
                measures="Spectral measures per window: band power, roll-off, dominant frequency, spectral entropy.",
                units="dB, Hz or unitless, per column.",
                resolution="One row per window you give.",
                example="window 0-1 s: ch0.band_power.low -41.2 dB, ch0.dominant_hz 210",
            )
        },
        use="Describing where the energy of a sound lies, and comparing bands across conditions.",
        limits=("Band power is in the samples' units, so it depends on recording gain.",),
        backends=_NO_MODEL,
    ),
    "signal.activity": About(
        questions=("production", "quality"),
        outputs={
            "spans": _spans(
                "Where a level track (such as an envelope in dB) is above a threshold, with "
                "hysteresis, and its peak in each span.",
                "0.42-1.87 s peak 21.3 dB; ...",
            )
        },
        use="Sound and pause detection from loudness, without a model: number and length of pauses.",
        limits=("Any loud noise counts as activity; it does not tell speech from other sound.",),
        backends=_NO_MODEL,
    ),
    "signal.spans": About(
        questions=("preparation", "speakers"),
        outputs={
            "spans": _spans(
                "Intervals combined (union, intersection, subtraction), gaps merged or short ones dropped.",
                "voice 0.0-4.2 s; voice 4.4-12.1 s",
            )
        },
        use="Combining speaker turns into talk time, removing one speaker's turns, or merging short gaps.",
        limits=("All inputs must be on one clock.",),
        backends=_NO_MODEL,
    ),
    "signal.qc": About(
        questions=("quality",),
        outputs={
            "clipping": _spans("Runs where the signal is held at its extreme (clipping).", "ch0 3.20-3.21 s"),
            "gaps": _spans("Runs of exact zeros (dropouts).", "ch0 10.00-10.50 s"),
            "flatline": _spans("Runs of one repeated non-zero value.", "ch0 22.0-22.4 s"),
            "discontinuities": _spans("Sudden steps between two samples.", "ch0 14.0213 s"),
            "measures": Output(
                measures="Per window: SNR estimate, mains hum share, clipped share, out-of-range share.",
                units="dB or fraction from 0 to 1, per column.",
                resolution="One row per window.",
                example="0-10 s: ch0.snr_db 31.2, ch0.clipped_fraction 0.0004",
            ),
        },
        use="Screening recordings for technical faults before analysis, and reporting data quality.",
        limits=("It reports where and how much; deciding what to exclude is yours.",),
        backends=_NO_MODEL,
    ),
    "signal.summarize": About(
        questions=("preparation", "voice"),
        outputs={
            "summary": Output(
                measures="Statistics (mean, median, standard deviation, count, ...) of each measure, over all rows or "
                "per label, such as per speaker.",
                units="The measure's own unit; counts are unitless.",
                resolution="One row per group.",
                example="SPEAKER_00: snr.mean 17.9 dB, snr.count 812",
            )
        },
        use="One number per recording or per speaker from frame-by-frame measures.",
        limits=("Missing readings are left out, so check `count`.",),
        backends=_NO_MODEL,
    ),
    "signal.synchronize": About(
        questions=("preparation", "video"),
        outputs={
            "timemap": Output(
                measures="The offset and drift between two recordings of the same event, with its uncertainty.",
                units="Seconds of offset; drift as a rate.",
                resolution="Better than one sample at the common rate.",
                example="offset 0.482 s, drift 12 ppm, uncertainty 0.000063 s",
            )
        },
        use="Aligning a camera's audio with a separate microphone or sensor.",
        limits=("Signals that repeat themselves cannot be aligned unambiguously; both series need one channel.",),
        backends=_NO_MODEL,
    ),
    "signal.impute": About(
        questions=("preparation",),
        outputs={
            "imputed": _series("The series with short gaps filled.", "Accelerometry(...)"),
            "filled": _spans("The gaps that were filled.", "ch0 3.20-3.25 s"),
        },
        use="Filling short dropouts in sensor data before filtering or windowing.",
        limits=("Only gaps up to `max_gap_s` are filled; longer ones stay missing.",),
        backends=_NO_MODEL,
    ),
    "signal.regularize": About(
        questions=("preparation",),
        outputs={
            "regular": _series("An irregularly timed recording interpolated onto a regular grid.", "50 Hz series"),
            "gaps": _spans("Stretches with no samples, where the grid carries no information.", "x 120.0-131.2 s"),
            "timemap": Output(
                measures="How the new grid's timeline maps to the original.",
                units="Seconds.",
                resolution="Nanoseconds.",
                example="offset 0.0123 s",
            ),
        },
        use="Making phone or wearable sensor logs usable by the other `signal` tasks.",
        limits=("Interpolation across a gap carries no information; read `gaps`.",),
        backends=_NO_MODEL,
    ),
    "signal.detect_peaks": About(
        questions=("preparation",),
        outputs={
            "peaks": Output(
                measures="The peaks of a signal, such as heartbeats in ECG or steps in accelerometry.",
                units="The series' units.",
                resolution="Sample-exact times.",
                example="0.812 s, 1.634 s",
            ),
            "prominences": Output(
                measures="How far each peak stands out from its surroundings.",
                units="The series' units.",
                resolution="As the peaks.",
                example="0.84 at 0.812 s",
            ),
        },
        use="Heart rate from ECG, step counts from accelerometry.",
        limits=("Its prominence threshold is fitted per dataset and must be supplied.",),
        backends=_NO_MODEL,
    ),
}
"""What each `signal.*` task gives you, by task name."""
