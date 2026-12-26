"""What the `signal.*` tasks give you: preparing, cutting, timing and summarizing series of any modality."""

from senselab._api.information.types import About, Output

_NS = "`start_ns`/`end_ns`, integer nanoseconds on the input's clock"
_NO_MODEL = {"numpy": "The only backend: plain signal processing, no model."}
_PYAV = "Cuts a video without re-encoding it, in its own PyAV environment."
_SERIES = "The series' own units, as the input."


def _series(measures: str) -> Output:
    return Output(measures=measures, units=_SERIES, resolution="Sample by sample.")


def _spans(measures: str, units: str = f"{_NS}.") -> Output:
    return Output(measures=measures, units=units, resolution="Sample-exact edges.")


_PEAKS = """import numpy
from senselab_core.kernel.dataset_profile import DatasetProfile
from senselab_core.kernel.signals import ChannelInfo, RegularGroup
from senselab_core.runtime.call import TaskCall

import senselab as sl

samples = numpy.zeros((1, 250 * 60), dtype=numpy.float32)  # your ECG in mV, one row per channel
ecg = RegularGroup(channels=(ChannelInfo(name="ecg", type="ecg", units="mV"),), sampling_rate=250.0, data=samples)
# the prominence a peak must have, fitted on your data
profile = DatasetProfile(name="study", fitted={"peaks": {"ecg_rpeak": {"prominence": 0.3}}})
call = TaskCall(task="signal.detect_peaks", task_version="1", inputs={"series": ecg})
results = sl.run(call, dataset_profile=profile)
peaks = results.outputs("peaks")
"""

_SPANS = """import senselab as sl

pipeline = sl.Pipeline("speech_from_two_sources")
audio = pipeline.map(pipeline.input("audio", "list[Audio]"))
turns = pipeline.add(sl.audio.Diarize(), audio=audio)
windows = pipeline.add(sl.signal.Windows(length_s=1.0, hop_s=5.0), series=audio)
union = pipeline.add(sl.signal.Spans(op="union", label="kept"), spans=[turns.out.turns, windows.out.windows])
pipeline.output(spans=union.out.spans)
results = sl.run(pipeline, sl.Dataset.from_records([{"id": "rec", "inputs": {"audio": "rec.wav"}}]))
"""

_PLACE = """import senselab as sl

pipeline = sl.Pipeline("transcribe_clips")
audio = pipeline.map(pipeline.input("audio", "list[Audio]"))
windows = pipeline.add(sl.signal.Windows(length_s=20.0), series=audio)
clips = pipeline.add(sl.signal.Crop(), series=audio, spans=windows.out.windows)
asr = pipeline.add(sl.audio.SpeechToText(), audio=pipeline.map(clips.out.clips))
placed = pipeline.add(sl.signal.Place(), elements=pipeline.gather(asr.out.transcript), spans=clips.out.extents)
pipeline.output(placed=placed.out.placed)
results = sl.run(pipeline, sl.Dataset.from_records([{"id": "rec", "inputs": {"audio": "rec.wav"}}]))
"""

_MERGE = """import senselab as sl

pipeline = sl.Pipeline("dropouts_over_clips")
audio = pipeline.map(pipeline.input("audio", "list[Audio]"))
windows = pipeline.add(sl.signal.Windows(length_s=60.0), series=audio)
clips = pipeline.add(sl.signal.Crop(), series=audio, spans=windows.out.windows)
checked = pipeline.add(sl.signal.Qc(), series=pipeline.map(clips.out.clips))
merged = pipeline.add(  # a dropout cut by a clip boundary becomes one again
    sl.signal.MergeWindows(gap_s=0.001), elements=pipeline.gather(checked.out.gaps), windows=clips.out.extents
)
pipeline.output(merged=merged.out.merged)
results = sl.run(pipeline, sl.Dataset.from_records([{"id": "rec", "inputs": {"audio": "rec.wav"}}]))
"""

ABOUT: dict[str, About] = {
    "signal.resample": About(
        questions=("preparing-recordings",),
        outputs={"series": _series("The series at a new sampling rate.")},
        use="Bringing recordings to the rate a model or a measure expects, such as 16 kHz for most speech models.",
        limits=("Downsampling removes everything above half the new rate.",),
        backends={"numpy-sinc": "The only backend: a windowed-sinc resampler computed in float64."},
    ),
    "signal.channels": About(
        questions=("preparing-recordings",),
        outputs={
            "channels": _series(
                "One channel mixed from several (mean or vector magnitude), or re-referenced channels.",
            )
        },
        use="Mixing stereo audio to mono, or taking the magnitude of three-axis accelerometry.",
        limits=("Mixing two microphones can cancel or blur sound picked up at different delays.",),
        backends=_NO_MODEL,
    ),
    "signal.filter": About(
        questions=("preparing-recordings",),
        outputs={
            "filtered": _series(
                "The series filtered (low-pass, high-pass, band-pass, notch or detrend) without shifting it in time.",
            )
        },
        use="Removing hum, drift or out-of-band noise before measuring.",
        limits=("Filtering changes the signal that voice measures are computed from; record the settings used.",),
        backends=_NO_MODEL,
    ),
    "signal.rescale": About(
        questions=("preparing-recordings",),
        outputs={"rescaled": _series("The series converted to other units of the same kind.")},
        use="Putting sensor data from different devices into common units.",
        limits=("Only units of one family convert; full-scale audio has no physical unit.",),
        backends=_NO_MODEL,
    ),
    "signal.crop": About(
        questions=("preparing-recordings", "events-in-video"),
        outputs={
            "clips": Output(
                measures="One piece of the recording or video per interval, each on its own timeline from zero.",
                units="As the input.",
                resolution="Sample- or frame-exact.",
            ),
            "extents": _spans(
                "The intervals actually cut, to put results back in place with `signal.place`.",
            ),
        },
        use="Measuring only the participant's turns, a task segment or the windows of interest.",
        limits=("An interval outside the recording is refused.",),
        backends={"numpy": "Cuts a series in memory.", "pyav": _PYAV},
    ),
    "signal.merge_windows": About(
        questions=("events-in-video", "preparing-recordings"),
        outputs={
            "merged": Output(
                measures="Intervals or events found in overlapping windows, joined into one result on the whole "
                "recording's timeline. Spans of one label that overlap or lie at most `gap_s` apart are chained into "
                "one; a chain of events is one event at its first time; a chain shorter than `min_duration_s` is "
                "dropped.",
                units="`Intervals` with `start_ns`/`end_ns`, or `Events` with `time_ns` when the elements are events; "
                "integer nanoseconds on the windows' clock.",
                resolution="The elements' own time step, unchanged (for example the model's grid in the "
                "`localize_events` pipeline).",
            )
        },
        use="Combining event detections made clip by clip on a long recording into one list.",
        limits=("Spans or instants of one label closer than `gap_s` are merged, so two nearby events may become one.",),
        backends=_NO_MODEL,
        example=_MERGE,
    ),
    "signal.place": About(
        questions=("preparing-recordings",),
        outputs={
            "placed": Output(
                measures="Results computed on clips, joined back on the original recording's timeline.",
                units="`start_ns`/`end_ns`, integer nanoseconds on the original clock.",
                resolution="The coarsest grid of the joined results.",
            ),
            "absent": Output(
                measures="The spans whose clip gave no result, each labeled with why; empty when every clip did.",
                units="`start_ns`/`end_ns`, integer nanoseconds on the original clock.",
                resolution="The spans as given.",
            ),
        },
        use="Analyzing pieces separately and reporting times in the whole recording.",
        limits=(
            "Takes the `extents` of `signal.crop`, in order.",
            "A clip without a result adds nothing to `placed`; read `absent` to tell it from a clip where nothing "
            "was found.",
        ),
        backends=_NO_MODEL,
        example=_PLACE,
    ),
    "signal.envelope": About(
        questions=("how-the-voice-sounds", "speech-rate-and-pauses"),
        outputs={
            "envelope": _series(
                "How loud the signal is over time (Hilbert or RMS envelope), optionally in dB relative to full scale.",
            )
        },
        use="Loudness contours, and finding where sound starts and stops with `signal.activity`.",
        limits=("Full-scale dB depends on recording gain; it is not sound pressure level.",),
        backends=_NO_MODEL,
    ),
    "signal.windows": About(
        questions=("preparing-recordings", "events-in-video"),
        outputs={"windows": _spans("Fixed-length windows across a recording or video.")},
        use="Windowed analyses: scores, spectra or embeddings every few seconds.",
        limits=("The last partial window follows the `tail` rule.",),
        backends={"numpy": "Windows a series.", "pyav": "Windows a video by its frame times."},
    ),
    "signal.spectrum": About(
        questions=("how-the-voice-sounds", "recording-quality"),
        outputs={
            "measures": Output(
                measures="Spectral measures per window: band power, roll-off, dominant frequency, spectral entropy.",
                units="dB, Hz or unitless, per column.",
                resolution="One row per window you give.",
            )
        },
        use="Describing where the energy of a sound lies, and comparing bands across conditions.",
        limits=("Band power is in the samples' units, so it depends on recording gain.",),
        backends=_NO_MODEL,
    ),
    "signal.activity": About(
        questions=("speech-rate-and-pauses", "recording-quality"),
        outputs={
            "spans": _spans(
                "Where a level track (such as an envelope in dB) is above a threshold, with "
                "hysteresis, and its peak in each span.",
            )
        },
        use="Sound and pause detection from loudness, without a model: number and length of pauses.",
        limits=("Any loud noise counts as activity; it does not tell speech from other sound.",),
        backends=_NO_MODEL,
    ),
    "signal.spans": About(
        questions=("preparing-recordings", "who-is-speaking-and-when"),
        outputs={
            "spans": _spans(
                "Intervals combined (union, intersection, subtraction), gaps merged or short ones dropped.",
            )
        },
        use="Combining speaker turns into talk time, removing one speaker's turns, or merging short gaps.",
        limits=("All inputs must be on one clock.",),
        backends=_NO_MODEL,
        example=_SPANS,
    ),
    "signal.qc": About(
        questions=("recording-quality",),
        outputs={
            "clipping": _spans("Runs where the signal is held at its extreme (clipping)."),
            "gaps": _spans("Runs of exact zeros (dropouts)."),
            "flatline": _spans("Runs of one repeated non-zero value."),
            "discontinuities": _spans("Sudden steps between two samples."),
            "measures": Output(
                measures="Per window, the measures named in `measures`: by default the shares of "
                "samples out of range and "
                "at the range limit; on request the signal-to-noise ratio, mains hum level and clipped share.",
                units="dB or a fraction from 0 to 1, per column.",
                resolution="One row per window.",
            ),
        },
        use="Screening recordings for technical faults before analysis, and reporting data quality.",
        limits=("It reports where and how much; deciding what to exclude is yours.",),
        backends=_NO_MODEL,
    ),
    "signal.changes": About(
        questions=("preparing-recordings", "events-in-video"),
        outputs={
            "changes": Output(
                measures="Where a value column differs from the row before, labeled by the column, with the values "
                "`before` and `after`.",
                units=f"{_NS}; `before` and `after` in the column's unit.",
                resolution="From the start of the last row with the old value to the start of the first with the new "
                "one.",
            )
        },
        use="Finding when a measure changes, such as the layout of a recorded call from frame to frame.",
        limits=(
            "Rows must be in order of their starts, and the columns compared in one unit.",
            "A missing reading is passed over.",
            "Any difference counts, so use it on flags and counts rather than on continuous measures.",
        ),
        backends=_NO_MODEL,
    ),
    "signal.summarize": About(
        questions=("preparing-recordings", "how-the-voice-sounds"),
        outputs={
            "summary": Output(
                measures="Statistics (mean, median, min, max, standard deviation, ...) of each measure, over all "
                "rows or per label, such as per speaker.",
                units="The measure's own unit; counts are unitless.",
                resolution="One row per group.",
            )
        },
        use="One number per recording or per speaker from frame-by-frame measures.",
        limits=("Missing readings are left out, so check `count`.",),
        backends=_NO_MODEL,
    ),
    "signal.synchronize": About(
        questions=("preparing-recordings", "events-in-video"),
        outputs={
            "timemap": Output(
                measures="The offset and drift between two recordings of the same event, with its uncertainty.",
                units="`offset_ns` and `uncertainty_ns` in integer nanoseconds; `drift_ppm` in parts per million.",
                resolution="One map per pair of recordings; `uncertainty_ns` is never below one sample of the "
                "reference.",
            )
        },
        use="Aligning a camera's audio with a separate microphone or sensor.",
        limits=("Signals that repeat themselves cannot be aligned unambiguously; both series need one channel.",),
        backends=_NO_MODEL,
    ),
    "signal.impute": About(
        questions=("preparing-recordings",),
        outputs={
            "imputed": _series("The series with short gaps filled."),
            "filled": _spans("The gaps that were filled."),
        },
        use="Filling short dropouts in sensor data before filtering or windowing.",
        limits=("Only gaps up to `max_gap_s` are filled; longer ones stay missing.",),
        backends=_NO_MODEL,
    ),
    "signal.regularize": About(
        questions=("preparing-recordings",),
        outputs={
            "regular": _series("An irregularly timed recording interpolated onto a regular grid."),
            "gaps": _spans("Stretches with no samples, where the grid carries no information."),
            "timemap": Output(
                measures="How the new grid's timeline maps to the original.",
                units="`offset_ns` and `uncertainty_ns` in integer nanoseconds; `drift_ppm` in parts per million.",
                resolution="One map for the recording.",
            ),
        },
        use="Making phone or wearable sensor logs usable by the other `signal` tasks.",
        limits=("Interpolation across a gap carries no information; read `gaps`.",),
        backends=_NO_MODEL,
    ),
    "signal.detect_peaks": About(
        questions=("preparing-recordings",),
        outputs={
            "peaks": Output(
                measures="The peaks of a signal, such as heartbeats in ECG or steps in accelerometry.",
                units="The series' units.",
                resolution="Sample-exact times.",
            ),
            "prominences": Output(
                measures="How far each peak stands out from its surroundings.",
                units="The series' units.",
                resolution="As the peaks.",
            ),
        },
        use="Heart rate from ECG, step counts from accelerometry.",
        limits=(
            "Its prominence threshold is fitted per dataset: give it as `dataset.fitted.peaks.<profile>` in the "
            "dataset profile, as the example does.",
        ),
        backends=_NO_MODEL,
        example=_PEAKS,
    ),
    "signal.mask_by_label": About(
        questions=("preparing-recordings",),
        outputs={
            "masked": Output(
                measures="One channel per label: the signal inside that label's spans, silence outside.",
                units="The input's units.",
                resolution="The input's sampling rate and length.",
            )
        },
        use="Giving each speaker of a diarization a channel of their own, for example for `audio.turn_taking`.",
        limits=(
            "A mask separates no sources: where labels overlap, each of their channels holds the mixed signal.",
            "The whole signal is held in memory, once for each channel, so memory grows with its length.",
        ),
        backends={"numpy": "The only backend: gains with a raised-cosine ramp, no model."},
    ),
}
"""What each `signal.*` task gives you, by task name."""
