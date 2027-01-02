"""Compare the pitch estimators of senselab on PTDB-TUG, clean and with noise added.

    uv run python benchmarks/pitch_trackers.py PTDB_TUG --out DIR [--noise NOISE_DIR]
        [--per-speaker 5] [--seed 0] [--shift-ms 0] [--profile FILE]

The script downloads nothing. It takes the folder of PTDB-TUG that holds FEMALE and MALE and writes
`report.md` and `report.json` to `--out`.

Data: PTDB-TUG, the pitch-tracking database of Graz University of Technology: read speech of 20 adults with a
laryngograph, and a reference pitch that the RAPT method found in the laryngograph signal (Pirker, Wohlmayr, Petrik,
and Pernkopf, Interspeech 2011), from
https://www.spsc.tugraz.at/databases-and-tools/ptdb-tug-pitch-tracking-database-from-graz-university-of-technology.html
The sample is the first `--per-speaker` recordings of each speaker, by name. `--shift-ms` moves every reference value
in time, to see how much the scores depend on the clock of the references.

Estimator: only `audio.voice_features` with `output="track"` gives f0 as a track, backend
`praat`: FCPE's `f0_hz` and `f0_strength` at fixed 10 ms frames, `f0_hz` missing where the
frame is unvoiced. `opensmile` gives a summary only, so it has no track to score. The
baseline gives one fixed pitch, always voiced: the median voiced reference f0 of the other
speakers, for every recording of a speaker.

Conditions: as recorded, and with noise at 20, 10 and 0 dB by `signal.mix`, the noise
scaled to the speech RMS of each recording. The same noise segment is used at every level
for a recording, taken in path order from `--noise`, or white noise from `--seed` when no
folder is given. The table says which. Speech is prepared to mono at 16 kHz, as `praat`
takes, by `signal.resample`; a recording with several channels keeps its first channel.

Scores, by `senselab.evaluation.compare`, pooled over recordings with intervals resampling
speakers: gross pitch error, fine error in cents, voicing recall and voicing false alarms
(see the definitions in the report). `compare` runs the estimator, counts a recording it
fails on, and pools the metrics; alignment, the baseline, noise and the report are here.
A metric has no value for a recording with no denominator, and `compare` then reports the
pooled value over the recordings that do.

Alignment: the estimate is interpolated to the reference times. A reference time aligns
only within one estimate step of an estimate frame: inside the range it is interpolated
between the bracketing frames when both are voiced, and is unvoiced when they differ or
both are unvoiced; at the edges the nearest frame is used up to one step past it. Times
farther than one step are dropped, and counted in the JSON, not extrapolated.
"""

import argparse
import json
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy
from senselab.evaluation import CompareSettings, Resampling, Tool, compare
from senselab.evaluation.results import Comparisons
from senselab_core.kernel.dataset import Dataset
from senselab_core.kernel.results import Metric
from senselab_core.kernel.signals import Audio, IrregularGroup, Recording
from senselab_core.kernel.wire import from_wire_form
from senselab_core.runtime.audio_io import READER, open_audio
from senselab_core.runtime.profiles import ExecutionProfile

import senselab as sl

TARGET_RATE = 16_000
"""The rate `audio.voice_features` with backend `praat` takes, in Hz."""

PER_SPEAKER = 5
"""Recordings taken of each speaker: the first by path."""

SEED = 0
"""The seed of the white noise and of the speaker intervals."""

SNR_DB: tuple[float, ...] = (20.0, 10.0, 0.0)
"""The noise levels, in dB, after the clean condition."""

CONDITIONS: tuple[tuple[str, float | None], ...] = (("clean", None), *((f"{snr:g} dB", snr) for snr in SNR_DB))
"""Each condition by name and SNR in dB, None for clean."""

ESTIMATOR_NAME = "praat-fcpe"
BASELINE_NAME = "baseline: leave-one-speaker-out median"
"""The tools in the comparison, in order."""

HOP_S = 0.01
"""The time between two reference values, in seconds, by the corpus report (PTDB-TUG_REPORT, section 7.2)."""

COLUMNS = 4
"""The columns of a reference file: the f0, the voicing, the level, and the correlation."""

GROSS = 0.2
"""The relative error over which a pitch is a gross error, as the corpus's authors count it."""

FIRST_S = 0.016
"""The time of the first reference value, in seconds: the middle of the report's first 32 ms window."""

LICENSE = "ODbL 1.0 for the database, DbCL 1.0 for its contents"
"""The terms of PTDB-TUG, by its page."""

SOURCE = (
    "https://www.spsc.tugraz.at/databases-and-tools/ptdb-tug-pitch-tracking-database-from-graz-university"
    "-of-technology.html"
)
"""Where PTDB-TUG comes from."""


@dataclass(frozen=True)
class Track:
    """A pitch track: `f0_hz` in Hz at `times_s` in seconds, NaN where `voiced` is false."""

    times_s: numpy.ndarray
    f0_hz: numpy.ndarray
    voiced: numpy.ndarray


def make_track(times_s: numpy.ndarray, f0_hz: numpy.ndarray) -> Track:
    """Return a `Track` of `f0_hz` at `times_s`, voiced where the f0 is finite and over 0.

    Raises:
        ValueError: the arrays differ in length, or the times are not strictly increasing.
    """
    times, values = numpy.asarray(times_s, dtype=numpy.float64), numpy.asarray(f0_hz, dtype=numpy.float64)
    if times.shape != values.shape:
        raise ValueError(f"times and f0 differ in length: {times.shape} and {values.shape}")
    if times.size > 1 and not bool((numpy.diff(times) > 0).all()):
        raise ValueError("track times must be strictly increasing")
    voiced = numpy.isfinite(values) & (values > 0)
    return Track(times, numpy.where(voiced, values, numpy.nan), voiced)


def track_of(output: object) -> Track:
    """Return the f0 track of a `Track`, a `Recording` of `audio.voice_features`, or its wire form.

    Raises:
        TypeError: `output` is none of those, or the `Recording` has no `f0` group with `f0_hz`.
    """
    if isinstance(output, Track):
        return output
    if isinstance(output, Mapping) and isinstance(output.get("format"), str) and "@" in str(output["format"]):
        return track_of(from_wire_form(output))
    if not isinstance(output, Recording) or "f0" not in output.groups:
        raise TypeError(f"no f0 track in {type(output).__name__}")
    group = output.groups["f0"]
    if not isinstance(group, IrregularGroup):
        raise TypeError("the f0 group has no data")
    names = [channel.name for channel in group.channels]
    if "f0_hz" not in names:
        raise TypeError(f"the f0 group has channels {names}, no 'f0_hz'")
    values = numpy.asarray(group.data[names.index("f0_hz")], dtype=numpy.float64)
    return make_track(group.timestamps_ns / 1e9, values)


@dataclass(frozen=True)
class Aligned:
    """The reference frames that aligned, with the estimate at each of their times."""

    times_s: numpy.ndarray
    ref_f0: numpy.ndarray
    est_f0: numpy.ndarray
    ref_voiced: numpy.ndarray
    est_voiced: numpy.ndarray
    aligned: int
    dropped: int


def align(reference: Track, estimate: Track) -> Aligned:
    """Return `estimate` at the times of `reference`, within one estimate step; see the module docstring."""
    if estimate.times_s.size == 0:
        return Aligned(
            reference.times_s[:0],
            reference.f0_hz[:0],
            reference.f0_hz[:0],
            reference.voiced[:0],
            reference.voiced[:0],
            0,
            len(reference.times_s),
        )
    diffs = numpy.diff(estimate.times_s)
    step = float(numpy.median(diffs)) if diffs.size else 0.0
    kept, values, voiced = [], [], []
    dropped = 0
    for index, t in enumerate(reference.times_s):
        place = int(numpy.searchsorted(estimate.times_s, t))
        nearest = min(max(place - 1, 0), estimate.times_s.size - 1)
        if place < estimate.times_s.size and abs(t - estimate.times_s[place]) < abs(t - estimate.times_s[nearest]):
            nearest = place
        if abs(t - estimate.times_s[nearest]) > step:
            dropped += 1
            continue
        if place < estimate.times_s.size and estimate.times_s[place] == t:
            value, is_voiced = estimate.f0_hz[place], bool(estimate.voiced[place])
        elif 0 < place < estimate.times_s.size and estimate.voiced[place - 1] and estimate.voiced[place]:
            fraction = (t - estimate.times_s[place - 1]) / (estimate.times_s[place] - estimate.times_s[place - 1])
            value = estimate.f0_hz[place - 1] + fraction * (estimate.f0_hz[place] - estimate.f0_hz[place - 1])
            is_voiced = True
        elif 0 < place < estimate.times_s.size:
            value, is_voiced = float("nan"), False
        else:
            value, is_voiced = estimate.f0_hz[nearest], bool(estimate.voiced[nearest])
        kept.append(index)
        values.append(value)
        voiced.append(is_voiced)
    return Aligned(
        reference.times_s[kept],
        reference.f0_hz[kept],
        numpy.array(values, dtype=numpy.float64),
        reference.voiced[kept],
        numpy.array(voiced),
        len(kept),
        dropped,
    )


@dataclass(frozen=True)
class PitchCounts:
    """The counts behind the four scores of one recording, after alignment."""

    aligned: int
    dropped: int
    both_voiced: int
    gross_errors: int
    ref_voiced: int
    est_voiced_ref_voiced: int
    ref_unvoiced: int
    est_voiced_ref_unvoiced: int
    fine_numerator: float
    fine_denominator: int


def counts_for(reference: Track, output: object) -> PitchCounts:
    """Return the counts of `output` against `reference`, aligned as `align` does."""
    aligned = align(reference, track_of(output))
    both = aligned.ref_voiced & aligned.est_voiced
    gross = both & (numpy.abs(aligned.est_f0 - aligned.ref_f0) / aligned.ref_f0 > GROSS)
    fine = both & ~gross
    cents = (
        float(numpy.sum(numpy.abs(1200.0 * numpy.log2(aligned.est_f0[fine] / aligned.ref_f0[fine]))))
        if fine.any()
        else 0.0
    )
    return PitchCounts(
        aligned.aligned,
        aligned.dropped,
        int(both.sum()),
        int(gross.sum()),
        int(aligned.ref_voiced.sum()),
        int((aligned.ref_voiced & aligned.est_voiced).sum()),
        int((~aligned.ref_voiced).sum()),
        int((~aligned.ref_voiced & aligned.est_voiced).sum()),
        cents,
        int(fine.sum()),
    )


def _metric(name: str, unit: str, numerator: float, denominator: float) -> Metric:
    """Return a ratio `Metric` of one recording; a zero denominator has value 0.0, as pooled it is nothing."""
    return Metric(
        name=name,
        value=float(numerator / denominator) if denominator else 0.0,
        unit=unit,
        items=1,
        numerator=float(numerator),
        denominator=float(denominator),
    )


def gross_pitch_error(reference: Track, output: object) -> Metric:
    """Return the share of frames voiced in both that are off by more than 20 %."""
    counts = counts_for(reference, output)
    return _metric("gross_pitch_error", "fraction", counts.gross_errors, counts.both_voiced)


def fine_pitch_error(reference: Track, output: object) -> Metric:
    """Return the mean absolute error in cents of the both-voiced frames that are not gross errors."""
    counts = counts_for(reference, output)
    return _metric("fine_pitch_error", "cents", counts.fine_numerator, counts.fine_denominator)


def voicing_recall(reference: Track, output: object) -> Metric:
    """Return the share of reference-voiced frames the estimate calls voiced."""
    counts = counts_for(reference, output)
    return _metric("voicing_recall", "fraction", counts.est_voiced_ref_voiced, counts.ref_voiced)


def voicing_false_alarm(reference: Track, output: object) -> Metric:
    """Return the share of reference-unvoiced frames the estimate calls voiced."""
    counts = counts_for(reference, output)
    return _metric("voicing_false_alarm", "fraction", counts.est_voiced_ref_unvoiced, counts.ref_unvoiced)


METRICS: dict[str, Callable[[Track, object], Metric]] = {
    "gross_pitch_error": gross_pitch_error,
    "fine_pitch_error": fine_pitch_error,
    "voicing_recall": voicing_recall,
    "voicing_false_alarm": voicing_false_alarm,
}
"""The metrics of a comparison, in report order."""

DEFINITIONS: dict[str, str] = {
    "gross_pitch_error": "share of frames voiced in both, estimate off by more than 20 % (lower is better)",
    "fine_pitch_error": (
        "mean absolute error in cents, 1200 * log2(estimate / reference), over both-voiced frames that are not gross "
        "errors (lower is better)"
    ),
    "voicing_recall": "share of reference-voiced frames the estimate calls voiced (higher is better)",
    "voicing_false_alarm": "share of reference-unvoiced frames the estimate calls voiced (lower is better)",
}
"""One line for each score, as printed in the report."""


@dataclass(frozen=True)
class RecordingInfo:
    """One selected recording, its reference, and the reference track read from it."""

    id: str
    speaker: str
    audio: Path
    reference: Path
    track: Track


def parse_reference(path: Path, shift_s: float = 0.0) -> Track:
    """Return the reference track of a `.f0` file of PTDB-TUG: a row for each `HOP_S`, its first column the f0 in Hz.

    Row `k` is at `FIRST_S + k * HOP_S + shift_s`, and an f0 of 0 is unvoiced.

    Raises:
        ValueError: a row does not have the four columns of the corpus: f0, voicing, level, and correlation.
    """
    rows = numpy.loadtxt(path, dtype=numpy.float64, ndmin=2)
    if rows.shape[1] != COLUMNS or not bool(numpy.isin(rows[:, 1], (0.0, 1.0)).all()):
        raise ValueError(f"{path}: not rows of f0, voicing (0 or 1), level, and correlation")
    return make_track(FIRST_S + numpy.arange(len(rows)) * HOP_S + shift_s, rows[:, 0])


def discover_recordings(root: Path, per_speaker: int = PER_SPEAKER, shift_s: float = 0.0) -> list[RecordingInfo]:
    """Return the first `per_speaker` recordings of each speaker under `root`, by name.

    The corpus has them at `<FEMALE or MALE>/MIC/<speaker>/mic_<name>.wav` and the references at
    `<FEMALE or MALE>/REF/<speaker>/ref_<name>.f0`.

    Raises:
        ValueError: there is no recording, one has no reference, or a speaker has fewer than `per_speaker`.
    """
    speakers: dict[str, list[Path]] = {}
    for audio in sorted(root.glob("*/MIC/*/mic_*.wav")):
        speakers.setdefault(audio.parent.name, []).append(audio)
    if not speakers:
        raise ValueError(f"no */MIC/<speaker>/mic_*.wav under {root}; give the folder that holds FEMALE and MALE")
    if short := {who: len(held) for who, held in speakers.items() if len(held) < per_speaker}:
        raise ValueError(f"speakers with fewer than {per_speaker} recordings: {short}")
    found = []
    for who, audios in sorted(speakers.items()):
        for audio in audios[:per_speaker]:
            name = audio.stem.removeprefix("mic_")
            reference = audio.parents[2] / "REF" / who / f"ref_{name}.f0"
            if not reference.is_file():
                raise ValueError(f"{audio.name} has no reference {reference.name}")
            found.append(RecordingInfo(name, who, audio, reference, parse_reference(reference, shift_s)))
    return found


def leave_one_speaker_out_median(items: Sequence[RecordingInfo]) -> dict[str, float]:
    """Return, for each speaker, the median voiced reference f0 of all the other speakers' recordings.

    Raises:
        ValueError: the other speakers have no voiced reference frame.
    """
    speakers = sorted({item.speaker for item in items})
    medians = {}
    for who in speakers:
        parts = [item.track.f0_hz[item.track.voiced] for item in items if item.speaker != who]
        voiced = numpy.concatenate(parts) if parts else numpy.empty(0)
        if voiced.size == 0:
            raise ValueError(f"no voiced reference frame for the other speakers of {who!r}")
        medians[who] = float(numpy.median(voiced))
    return medians


def baseline_tracks(items: Sequence[RecordingInfo]) -> dict[str, Track]:
    """Return, for each recording, a track at its reference times at the other speakers' median f0, always voiced."""
    medians = leave_one_speaker_out_median(items)
    return {
        item.id: make_track(item.track.times_s, numpy.full(item.track.times_s.shape, medians[item.speaker]))
        for item in items
    }


def compare_tracks(
    tools: Mapping[str, Any],
    dataset: Dataset,
    references: Mapping[str, Track],
    settings: CompareSettings | None = None,
    group: str = "speaker",
) -> Comparisons:
    """Run `compare` over the four pitch metrics, with speaker intervals by default."""
    return compare(
        tools,
        dataset,
        dict(METRICS),
        references,
        group=group,
        settings=settings or CompareSettings(intervals=Resampling(min_groups=20, seed=SEED)),
    )


def estimator_tool() -> Tool:
    """Return the one f0-track estimator: `audio.voice_features` on its `praat` stack."""
    return Tool(sl.audio.VoiceFeatures(output="track", features=("f0_hz", "f0_strength")), stack="praat")


def noise_gain(speech_rms: float, noise_rms: float, snr_db: float) -> float:
    """Return the gain for `signal.mix` that puts the noise `snr_db` below the speech, by RMS.

    Raises:
        ValueError: either RMS is not over 0.
    """
    if speech_rms <= 0 or noise_rms <= 0:
        raise ValueError(f"SNR needs a non-silent speech and noise, got RMS {speech_rms} and {noise_rms}")
    return speech_rms / noise_rms * 10 ** (-snr_db / 20)


def noise_segment(samples: numpy.ndarray, frames: int) -> numpy.ndarray:
    """Return `samples` truncated or tiled to exactly `frames` samples, for `signal.mix`."""
    if frames <= 0 or samples.size == 0:
        raise ValueError(f"a noise segment needs frames and samples, got {frames} and {samples.size}")
    return numpy.resize(numpy.asarray(samples), frames)


def _rms(samples: numpy.ndarray) -> float:
    """Return the root mean square of `samples`."""
    return float(numpy.sqrt(numpy.mean(numpy.asarray(samples, dtype=numpy.float64) ** 2)))


def _mono_16k(path: Path) -> Audio:
    """Return `path` as mono audio at 16 kHz, keeping its first channel, by `signal.resample`."""
    audio = open_audio(path)
    mono = Audio.from_array(audio.read(reader=READER)[0].astype(numpy.float32)[None, :], float(audio.sampling_rate))
    if audio.sampling_rate == TARGET_RATE:
        return mono
    resampled = sl.signal.resample(mono, target_rate=TARGET_RATE).outputs["series"]
    if not isinstance(resampled, Audio):
        raise TypeError(f"`signal.resample` gave {type(resampled).__name__}, not Audio")
    return resampled


def _prepared_audio(speech: Audio, noise: numpy.ndarray | None, snr_db: float | None) -> Audio:
    """Return `speech` clean, or mixed with `noise` at `snr_db` by `signal.mix`."""
    if noise is None or snr_db is None:
        return speech
    gain = noise_gain(_rms(speech.read()[0]), _rms(noise), snr_db)
    mixed = sl.signal.mix(
        [speech, Audio.from_array(numpy.asarray(noise, dtype=numpy.float32)[None, :], TARGET_RATE)], gains=[1.0, gain]
    ).outputs["mixed"]
    if not isinstance(mixed, Audio):
        raise TypeError(f"`signal.mix` gave {type(mixed).__name__}, not Audio")
    return mixed


def _noise_segment_for(
    index: int, frames: int, noise_files: Sequence[Path] | None, rng: numpy.random.Generator
) -> numpy.ndarray:
    """Return the noise segment of one recording: from `noise_files` in order, else white noise from `rng`."""
    if noise_files:
        samples = _mono_16k(noise_files[index % len(noise_files)]).read()[0]
        return noise_segment(samples, frames)
    return rng.standard_normal(frames).astype(numpy.float32)


def _prepare_dataset(
    recordings: Sequence[RecordingInfo],
    speech: Mapping[str, Audio],
    noise_segments: Mapping[str, numpy.ndarray],
    condition: tuple[str, float | None],
    out_dir: Path,
) -> tuple[Dataset | None, list[str], list[tuple[str, str, str]]]:
    """Return the dataset of `condition` as written files, the ids written, and preparation failures."""
    name, snr_db = condition
    records, prepared, failures = [], [], []
    for item in recordings:
        try:
            audio = _prepared_audio(speech[item.id], noise_segments.get(item.id), snr_db)
            path = out_dir / "audio" / name / f"{item.id}.wav"
            path.parent.mkdir(parents=True, exist_ok=True)
            sl.write_audio(audio, path, replace=True)
        except Exception as error:  # noqa: BLE001 - one recording's preparation stops no other recording
            failures.append((name, item.id, f"{type(error).__name__}: {error}"))
        else:
            prepared.append(item.id)
            records.append({"id": item.id, "entities": {"speaker": item.speaker}, "inputs": {"audio": str(path)}})
    if not records:
        return None, prepared, failures
    return sl.Dataset.from_records(records), prepared, failures


@dataclass(frozen=True)
class ReportMeta:
    """What the report says about the run, besides the comparisons."""

    per_speaker: int
    seed: int
    noise_source: str
    speakers: int
    prep_failures: tuple[tuple[str, str, str], ...] = ()
    shift_s: float = 0.0


def _cell(estimate: Any, percent: bool) -> str:  # noqa: ANN401 - an `Estimate` of `compare`
    """Return a value and its interval, scaled to percent where `percent`, or `-` for no value."""
    if estimate.value is None:
        return "-"
    scale = 100.0 if percent else 1.0
    value = f"{scale * estimate.value:.1f}"
    if estimate.low is None:
        return value
    return f"{value} [{scale * estimate.low:.1f}, {scale * estimate.high:.1f}]"


def _shared_row(comparison: Comparisons, tool: str, metric: str) -> Any:  # noqa: ANN401 - a `ScoreRow` of `compare`
    """Return the `shared` estimate of `tool` for `metric`."""
    return next(row.shared for row in comparison.by_metric[metric].scores if row.tool == tool)


def _alignment_dropped(comparison: Comparisons, references: Mapping[str, Track]) -> dict[str, Any]:
    """Return, by tool and recording, how many reference times aligned and how many were dropped."""
    first = next(iter(comparison.by_metric.values()))
    found: dict[str, Any] = {}
    for tool, given in first.outputs.items():
        found[tool] = {}
        for item, value in given.items():
            if item not in references:
                continue
            try:
                counts = counts_for(references[item], value)
            except Exception as error:  # noqa: BLE001 - an output the metric could not read has no alignment
                found[tool][item] = {"error": type(error).__name__}
            else:
                found[tool][item] = {"aligned": counts.aligned, "dropped": counts.dropped}
    return found


def _failure_lines(results: Mapping[str, Comparisons], prep_failures: Sequence[tuple[str, str, str]]) -> list[str]:
    """Return one line per condition and tool outcome that is not a score, and per preparation failure."""
    lines = [f"preparation failed: {name} on {item}: {message}" for name, item, message in prep_failures]
    for condition, comparison in results.items():
        first = next(iter(comparison.by_metric.values()))
        counts = Counter((i.tool, i.outcome, i.fault_type) for i in first.items if i.outcome != "scored")
        for (tool, outcome, fault), number in sorted(counts.items(), key=str):
            lines.append(f"{condition}: {tool} {outcome} {number}: {fault or 'no fault type'}")
    return lines


def build_report(
    results: Mapping[str, Comparisons],
    meta: ReportMeta,
    references: Mapping[str, Track],
) -> tuple[str, dict[str, Any]]:
    """Return the one Markdown table and the JSON behind it, with the counts of every share."""
    if not results:
        raise ValueError("no condition was compared")
    first = next(iter(results.values()))
    tools = [row.tool for row in next(iter(first.by_metric.values())).scores]
    header = [
        "condition",
        "estimator",
        "gross_pitch_error %",
        "fine_pitch_error (cents)",
        "voicing_recall %",
        "voicing_false_alarm %",
        "scored",
        "failed",
    ]
    rows = []
    for condition, comparison in results.items():
        for tool in tools:
            row = next(r for r in next(iter(comparison.by_metric.values())).scores if r.tool == tool)
            cells = [_cell(_shared_row(comparison, tool, name), name != "fine_pitch_error") for name in METRICS]
            rows.append([condition, tool, *cells, str(row.scored), str(row.failed)])
    table = "| " + " | ".join(header) + " |\n| " + " | ".join("---" for _ in header) + " |"
    table += "".join("\n| " + " | ".join(row) + " |" for row in rows)
    failures = _failure_lines(results, meta.prep_failures)
    failure_lines = [f"- {line}" for line in failures] or ["- none"]
    definition_lines = [f"- {name}: {definition}" for name, definition in DEFINITIONS.items()]
    lines = [
        "# Pitch trackers on PTDB-TUG",
        "",
        f"Sample: {meta.per_speaker} recordings of each speaker, the first by name, "
        f"{meta.speakers} speakers. No download. Source: {SOURCE}",
        f"Noise: {meta.noise_source}. Clean is as recorded apart from mono and 16 kHz preparation.",
        f'Estimator: {ESTIMATOR_NAME}, `audio.voice_features` with `output="track"`, features `f0_hz` and '
        "`f0_strength`, stack `praat` (FCPE, fixed 10 ms frames). `opensmile` gives a summary only, so it has "
        "no f0 track to score.",
        f"Baseline: {BASELINE_NAME}: one fixed pitch, always voiced, the median voiced reference f0 of the "
        "other speakers, at every recording of a speaker.",
        "Alignment: the estimate is interpolated to the reference times only within one estimate step; at the "
        "edges the nearest frame is used up to one step past it, and farther times are dropped (see the JSON).",
        "",
        f"Reference values are every 10 ms from 16 ms, moved by {1000 * meta.shift_s:g} ms.",
        "",
        "Definitions:",
        *definition_lines,
        "",
        table,
        "",
        "## Failures",
        "",
        *failure_lines,
        "",
        "## Notes",
        "",
        "- Table values are the `shared` estimate of `compare`: the recordings every tool scored, so the tools "
        "are compared on the same recordings. `own`, differences and every recording are in the JSON.",
        '- Intervals resample speakers (`group="speaker"`); a value with no interval has a reason in the JSON.',
        "- A failed recording is counted in `failed`, not in the shared value. A reference f0 of 0 is unvoiced.",
    ]
    payload: dict[str, Any] = {
        "dataset": "PTDB-TUG",
        "source": SOURCE,
        "license": LICENSE,
        "sample": {"per_speaker": meta.per_speaker, "speakers": meta.speakers},
        "seed": meta.seed,
        "reference_shift_s": meta.shift_s,
        "noise": {"source": meta.noise_source, "snr_db": [snr for _, snr in CONDITIONS if snr is not None]},
        "definitions": dict(DEFINITIONS),
        "prep_failures": [
            {"condition": name, "item": item, "message": message} for name, item, message in meta.prep_failures
        ],
        "conditions": {
            condition: {
                "comparisons": comparison.to_dict(),
                "alignment": _alignment_dropped(comparison, references),
            }
            for condition, comparison in results.items()
        },
    }
    return "\n".join(lines) + "\n", payload


@dataclass(frozen=True)
class Sample:
    """What is compared: recordings of each speaker, the seed of noise and intervals, and the shift of references."""

    per_speaker: int = PER_SPEAKER
    seed: int = SEED
    shift_s: float = 0.0


def run_all(
    root: Path, out: Path, noise_dir: Path | None = None, sample: Sample = Sample()
) -> tuple[str, dict[str, Any]]:
    """Run the comparison on the unpacked folder at `root` and write `report.md` and `report.json` to `out`."""
    recordings = discover_recordings(root, sample.per_speaker, sample.shift_s)
    references = {item.id: item.track for item in recordings}
    baselines = baseline_tracks(recordings)
    speech = {item.id: _mono_16k(item.audio) for item in recordings}
    noise_files: list[Path] | None = None
    if noise_dir is not None:
        if not noise_dir.is_dir():
            raise ValueError(f"no noise folder at {noise_dir}")
        noise_files = sorted(p for p in noise_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".wav")
        if not noise_files:
            raise ValueError(f"no .wav in the noise folder {noise_dir}")
    rng = numpy.random.default_rng(sample.seed)
    noise_segments = {
        item.id: _noise_segment_for(index, speech[item.id].frames, noise_files, rng)
        for index, item in enumerate(recordings)
    }
    results: dict[str, Comparisons] = {}
    prep_failures: list[tuple[str, str, str]] = []
    for condition in CONDITIONS:
        dataset, prepared, failures = _prepare_dataset(recordings, speech, noise_segments, condition, out)
        prep_failures.extend(failures)
        if dataset is None:
            continue
        tools: dict[str, Any] = {
            ESTIMATOR_NAME: estimator_tool(),
            BASELINE_NAME: {item_id: baselines[item_id] for item_id in prepared},
        }
        results[condition[0]] = compare_tracks(
            tools,
            dataset,
            {item_id: references[item_id] for item_id in prepared},
            settings=CompareSettings(
                port="tracks", between_tools=False, intervals=Resampling(min_groups=20, seed=sample.seed)
            ),
        )
    if not results:
        raise ValueError(f"no condition could be prepared; see the preparation failures in {out}")
    noise_source = f"white noise, seed {sample.seed}" if noise_files is None else f"folder {noise_dir}"
    meta = ReportMeta(
        per_speaker=sample.per_speaker,
        seed=sample.seed,
        noise_source=noise_source,
        speakers=len({item.speaker for item in recordings}),
        prep_failures=tuple(prep_failures),
        shift_s=sample.shift_s,
    )
    text, payload = build_report(results, meta, references)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(text, encoding="utf-8")
    (out / "report.json").write_text(json.dumps(payload, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    print(text, end="")
    return text, payload


def main(given: Sequence[str] | None = None) -> None:
    """Run the comparison named by the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, help="the unpacked PTDB-TUG folder")
    parser.add_argument("--out", type=Path, required=True, help="where report.md and report.json are written")
    parser.add_argument("--noise", type=Path, help="a folder of noise .wav files; else white noise from --seed")
    parser.add_argument("--per-speaker", type=int, default=PER_SPEAKER, help="recordings of each speaker")
    parser.add_argument("--seed", type=int, default=SEED, help="the seed of the white noise and the intervals")
    parser.add_argument("--shift-ms", type=float, default=0.0, help="moves the reference values in time")
    parser.add_argument("--profile", type=Path, help="an execution profile file; else the packaged default")
    args = parser.parse_args(given)
    sample = Sample(args.per_speaker, args.seed, args.shift_ms / 1000)
    if args.profile is None:
        run_all(args.root, args.out, args.noise, sample)
        return
    with sl.use(execution=ExecutionProfile.load(args.profile)):
        run_all(args.root, args.out, args.noise, sample)


if __name__ == "__main__":
    main()
