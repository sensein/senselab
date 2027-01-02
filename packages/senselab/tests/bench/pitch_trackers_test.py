"""`benchmarks/pitch_trackers.py`: scoring of pitch tracks on a made tone, the baseline, and the sample."""

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy
import pytest
from senselab.evaluation import CompareSettings, Resampling

pytestmark = pytest.mark.logic

BENCHMARKS = Path(__file__).resolve().parents[4] / "benchmarks"
FEW = CompareSettings(intervals=Resampling(min_groups=2, min_differing=0, draws=200))


def _module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("pitch_trackers", BENCHMARKS / "pitch_trackers.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


bench = _module()


def _track(f0: list[float]) -> Any:  # noqa: ANN401 - a `Track` of the loaded benchmark module
    times = numpy.arange(len(f0)) * 0.01
    return bench.make_track(times, numpy.array(f0, dtype=numpy.float64))


def _recordings() -> tuple[dict[str, Any], dict[str, str]]:
    references = {
        "a1": _track([200.0, 200.0, 200.0, float("nan")]),
        "b1": _track([100.0, 100.0, 100.0, float("nan")]),
    }
    return references, {"a1": "ann", "b1": "bob"}


def _dataset(speakers: dict[str, str]) -> object:
    import senselab as sl

    return sl.Dataset.from_records([{"id": i, "entities": {"speaker": who}} for i, who in speakers.items()])


def _items(references: dict[str, Any], speakers: dict[str, str]) -> list[Any]:
    return [
        bench.RecordingInfo(i, speakers[i], Path("unused.wav"), Path("unused.txt"), track)
        for i, track in references.items()
    ]


def test_a_perfect_estimator_scores_no_errors() -> None:
    """The same track as the reference: no gross error, no fine error, every voicing call right."""
    references, speakers = _recordings()
    result = bench.compare_tracks({"perfect": dict(references)}, _dataset(speakers), references, settings=FEW)
    gross, fine, recall, false_alarm = (result.by_metric[name].scores[0].shared for name in bench.METRICS)
    assert gross.value == 0.0 and fine.value == 0.0 and recall.value == 1.0 and false_alarm.value == 0.0
    assert result.by_metric["gross_pitch_error"].scores[0].shared_numerator == 0
    assert result.by_metric["gross_pitch_error"].scores[0].shared_denominator == 6


def test_half_the_pitch_is_a_gross_error_on_every_both_voiced_frame() -> None:
    """Half the pitch is 50% off, over the 20% gross limit, on every frame voiced in both."""
    references, speakers = _recordings()
    half = {
        i: bench.make_track(
            numpy.arange(4) * 0.01,
            numpy.array([f / 2 if numpy.isfinite(f) else f for f in t.f0_hz], dtype=numpy.float64),
        )
        for i, t in references.items()
    }
    result = bench.compare_tracks({"half": half}, _dataset(speakers), references, settings=FEW)
    gross, fine, recall, _ = (result.by_metric[name].scores[0].shared for name in bench.METRICS)
    assert gross.value == 1.0 and recall.value == 1.0
    assert result.by_metric["gross_pitch_error"].scores[0].shared_numerator == 6
    assert result.by_metric["gross_pitch_error"].scores[0].shared_denominator == 6
    assert fine.value is None and result.by_metric["fine_pitch_error"].scores[0].shared_denominator == 0


def test_the_baseline_uses_the_median_of_the_other_speakers_only() -> None:
    """Ann gets Bob's pitch and Bob gets Ann's, never their own."""
    references, speakers = _recordings()
    items = _items(references, speakers)
    baselines = bench.baseline_tracks(items)
    assert baselines["a1"].f0_hz.tolist() == [100.0, 100.0, 100.0, 100.0]
    assert baselines["b1"].f0_hz.tolist() == [200.0, 200.0, 200.0, 200.0]
    assert bench.leave_one_speaker_out_median(items) == {"ann": 100.0, "bob": 200.0}


def test_alignment_interpolates_between_frames_and_clamps_one_step_at_the_edges() -> None:
    """A reference time between estimate frames is interpolated; one step past an edge is kept, more is dropped."""
    reference = bench.make_track(numpy.array([-0.005, 0.005, 0.015, 0.025]), numpy.array([200.0, 205.0, 200.0, 200.0]))
    estimate = bench.make_track(numpy.array([0.0, 0.01]), numpy.array([200.0, 210.0]))
    aligned = bench.align(reference, estimate)
    assert aligned.aligned == 3 and aligned.dropped == 1
    assert aligned.est_f0.tolist() == pytest.approx([200.0, 205.0, 210.0])


def test_alignment_does_not_interpolate_across_an_unvoiced_frame() -> None:
    """Between a voiced and an unvoiced frame, the aligned frame is unvoiced, not interpolated."""
    reference = bench.make_track(numpy.array([0.005]), numpy.array([200.0]))
    estimate = bench.make_track(numpy.array([0.0, 0.01]), numpy.array([200.0, float("nan")]))
    counts = bench.counts_for(reference, estimate)
    assert counts.aligned == 1 and counts.both_voiced == 0 and counts.ref_voiced == 1


def test_a_failed_recording_counts_and_is_shown() -> None:
    """A tool that gives a fault for one recording is scored on the other and counted as failed."""
    from senselab_core.runtime.execution.executor import FaultRecord

    references, speakers = _recordings()
    tools = {"fragile": {"a1": references["a1"], "b1": FaultRecord.gap_of("Lost", "gone")}}
    result = bench.compare_tracks(tools, _dataset(speakers), references, settings=FEW)
    row = result.by_metric["gross_pitch_error"].scores[0]
    assert (row.scored, row.failed, row.own.items) == (1, 1, 1)
    assert any(i.outcome == "failed" and i.item == "b1" for i in result.by_metric["gross_pitch_error"].items)


def _write_recording(root: Path, speaker: str, name: str, f0: list[float]) -> None:
    """Write a recording and its reference where PTDB-TUG has them, with the corpus's four columns."""
    sex = "FEMALE" if speaker.startswith("F") else "MALE"
    for kind, file, text in (
        ("MIC", f"mic_{speaker}_{name}.wav", "RIFF"),
        ("REF", f"ref_{speaker}_{name}.f0", "".join(f"{v} {float(v > 0)} 90.5 0.9\n" for v in f0)),
    ):
        folder = root / sex / kind / speaker
        folder.mkdir(parents=True, exist_ok=True)
        (folder / file).write_text(text, encoding="utf-8")


def test_the_sample_takes_the_same_number_of_recordings_of_each_speaker(tmp_path: Path) -> None:
    """The first two recordings of each speaker, by name, each with the reference of its name."""
    for speaker, names in {"M01": ("sa2", "sa1"), "F01": ("sa1", "sa2", "si3")}.items():
        for name in names:
            _write_recording(tmp_path, speaker, name, [120.0, 0.0] if speaker == "M01" else [220.0])
    found = bench.discover_recordings(tmp_path, per_speaker=2)
    assert [(r.speaker, r.id) for r in found] == [
        ("F01", "F01_sa1"),
        ("F01", "F01_sa2"),
        ("M01", "M01_sa1"),
        ("M01", "M01_sa2"),
    ]
    assert found[3].track.voiced.tolist() == [True, False]


def test_reference_values_are_every_10_ms_from_the_middle_of_the_first_window(tmp_path: Path) -> None:
    """The files hold no times: a row with another number of columns is refused, never read as a time and an f0."""
    _write_recording(tmp_path, "F01", "sa1", [200.0, 210.0, 0.0])
    path = tmp_path / "FEMALE" / "REF" / "F01" / "ref_F01_sa1.f0"
    assert bench.parse_reference(path).times_s.tolist() == pytest.approx([0.016, 0.026, 0.036])
    assert bench.parse_reference(path, -0.01).times_s[0] == pytest.approx(0.006)
    path.write_text("0.01 200.0\n0.02 210.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not rows of f0"):
        bench.parse_reference(path)


def test_a_speaker_with_fewer_recordings_than_the_sample_is_refused(tmp_path: Path) -> None:
    """The sample is the same number of each speaker, so a short speaker is named, not padded."""
    _write_recording(tmp_path, "F01", "sa1", [220.0])
    for name in ("sa1", "sa2"):
        _write_recording(tmp_path, "M01", name, [120.0])
    with pytest.raises(ValueError, match="F01"):
        bench.discover_recordings(tmp_path, per_speaker=2)


def test_snr_gain_scales_noise_to_the_speech_level() -> None:
    """At 20 dB the noise RMS is a tenth of the speech RMS; at 0 dB it is equal."""
    assert bench.noise_gain(1.0, 0.5, 20.0) == pytest.approx(0.2)
    assert bench.noise_gain(2.0, 1.0, 0.0) == pytest.approx(2.0)


def test_a_noise_segment_is_truncated_or_tiled_to_the_speech_length() -> None:
    """The segment given to `signal.mix` has exactly the speech length."""
    assert bench.noise_segment(numpy.array([1.0, 2.0, 3.0]), 5).tolist() == [1.0, 2.0, 3.0, 1.0, 2.0]
    assert bench.noise_segment(numpy.array([1.0, 2.0, 3.0]), 2).tolist() == [1.0, 2.0]


def test_the_report_has_one_table_with_intervals_and_counts_behind_the_shares() -> None:
    """The Markdown table shows shared values and the JSON carries the numerator and denominator."""
    references, speakers = _recordings()
    tools = {"perfect": dict(references), bench.BASELINE_NAME: bench.baseline_tracks(_items(references, speakers))}
    result = bench.compare_tracks(tools, _dataset(speakers), references, settings=FEW)
    meta = bench.ReportMeta(per_speaker=1, seed=0, noise_source="white noise, seed 0", speakers=2)
    text, payload = bench.build_report({"clean": result}, meta, references)
    assert text.count("\n| --- |") == 1
    assert "| clean | perfect | 0.0" in text and "| clean |" in text
    assert "gross_pitch_error" in text and "20 %" in text
    held = json.loads(json.dumps(payload))
    gross = held["conditions"]["clean"]["comparisons"]["by_metric"]["gross_pitch_error"]["scores"]
    perfect = next(row for row in gross if row["tool"] == "perfect")
    assert perfect["shared_numerator"] == 0 and perfect["shared_denominator"] == 6
