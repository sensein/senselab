"""The turn-taking tasks against 1.x `turn_taking_projection` on dyads made of LibriSpeech speakers."""

import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy
import pytest
import turn_taking_fixture as fx
from senselab.audio.tasks.turn_taking import backchannels, events
from senselab.signal.tasks import mask_by_label, series
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.compare import RunConfigFile, Threshold
from senselab_core.runtime.fetch import DataManifest, default_cache_root, fetch
from senselab_core.testing.golden import check_reference, reference_python, run_golden
from senselab_core.testing.workers import RealWorkers

ROOT = Path(__file__).resolve().parents[6]
LIBRISPEECH = ROOT / "benchmarks" / "manifests" / "librispeech-test-clean.yaml"
GENERATOR = ROOT / "benchmarks" / "turn_taking_golden_1x.py"
DYADS = 2
"""How many dyads the parity run compares."""
ONE_X_PYTHON = "TURN_TAKING_1X_PYTHON"
"""The variable naming the interpreter of the synced 1.x checkout of `REFERENCE_1X`."""
MODULE_1X = "senselab.audio.tasks.turn_taking_projection"
"""The 1.x module a reference interpreter imports and a 2.x one lacks."""
REFERENCE_1X = "156acfc2a3befcca4d38fb44d240e61bd89c0ca5"
"""The alpha commit the parity runs against."""
MEASURES = ("p_now", "p_future", "vad", "p_bc")
SHIFTS = {
    "gap": "gap_s",
    "p_now_mean": "p_now_next_mean",
    "p_now_at_change": "p_now_next_at_change",
    "p_future_mean": "p_future_next_mean",
    "projected": "projected",
    "lead": "lead_s",
}
"""The 1.x key of each column of `shifts`."""
PAUSES = {"p_shift": "p_shift", "correct": "correct", "with_backchannel": "backchannel_in_pause"}
"""The 1.x key of each compared column of `pauses`."""


def _floats(hexed: str) -> numpy.ndarray:
    return numpy.frombuffer(bytes.fromhex(hexed), dtype="<f8")


def compare_frames(item: Mapping[str, Any], got: Intervals, bound: Threshold) -> float:
    """Check `got` against the 1.x frames of `item` and return the largest absolute difference.

    Raises:
        AssertionError: another number of frames, a frame ending at another time, or a value outside `bound`.
    """
    assert got.values is not None
    assert numpy.array_equal(got.end_ns, numpy.round(_floats(item["frames"]["time"]) * fx.S)), item["id"]
    worst = 0.0
    for measure in MEASURES:
        for letter, speaker in zip("ab", item["speakers"], strict=True):
            want = _floats(item["frames"][f"{measure}_{letter}"])
            found = numpy.array(fx.column(got, f"{measure}.{speaker}"))
            difference = float(numpy.abs(found - want).max())
            assert numpy.allclose(found, want, rtol=bound.rtol, atol=bound.atol), (item["id"], measure, difference)
            worst = max(worst, difference)
    return worst


def compare_rows(found: Intervals, want: Sequence[Mapping[str, Any]], columns: Mapping[str, str]) -> None:
    """Check the `columns` of `found`, each named by its 1.x key, against the 1.x event rows `want`.

    Raises:
        AssertionError: another number of rows, or a value more than 1 ns of seconds apart.
    """
    assert len(found.start_ns) == len(want)
    for name, key in columns.items():
        wanted = [math.nan if row[key] is None else float(row[key]) for row in want]
        assert fx.column(found, name) == pytest.approx(wanted, abs=1 / fx.S, nan_ok=True), name


@pytest.mark.usecase
@pytest.mark.model
def test_a_dyad_reads_as_1x_reads_it(tmp_path: Path, real_worker: RealWorkers, record_property: Any) -> None:  # noqa: ANN401
    """Channels are 1.x's bit for bit, frames within the `value` threshold, and shifts and pauses 1.x's rows."""
    python = reference_python(ONE_X_PYTHON, REFERENCE_1X, MODULE_1X)
    archive = fetch(DataManifest.load(LIBRISPEECH), cache_root=default_cache_root())["test-clean.tar.gz"]
    golden = run_golden(python, GENERATOR, archive, DYADS, tmp_path / "turn_taking.json", device="cpu")
    bound = RunConfigFile.load().thresholds.by_name["value"]
    worker = real_worker("audio.turn_taking", "maai")
    worst, counts = 0.0, []
    for item in golden["items"]:
        mix = Audio.from_array(_floats(item["samples"]).astype(numpy.float32)[None, :], golden["rate"])
        turns, ipus = (fx.intervals(*item[k], clock=mix.anchor.clock_id) for k in ("turns", "ipus"))
        channels = fx.run(mask_by_label, {"series": mix, "spans": turns}, {})["masked"]
        assert [c.name for c in channels.channels] == item["speakers"]
        want = numpy.stack([_floats(c) for c in item["channels"]])
        assert numpy.array_equal(series.samples_of(channels), want.astype(numpy.float32)), item["id"]

        inputs = {"audio": wire_form(channels)}
        [result] = worker.run([{"id": item["id"], "inputs": inputs}], {"backend_params": {}})
        assert "outputs" in result, result.get("error")
        frames = from_wire_form(result["outputs"]["frames"])
        assert isinstance(frames, Intervals)
        worst = max(worst, compare_frames(item, frames, bound))

        exact = _frames_1x(item, frames)
        listened = fx.run(backchannels, {"ipus": ipus, "turns": turns}, {})["backchannels"]
        out = fx.run(events, {"frames": exact, "turns": turns, "ipus": ipus, "backchannels": listened}, {})
        compare_rows(out["shifts"], item["events"]["shifts"], SHIFTS)
        compare_rows(out["pauses"], item["events"]["pauses"], PAUSES)
        counts.append([len(out[k].start_ns) for k in ("shifts", "pauses", "backchannels")])
    record_property("max_abs_difference", worst)
    record_property("shifts_pauses_backchannels", counts)
    assert all(min(found) >= 1 for found in counts)


def _frames_1x(item: Mapping[str, Any], like: Intervals) -> Intervals:
    """Return the 1.x frames of `item` as the frames `like`, so that the events compare the rules alone."""
    letters = dict(zip(item["speakers"], "ab", strict=True))
    named = (name.split(".", 1) for name in like.value_names)
    columns = [_floats(item["frames"][f"{measure}_{letters[speaker]}"]) for measure, speaker in named]
    return like.model_copy(update={"values": numpy.column_stack(columns)})


@pytest.mark.logic
def test_a_2x_interpreter_is_refused_as_the_1x_reference() -> None:
    """This environment is 2.x: it has no `senselab.audio.tasks.turn_taking_projection`, so it is not a reference."""
    with pytest.raises(AssertionError, match=REFERENCE_1X):
        check_reference(sys.executable, REFERENCE_1X, MODULE_1X)


@pytest.mark.logic
def test_frames_and_rows_are_compared_in_count_time_and_value() -> None:
    """Equal frames and rows pass; another count, a shifted frame or a value past the bound fails."""
    ends = numpy.arange(1, 6) * (fx.S // 10)
    values = numpy.random.default_rng(0).uniform(0.2, 0.8, (5, 8))
    names = [f"{m}.{s}" for m in MEASURES for s in ("x", "y")]

    def made(values: numpy.ndarray, late: int = 0) -> Intervals:
        given = {"start_ns": ends + late - fx.S // 10, "end_ns": ends + late, "label": numpy.arange(len(ends))}
        units = ("1",) * len(names)
        return Intervals(
            **given, clock_id="c", time_step_ns=fx.S // 10, value_names=names, value_units=units, values=values
        )

    hexed = {
        f"{measure}_{letter}": values[:, k].astype("<f8").tobytes().hex()
        for k, (measure, letter) in enumerate((m, a) for m in MEASURES for a in "ab")
    }
    item = {"id": "u", "speakers": ["x", "y"], "frames": {"time": (ends / fx.S).astype("<f8").tobytes().hex(), **hexed}}
    bound = Threshold(rtol=0.0, atol=1e-3)
    assert compare_frames(item, made(values), bound) == 0.0
    exact = _frames_1x(item, made(values * 0))
    assert exact.values is not None and numpy.array_equal(exact.values, values)
    for bad in (made(values, late=1), made(values + 5e-3)):
        with pytest.raises(AssertionError):
            compare_frames(item, bad, bound)
    rows = [{"p": v} for v in values[:, 0]]
    compare_rows(made(values), rows, {"p_now.x": "p"})
    for wrong in (rows[1:], [{"p": None}, *rows[1:]]):
        with pytest.raises(AssertionError):
            compare_rows(made(values), wrong, {"p_now.x": "p"})
