"""The turn-taking tasks against 1.x `turn_taking_projection` on dyads made of LibriSpeech speakers."""

import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy
import pytest
import turn_taking_fixture as fx
from hypothesis import given
from hypothesis import strategies as st
from senselab.audio.tasks.turn_taking import backchannels, events
from senselab.audio.tasks.turn_taking.maai import FRAME_RATE
from senselab.audio.tasks.turn_taking.settings import SETTINGS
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
MEANS = {"p_now_mean": "projection_window_s", "p_future_mean": "projection_window_s", "p_shift": "pause_read_s"}
"""The columns that are a mean over frames, which 1.x takes in float32, with the setting that is their window."""
UNIT_ROUNDOFF: float = 2.0**-24
"""The largest relative error of one float32 operation."""


def _floats(hexed: str) -> numpy.ndarray:
    return numpy.frombuffer(bytes.fromhex(hexed), dtype="<f8")


def frames_apart(item: Mapping[str, Any], got: Intervals, bound: Threshold) -> tuple[float, list[str]]:
    """Return the largest absolute difference of `got` from the 1.x frames of `item`, and what is outside `bound`.

    Raises:
        AssertionError: another number of frames, or a frame ending at another time.
    """
    assert got.values is not None
    assert numpy.array_equal(got.end_ns, numpy.round(_floats(item["frames"]["time"]) * fx.S)), item["id"]
    worst, apart = 0.0, []
    for measure in MEASURES:
        for letter, speaker in zip("ab", item["speakers"], strict=True):
            want = _floats(item["frames"][f"{measure}_{letter}"])
            found = numpy.array(fx.column(got, f"{measure}.{speaker}"))
            difference = float(numpy.abs(found - want).max())
            if not numpy.allclose(found, want, rtol=bound.rtol, atol=bound.atol):
                apart.append(f"{item['id']} frames {measure}.{speaker}: {difference}")
            worst = max(worst, difference)
    return worst, apart


def _float32_mean_rtol(window: str) -> float:
    """Return how far, relative to it, a float32 mean of the frames in the default `window` is from the exact mean."""
    frames: int = math.ceil(SETTINGS[window] * FRAME_RATE)
    return frames * UNIT_ROUNDOFF


def rows_apart(found: Intervals, want: Sequence[Mapping[str, Any]], columns: Mapping[str, str]) -> list[str]:
    """Return each of the `columns` of `found`, named by its 1.x key, that differs from the 1.x event rows `want`.

    A column in `MEANS` may differ by the rounding of 1.x's float32 mean, any other by 1 ns of seconds.
    """
    if len(found.start_ns) != len(want):
        return [f"{len(found.start_ns)} rows, 1.x has {len(want)}"]
    apart = []
    for name, key in columns.items():
        wanted = [math.nan if row[key] is None else float(row[key]) for row in want]
        within = {"rel": _float32_mean_rtol(MEANS[name])} if name in MEANS else {"abs": 1 / fx.S}
        got = fx.column(found, name)
        if got != pytest.approx(wanted, nan_ok=True, **within):
            apart.append(f"{name}: {got}, 1.x has {wanted}")
    return apart


@pytest.mark.usecase
@pytest.mark.model
def test_a_dyad_reads_as_1x_reads_it(tmp_path: Path, real_worker: RealWorkers, record_property: Any) -> None:  # noqa: ANN401
    """Channels are 1.x's bit for bit, frames within the `value` threshold, and shifts and pauses 1.x's rows."""
    python = reference_python(ONE_X_PYTHON, REFERENCE_1X, MODULE_1X)
    archive = fetch(DataManifest.load(LIBRISPEECH), cache_root=default_cache_root())["test-clean.tar.gz"]
    golden = run_golden(python, GENERATOR, archive, DYADS, tmp_path / "turn_taking.json", device="cpu")
    bound = RunConfigFile.load().thresholds.by_name["value"]
    worker = real_worker("audio.turn_taking", "maai")
    worst, counts, apart = 0.0, [], []
    for item in golden["items"]:
        mix = Audio.from_array(_floats(item["samples"]).astype(numpy.float32)[None, :], golden["rate"])
        turns, ipus = (fx.intervals(*item[k], clock=mix.anchor.clock_id) for k in ("turns", "ipus"))
        channels = fx.run(mask_by_label, {"series": mix, "spans": turns}, {})["masked"]
        assert [c.name for c in channels.channels] == item["speakers"]
        want = numpy.stack([_floats(c) for c in item["channels"]])
        if not numpy.array_equal(series.samples_of(channels), want.astype(numpy.float32)):
            apart.append(f"{item['id']} channels")

        inputs = {"audio": wire_form(channels)}
        [result] = worker.run([{"id": item["id"], "inputs": inputs}], {"backend_params": {}})
        assert "outputs" in result, result.get("error")
        frames = from_wire_form(result["outputs"]["frames"])
        assert isinstance(frames, Intervals)
        largest, outside = frames_apart(item, frames, bound)
        worst, apart = max(worst, largest), apart + outside

        exact = _frames_1x(item, frames)
        listened = fx.run(backchannels, {"ipus": ipus, "turns": turns}, {})["backchannels"]
        out = fx.run(events, {"frames": exact, "turns": turns, "ipus": ipus, "backchannels": listened}, {})
        for port, columns in (("shifts", SHIFTS), ("pauses", PAUSES)):
            apart += [f"{item['id']} {port} {text}" for text in rows_apart(out[port], item["events"][port], columns)]
        counts.append([len(out[k].start_ns) for k in ("shifts", "pauses", "backchannels")])
    record_property("max_abs_difference", worst)
    record_property("shifts_pauses_backchannels", counts)
    assert not apart, "\n".join(apart)
    assert all(min(found) >= 1 for found in counts), counts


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
    assert frames_apart(item, made(values), bound) == (0.0, [])
    exact = _frames_1x(item, made(values * 0))
    assert exact.values is not None and numpy.array_equal(exact.values, values)
    with pytest.raises(AssertionError):
        frames_apart(item, made(values, late=1), bound)
    assert len(frames_apart(item, made(values + 5e-3), bound)[1]) == len(names)
    rows = [{"p": v, "q": v} for v in values[:, 0]]
    both = {"p_now.x": "p", "p_now.y": "q"}
    assert rows_apart(made(values), rows, {"p_now.x": "p"}) == []
    assert rows_apart(made(values), rows[1:], both) == ["5 rows, 1.x has 4"]
    assert len(rows_apart(made(values + 2 / fx.S), [{"p": None, "q": None}, *rows[1:]], both)) == len(both)


@pytest.mark.logic
@given(st.lists(st.floats(0.0078125, 1, width=32), min_size=5, max_size=5))
def test_a_mean_may_differ_by_the_rounding_of_1x_s_float32_and_no_more(window: list[float]) -> None:
    """1.x's float32 mean of a window passes; an error of three times the bound does not."""
    x = numpy.array(window, dtype=numpy.float32)
    exact, wanted = float(x.astype(numpy.float64).mean()), float(x.mean())
    ends = numpy.array([fx.S // 10])

    def made(value: float) -> Intervals:
        return Intervals(
            start_ns=ends - fx.S // 10,
            end_ns=ends,
            label=numpy.arange(1),
            clock_id="c",
            time_step_ns=fx.S // 10,
            value_names=("p_now_mean",),
            value_units=("1",),
            values=numpy.array([[value]]),
        )

    rows, columns = [{"p": wanted}], {"p_now_mean": "p"}
    assert rows_apart(made(exact), rows, columns) == []
    assert rows_apart(made(exact * (1 + 3 * _float32_mean_rtol("projection_window_s"))), rows, columns)
