"""The turn-taking tasks against 1.x `turn_taking_projection` on dyads made of LibriSpeech speakers."""

import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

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
EVENTS_1X = ("shifts", "pauses", "backchannel_opportunities", "backchannels")
"""The kinds of 1.x event; each dyad of the parity run holds one at least."""
SHIFTS = {
    "gap": "gap_s",
    "p_now_mean": "p_now_next_mean",
    "p_now_at_change": "p_now_next_at_change",
    "p_future_mean": "p_future_next_mean",
    "projected": "projected",
    "lead": "lead_s",
}
"""The 1.x key of each column of `shifts`; in a 1.x summary a key is a path."""
PAUSES = {"p_shift": "p_shift", "correct": "correct", "with_backchannel": "backchannel_in_pause"}
"""As `SHIFTS`, for the columns of `pauses` that 1.x holds as numbers."""
PAUSE_SUMMARY = {
    "pauses": "n_pauses",
    "pauses_with_backchannel": "n_with_backchannel",
    "pause_shifts": "n_shift",
    "pause_holds": "n_hold",
    "pause_accuracy": "accuracy",
    "pause_balanced_accuracy": "balanced_accuracy",
    "pause_p_shift_at_shifts": "mean_p_shift_at_shifts",
    "pause_p_shift_at_holds": "mean_p_shift_at_holds",
    "pause_auc": "auc",
}
SPEAKER = {
    "speech": "speech_s",
    "turns": "n_turns",
    "ipus": "n_ipus",
    "turn_ends": "turn_ends.n",
    "turn_ends_p_now": "turn_ends.mean_p_now_next",
    "turn_ends_projected": "turn_ends.projected_rate",
    "turn_ends_lead": "turn_ends.mean_lead_s",
    "turn_takes": "turn_takes.n",
    "turn_takes_gap": "turn_takes.mean_gap_s",
    "turn_takes_gap_median": "turn_takes.median_gap_s",
    "turn_takes_p_now": "turn_takes.mean_p_now_self_before",
    **{name: f"pauses_after_own_ipus.{key}" for name, key in PAUSE_SUMMARY.items()},
    "backchannels": "backchannel.n_produced",
    "backchannel_rate": "backchannel.produced_per_min_of_other_speech",
    "backchannels_timed": "backchannel.timed_fraction",
    "p_bc_at_onset": "backchannel.mean_p_bc_at_onset",
    "opportunities": "backchannel.n_opportunities",
    "opportunities_answered": "backchannel.n_answered",
    "responsiveness": "backchannel.responsiveness",
    "opportunity_rate": "backchannel.opportunities_per_min_of_other_speech",
}
DYAD = {
    "shifts": "n_shifts",
    "shifts_p_now": "mean_p_now_next",
    "shifts_projected": "projected_rate",
    **{name: f"pauses.{key}" for name, key in PAUSE_SUMMARY.items()},
}
MEANS = {
    **dict.fromkeys(
        ("p_now_mean", "p_future_mean", "turn_ends_p_now", "turn_takes_p_now", "shifts_p_now"), "projection_window_s"
    ),
    **dict.fromkeys(("p_shift", "pause_p_shift_at_shifts", "pause_p_shift_at_holds"), "pause_read_s"),
}
"""The columns that average a window's frames, or such averages. 1.x averages the frames in float32. By setting."""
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


class Row1x(NamedTuple):
    """A 1.x row as 2.x states it: its label, its times in seconds and its values by 2.x column, NaN for a None."""

    label: Any
    start: float
    end: float
    values: Mapping[str, float]


def _values_1x(held: Mapping[str, Any], columns: Mapping[str, str]) -> dict[str, float]:
    found = {}
    for name, path in columns.items():
        value: Any = held
        for key in path.split("."):
            value = value[key]
        found[name] = math.nan if value is None else float(value)
    return found


def tables_1x(item: Mapping[str, Any]) -> dict[str, list[Row1x]]:
    """Return what 1.x read of `item` as the rows of each output of `audio.turn_taking_events`.

    1.x lists each speaker's opportunities and backchannels apart and has them name each other by their place there;
    2.x lists both speakers' by time and names a row.
    """
    speakers, read = item["speakers"], item["read"]
    events_1x, whole = read["events"], float(_floats(item["frames"]["time"])[-1])

    def by_time(rows: Sequence[Mapping[str, Any]], who: str, at: str) -> tuple[list[Any], dict[tuple[str, int], int]]:
        own = [(row, (s, k)) for s in speakers for k, row in enumerate(r for r in rows if r[who] == s)]
        own.sort(key=lambda pair: pair[0][at])
        return [row for row, _ in own], {place: n for n, (_, place) in enumerate(own)}

    peaks, peak_rows = by_time(events_1x["backchannel_opportunities"], "listener", "time")
    heard, heard_rows = by_time(events_1x["backchannels"], "speaker", "start")

    def named(rows: Mapping[tuple[str, int], int], speaker: str, place: int | None) -> float:
        return math.nan if place is None else float(rows[speaker, place])

    def called(outcome: str | None) -> float:
        return math.nan if outcome is None else float(outcome == "shift")

    return {
        "shifts": [
            Row1x(r["to"], min(ends := (r["prev_end"], r["next_start"])), max(ends), _values_1x(r, SHIFTS))
            for r in events_1x["shifts"]
        ],
        "pauses": [
            Row1x(
                r["last"],
                r["start"],
                r["end"],
                {**_values_1x(r, PAUSES), "shift": called(r["outcome"]), "projected_shift": called(r["predicted"])},
            )
            for r in events_1x["pauses"]
        ],
        "opportunities": [
            Row1x(
                r["listener"],
                r["time"] - 1 / FRAME_RATE,
                r["time"],
                {"p_bc": r["p_bc"], "answered_by": named(heard_rows, r["listener"], r["answered_by"])},
            )
            for r in peaks
        ],
        "backchannels": [
            Row1x(
                r["speaker"],
                r["start"],
                r["end"],
                {
                    **_values_1x(r, {"p_bc_at_onset": "p_bc_at_onset"}),
                    "answers": named(peak_rows, r["speaker"], r["answers"]),
                },
            )
            for r in heard
        ],
        "speakers": [Row1x(s, 0.0, whole, _values_1x(read["speakers"][s], SPEAKER)) for s in speakers],
        "dyad": [Row1x("dyad", 0.0, whole, _values_1x(read["overall"], DYAD))],
    }


def rows_apart(found: Intervals, want: Sequence[Row1x]) -> list[str]:
    """Return what of `found` differs from the 1.x rows `want`: their count, labels, times or a column.

    A column in `MEANS` may differ by the rounding of 1.x's float32 mean, any other and the times by 1 ns of seconds.
    """
    if len(found.start_ns) != len(want):
        return [f"{len(found.start_ns)} rows, 1.x has {len(want)}"]
    if want and set(found.value_names) != set(want[0].values):
        return [f"columns {found.value_names}, 1.x has {sorted(want[0].values)}"]
    got: dict[str, Any] = {name: fx.column(found, name) for name in found.value_names}
    wanted: dict[str, Any] = {name: [row.values[name] for row in want] for name in found.value_names}
    got |= {"start": [t / fx.S for t in found.start_ns.tolist()], "end": [t / fx.S for t in found.end_ns.tolist()]}
    wanted |= {"start": [row.start for row in want], "end": [row.end for row in want]}
    apart = []
    if (labels := found.label.tolist()) != [row.label for row in want]:
        apart.append(f"labels {labels}, 1.x has {[row.label for row in want]}")
    for name, values in got.items():
        within = (
            {"rel": _float32_mean_rtol(MEANS[name]), "abs": 0.0} if name in MEANS else {"rel": 0.0, "abs": 1 / fx.S}
        )
        if values != pytest.approx(wanted[name], nan_ok=True, **within):
            apart.append(f"{name}: {values}, 1.x has {wanted[name]}")
    return apart


def read_apart(item: Mapping[str, Any], frames: Intervals, turns: Intervals, ipus: Intervals) -> list[str]:
    """Return what `audio.backchannels` and `audio.turn_taking_events` read otherwise than 1.x did of `item`."""
    want = tables_1x(item)
    listened = fx.run(backchannels, {"ipus": ipus, "turns": turns}, {})["backchannels"]
    out = fx.run(events, {"frames": frames, "turns": turns, "ipus": ipus, "backchannels": listened}, {})
    assert out.keys() == want.keys()
    bare = [row._replace(values={}) for row in want["backchannels"]]
    apart = [f"{item['id']} audio.backchannels {text}" for text in rows_apart(listened, bare)]
    return apart + [f"{item['id']} {port} {text}" for port in out for text in rows_apart(out[port], want[port])]


@pytest.mark.usecase
@pytest.mark.model
def test_a_dyad_reads_as_1x_reads_it(tmp_path: Path, real_worker: RealWorkers, record_property: Any) -> None:  # noqa: ANN401
    """Channels and, on the CPU, frames are 1.x's bit for bit, else frames within `value`; every row is 1.x's."""
    python = reference_python(ONE_X_PYTHON, REFERENCE_1X, MODULE_1X)
    archive = fetch(DataManifest.load(LIBRISPEECH), cache_root=default_cache_root())["test-clean.tar.gz"]
    golden = run_golden(python, GENERATOR, archive, DYADS, tmp_path / "turn_taking.json", device="cpu")
    on_cpu = real_worker.device == "cpu"
    bound = Threshold(rtol=0.0, atol=0.0) if on_cpu else RunConfigFile.load().thresholds.by_name["value"]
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

        apart += read_apart(item, _frames_1x(item, frames), turns, ipus)
        counts.append([len(item["read"]["events"][k]) for k in EVENTS_1X])
    record_property("max_abs_difference", worst)
    record_property("_".join(EVENTS_1X), counts)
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
    rows = [Row1x(k, k / 10, (k + 1) / 10, dict(zip(names, row, strict=True))) for k, row in enumerate(values.tolist())]
    assert rows_apart(made(values), rows) == []
    assert rows_apart(made(values), rows[1:]) == ["5 rows, 1.x has 4"]
    assert len(rows_apart(made(values + 2 / fx.S), rows)) == len(names)
    assert [text.split(":")[0] for text in rows_apart(made(values, late=2), rows)] == ["start", "end"]
    assert rows_apart(made(values), [rows[0]._replace(label="z"), *rows[1:]])[0].startswith("labels")
    assert rows_apart(made(values), [row._replace(values={}) for row in rows])[0].startswith("columns")
    missing = rows[0]._replace(values={**rows[0].values, "p_bc.y": math.nan})
    assert [text.split(":")[0] for text in rows_apart(made(values), [missing, *rows[1:]])] == ["p_bc.y"]


@pytest.mark.logic
def test_1x_opportunities_and_backchannels_name_each_other_by_row_in_time_order() -> None:
    """1.x counts within a speaker, `x` first; here `y`'s opportunity and backchannel come before `x`'s."""
    pauses = dict.fromkeys(PAUSE_SUMMARY.values())
    summary = dict.fromkeys(SPEAKER.values())
    nested: dict[str, Any] = {"pauses_after_own_ipus": pauses, "turn_ends": {}, "turn_takes": {}, "backchannel": {}}
    for path in summary:
        *outer, key = path.split(".")
        (nested[outer[0]] if outer else nested)[key] = None
    read = {
        "events": {
            "shifts": [],
            "pauses": [],
            "backchannel_opportunities": [
                {"listener": "x", "time": 0.5, "p_bc": 0.7, "answered_by": None},
                {"listener": "x", "time": 3.0, "p_bc": 0.8, "answered_by": 0},
                {"listener": "y", "time": 1.0, "p_bc": 0.9, "answered_by": 0},
            ],
            "backchannels": [
                {"speaker": "x", "start": 3.5, "end": 4.0, "p_bc_at_onset": 0.1, "answers": 1},
                {"speaker": "y", "start": 1.5, "end": 2.0, "p_bc_at_onset": 0.2, "answers": 0},
            ],
        },
        "speakers": {"x": nested, "y": nested},
        "overall": {"pauses": pauses, **dict.fromkeys(("n_shifts", "mean_p_now_next", "projected_rate"))},
    }
    time = numpy.array([5.0]).astype("<f8").tobytes().hex()
    tables = tables_1x({"speakers": ["x", "y"], "frames": {"time": time}, "read": read})
    peaks = [(row.label, row.end, row.values["answered_by"]) for row in tables["opportunities"]]
    assert peaks == [("x", 0.5, pytest.approx(math.nan, nan_ok=True)), ("y", 1.0, 0.0), ("x", 3.0, 1.0)]
    heard = [(row.label, row.start, row.values["answers"]) for row in tables["backchannels"]]
    assert heard == [("y", 1.5, 1.0), ("x", 3.5, 2.0)]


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

    rows = [Row1x(0, 0.0, 0.1, {"p_now_mean": wanted})]
    assert rows_apart(made(exact), rows) == []
    assert rows_apart(made(exact * (1 + 3 * _float32_mean_rtol("projection_window_s"))), rows)
