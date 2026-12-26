"""`benchmarks/localize_events_scores.py`: how a reply is scored and what the numbers are said to mean."""

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

pytestmark = pytest.mark.logic

BENCHMARKS = Path(__file__).resolve().parents[4] / "benchmarks"


def _module(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, BENCHMARKS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


scores = _module("localize_events_scores")
times = _module("localize_events_times")


def _unit(events: list[Any], rows: list[Any], seconds: float = 30.0, unit: str = "a", **named: Any) -> Any:  # noqa: ANN401
    windows = named.pop("windows", [{"span": [0.0, seconds], "rows": rows, "asked": []}])
    answer = {"unit": unit, "label": "opening", "split": "valid", "seconds": seconds, "events": events}
    return scores.Unit({**answer, "windows": windows, **named}, 1.0)


def test_an_answer_counts_for_one_event_and_the_best_pairing_is_taken() -> None:
    """Two events near one answer are one hit; an event gives its answer up when another needs it."""
    assert scores.matched([(1.0, 2.0), (2.5, 3.0)], [(1.8, 2.2)], 1.0, both=False) == 1
    assert scores.matched([(1.0, 2.0), (2.0, 3.0)], [(1.5, 2.0), (0.2, 1.0)], 1.0, both=False) == 2
    assert scores.matched([(1.0, 5.0)], [(1.0, 2.0)], 1.0, both=True) == 0


def test_an_event_two_windows_see_is_one_answer() -> None:
    """Their rows are joined on the video's clock, from the earlier start."""
    windows = [
        {"span": [0.0, 30.0], "rows": [[23.0, 26.0]], "asked": []},
        {"span": [20.0, 50.0], "rows": [[5.0, 8.0]], "asked": []},
    ]
    unit = _unit([(25.0, 28.0)], [], 50.0, windows=windows)
    assert unit.rows == [[23.0, 28.0]] and unit.hits() == 0 and unit.hits(2.0, both=True) == 1
    assert [w.events for w in unit.windows] == [[(25.0, 28.0)], [(5.0, 8.0)]]


def test_made_up_answers_and_missed_events_are_counted_apart() -> None:
    """A misplaced answer that touches its event is neither."""
    unit = _unit([(5.0, 8.0), (20.0, 22.0)], [[7.0, 10.0], [14.0, 15.0]])
    assert (unit.hits(), unit.made_up, unit.untouched) == (0, 1, 1)


def test_chance_is_what_as_many_answers_get_without_looking() -> None:
    """One answer anywhere in 30 s is within 1 s of a start in 2 of 30 cases; no answer gets nothing."""
    unit = _unit([(15.0, 16.0)], [[3.0, 4.0]])
    assert unit.even() == pytest.approx(2 / 30, abs=0.02) and unit.random() == pytest.approx(2 / 29, abs=0.06)
    assert _unit([(15.0, 16.0)], []).even() == 0


def test_an_answer_over_the_whole_window_is_counted_unless_an_event_is_that_long() -> None:
    """The warning is given in both cases, as it does not know the events."""
    window = scores.Window(30.0, [(5.0, 8.0)], [[0.0, 29.0]])
    assert window.whole == 1 and window.flagged(8)
    assert scores.Window(30.0, [(0.0, 30.0)], [[0.0, 29.0]]).whole == 0


def test_the_warning_takes_the_least_count_that_spares_right_windows() -> None:
    """A right window of eight equal answers moves the count to nine; a runaway list is flagged at every count."""
    eight = [(3.0 * i, 3.0 * i + 1) for i in range(8)]
    list_ = scores.Window(30.0, [(0.0, 0.5)], [(i * 2.0, i * 2.0 + 0.5) for i in range(15)])
    count, tried = scores.warning([scores.Window(30.0, eight, eight), list_])
    assert count == 9 and all(wrong == 1 for _, _, wrong in tried)
    assert scores.warning([list_])[0] == scores.RUNAWAY


def test_an_interval_is_paired_on_the_units_that_both_have() -> None:
    """Equal cells differ by nothing in every sample, whatever the units' spread."""
    a = [_unit([(5.0, 6.0)], [[5.0 if i % 2 else 9.0, 10.0]], unit=str(i)) for i in range(10)]
    assert scores.interval(a, scores.START, 0.99, a[:8]) == (0.0, 0.0, 0.0)
    share, low, high = scores.interval(a, scores.START, 0.99)
    assert low < share == 0.5 < high
    assert scores.interval(a[:2], scores.START, 0.99) is None


def _cells(right: int, door: list[Any]) -> dict[str, Any]:
    rows = [[[5.0, 6.0]] if i < right else [[1.0, 5.5]] for i in range(40)]
    short = [_unit([(5.0, 6.0)], r, unit=str(i)) for i, r in enumerate(rows)]
    return {"landscape, 640x360": short, "door, 640x360": door}


def test_what_is_said_of_the_times_follows_the_plan() -> None:
    """The long videos must agree with the short ones, and the bar is one value."""
    events = [(20.0 * i, 20.0 * i + 4) for i in range(10)]
    good, poor = _unit(events, [list(e) for e in events], 300.0), _unit(events, [[131.0, 133.0]], 300.0)
    assert scores.fitness(_cells(38, [good]), 0.7) == "usually right to 1 s"
    assert scores.fitness(_cells(38, [poor]), 0.7) == "usually right in short clips; not shown for longer video"
    assert scores.fitness(_cells(30, [good]), 0.7).startswith("rough"), "75 % is not surely over 70 %"
    assert scores.fitness(_cells(38, [good]), 0.99).startswith("rough")
    assert scores.fitness(_cells(8, [good]), 0.7).startswith("not fit")


def test_the_report_covers_every_cell_that_is_asked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every comparison names cells that exist, the splits are apart, and the note on training is there."""

    def clip(i: int, label: str, seconds: float = 25.0) -> Any:  # noqa: ANN401 - the script's
        events, split = ((1.0, 3.0), (6.0, 8.0)), "train" if i % 2 else "valid"
        return times.Clip(f"{label}{i}", f"{label}{i}", (640, 360), seconds, events, label, "video", split=split)

    short = [clip(i, "turning on" if i > 5 else "opening") for i in range(8)]
    asked = times.public_cells(short, [clip(i, "tying") for i in range(6)], [clip(0, times.DOOR, 30.0)])
    cells = [
        {
            **{k: getattr(c, k) for k in ("name", "group", "fps", "sound", "joined")},
            "answers": [
                {**k._asdict(), "windows": [{"span": [0, k.seconds], "rows": k.events, "asked": [{"seconds": 1.0}]}]}
                for k in c.clips
            ],
        }
        for c in (*asked, *times.made_up_cells())
    ]
    path = tmp_path / "out.json"
    about = {"model": "m", "commit": "c", "gpu": "g", "gap_s": 1.0, "complete": True}
    path.write_text(json.dumps({**about, "cells": cells}))
    monkeypatch.setattr(scores, "DRAWS", 50)
    text = "\n".join(scores.tables(json.loads(path.read_text()), 0.7))
    assert "may have been trained" in text and "(bar 70 %)" in text
    apart = ("landscape, 640x360 (valid)", "landscape, 640x360 (train)", "door, 640x360, before joining")
    for name in (*apart, "upright, 360x640, after joining", *(c["name"] for c in cells)):
        assert f"| {name} |" in text
