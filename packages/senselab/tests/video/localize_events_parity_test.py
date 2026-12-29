"""The members of `video.localize_events` and `signal.merge_windows` against 1.x at #636's head, and their defaults.

The 1.x modules are read from `LOCALIZE_1X_DIR`, the `event_localization` directory of a 1.x checkout at the mark the
inventory pins, after each file's digest is checked; unset, the parity tests skip (the ORCD step sets it).
"""

import json
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy
import pytest
from senselab.signal.tasks import windowing
from senselab.signal.tasks.merge_windows import merge
from senselab.signal.tasks.place import place
from senselab.video.tasks.localize_events import reply
from senselab.video.tasks.localize_events.api import LocalizeEventsParams, packaged_settings
from senselab_core.kernel.results import Events, Intervals
from senselab_core.testing.consolidation import load_inventory
from senselab_worker.digest import file_digest
from senselab_worker.units import NS_PER_S

MEMBERS = Path(__file__).parents[1] / "consolidation" / "members.yaml"
ONE_X_DIR = "LOCALIZE_1X_DIR"
CASES = 300
"""How many random cases each parity test compares."""
GRID_S = 0.125  # invariant: 1/8 s is a binary fraction, so a time in 1.x seconds and in 2.x ns is the same number
MS = 1_000_000
LABELS = ["square", "tone", "flash"]
_PACKAGE = "senselab.video.tasks.event_localization"


def _members() -> dict[str, Any]:
    return {m.name: m for g in load_inventory(MEMBERS).groups for m in g.members}


def _one_x() -> dict[str, ModuleType]:
    """Return 1.x's `windows`, `parsing` and `merge` modules, each file checked against the inventory's pin."""
    where = os.environ.get(ONE_X_DIR)
    if not where:
        pytest.skip(f"{ONE_X_DIR} names no 1.x event_localization directory; the ORCD step sets it")
    pins = {Path(m.source).name: m.sha256 for m in _members().values() if m.source.startswith("src/")}
    found: dict[str, ModuleType] = {}
    for name in ("windows", "parsing", "merge"):
        path = Path(where) / f"{name}.py"
        assert file_digest("file@1", path) == pins[path.name], f"1.x {path.name} is not the file the inventory pins"
        source = path.read_text().replace(f"from {_PACKAGE}.windows import", "from localize_1x_windows import")
        module = ModuleType(f"localize_1x_{name}")
        sys.modules[module.__name__] = module
        exec(compile(source, str(path), "exec"), module.__dict__)  # noqa: S102 - the pinned 1.x file, digest-checked
        found[name] = module
    return found


def _on_grid(rng: numpy.random.Generator, low: int, high: int) -> float:
    return int(rng.integers(low, high)) * GRID_S


@pytest.mark.usecase
def test_member_plan_windows_parity() -> None:
    """`signal.windows` (`tail="pin"`) gives 1.x's windows wherever 1.x's single-window slack does not apply."""
    one_x = _one_x()["windows"]
    rng = numpy.random.default_rng(0)
    win, stride, slack = 30.0, 20.0, 5.0
    for _ in range(CASES):
        duration = _on_grid(rng, 1, 2400)
        old = one_x.plan_windows(duration, win, stride, slack)
        starts, ends = windowing.plan(
            round(duration * NS_PER_S), round(win * NS_PER_S), round(stride * NS_PER_S), "pin", 0
        )
        new = [(s / NS_PER_S, e / NS_PER_S) for s, e in zip(starts, ends, strict=True)]
        if win < duration <= win + slack:
            assert old == [(0.0, duration)] and len(new) == 2
        else:
            assert new == old


@pytest.mark.usecase
def test_member_split_window_parity() -> None:
    """A refused window is halved as 1.x halves it: two equal consecutive halves."""
    one_x = _one_x()["windows"]
    rng = numpy.random.default_rng(1)
    for _ in range(CASES):
        start, length = _on_grid(rng, 0, 800), _on_grid(rng, 2, 400)
        old = one_x.split_window((start, start + length), 2)
        half = round(length * NS_PER_S) // 2
        first = round(start * NS_PER_S)
        new = [(first, first + half), (first + half, round((start + length) * NS_PER_S))]
        assert [(round(a * NS_PER_S), round(b * NS_PER_S)) for a, b in old] == new


def _reply(rng: numpy.random.Generator) -> tuple[str, float]:
    """Return a random reply text over a window, with labels in and out of the set, odd keys, times and a cut-off."""
    window = _on_grid(rng, 8, 400)
    items: list[Any] = []
    for _ in range(int(rng.integers(0, 7))):
        label = str(rng.choice([*LABELS, "Square", "TONE", "circle", "fl_ash"]))
        start, end = _on_grid(rng, -40, 480), _on_grid(rng, -40, 480)
        keys = [("start_s", "end_s"), ("start", "end"), ("onset", "offset")][int(rng.integers(0, 3))]
        item: Any = {"label": label, keys[0]: start, keys[1]: end}
        if rng.random() < 0.1:
            item = [label, start]
        elif rng.random() < 0.1:
            item[keys[0]] = f"{start}s"
        items.append(item)
    text = json.dumps(items)
    if items and rng.random() < 0.15:
        text = text[: int(rng.integers(1, len(text)))]
    return text, window


@pytest.mark.usecase
@pytest.mark.parametrize("strict", [False, True])
def test_member_parse_reply_parity(strict: bool) -> None:
    """Items and counts equal 1.x `parse_reply` on random replies; times are 2.x's exact ns at 1.x's millisecond."""
    one_x = _one_x()["parsing"]
    rng = numpy.random.default_rng(2 + strict)
    for _ in range(CASES):
        text, window = _reply(rng)
        old, old_counts = one_x.parse_reply(text, LABELS, window, point_labels=("tone",), strict=strict)
        new, new_counts = reply.parse(text, LABELS, round(window * NS_PER_S), ("tone",), strict)
        assert [(s["label"], round(s["start_s"] * 1000), round(s["end_s"] * 1000)) for s in old] == [
            (label, round(a / MS), round(b / MS)) for label, a, b in new
        ], text
        assert {k: v for k, v in new_counts.items() if k != "refused"} == old_counts, text


@pytest.mark.usecase
def test_member_segment_list_schema_parity() -> None:
    """The schema is 1.x `segment_list_schema` of the labels, with no extra properties or item cap."""
    one_x = _one_x()["parsing"]
    assert reply.schema(LABELS) == one_x.segment_list_schema(LABELS)


@pytest.mark.usecase
def test_member_build_prompt_parity() -> None:
    """The packaged template with sound is 1.x `build_prompt`'s text with one rule added: a stream may be degraded.

    Prompt version 2 adds that rule after the one on the labels; version 3 adds a line only for a call with point
    labels, which this one has none of. Every other word is 1.x's.
    """
    one_x = _one_x()["parsing"]
    template = packaged_settings().prompt
    assert template.version == 3  # noqa: PLR2004 - the wording this test pins
    [streams] = [line for line in template.rules.splitlines() if line.startswith("- Any stream")]
    labels_rule = "- Use only the labels listed above, spelled exactly.\n"
    labels = {"square": "a red square is on screen", "tone": "a beep is heard"}
    family = {"task": "List every interval.", "labels": labels}
    for window_s in (30.0, 12.5, 4.0):
        new = reply.prompt(
            {"head": template.head, "rules": template.rules},
            "List every interval.",
            list(labels.items()),
            round(window_s * NS_PER_S),
        )
        expected = one_x.build_prompt(family, window_s).replace(labels_rule, labels_rule + streams + "\n")
        assert streams in new and new == expected


def _intervals(clock: str, rows: list[tuple[str, float, float]]) -> Intervals:
    return Intervals(
        start_ns=numpy.array([round(a * NS_PER_S) for _, a, _ in rows], dtype=numpy.int64),
        end_ns=numpy.array([round(b * NS_PER_S) for _, _, b in rows], dtype=numpy.int64),
        label=numpy.array([lab for lab, _, _ in rows], dtype=str),
        clock_id=clock,
        time_step_ns=NS_PER_S // 10,
    )


def _per_window(rng: numpy.random.Generator) -> tuple[list[tuple[float, float]], list[list[tuple[str, float, float]]]]:
    starts = sorted({_on_grid(rng, 0, 800) for _ in range(int(rng.integers(1, 6)))})
    windows = [(s, s + _on_grid(rng, 40, 240)) for s in starts]
    found = []
    for a, b in windows:
        rows = []
        for _ in range(int(rng.integers(0, 6))):
            start = _on_grid(rng, 0, int((b - a) / GRID_S))
            rows.append((str(rng.choice(LABELS)), start, start + _on_grid(rng, 0, 40)))
        found.append(rows)
    return windows, found


@pytest.mark.usecase
@pytest.mark.parametrize(("gap", "shortest"), [(1.0, 0.0), (0.0, 0.0), (2.5, 1.0)])
def test_member_merge_windows_parity(gap: float, shortest: float) -> None:
    """Chained segments equal 1.x `merge_windows`' label, start, end and score, which 1.x rounds to 4 decimals."""
    one_x = _one_x()
    rng = numpy.random.default_rng(int(gap * 10 + shortest))
    for _ in range(CASES):
        windows, found = _per_window(rng)
        absolute = [
            one_x["windows"].shift_segments(_dicts(rows), a) for (a, _), rows in zip(windows, found, strict=True)
        ]
        if not any(absolute):
            continue
        old = one_x["merge"].merge_windows(list(zip(windows, absolute, strict=True)), gap_s=gap, min_len_s=shortest)
        spans = _intervals("parent", [("w", a, b) for a, b in windows])
        new = merge(
            [_intervals(f"w{i}", rows) for i, rows in enumerate(found)],
            spans,
            round(gap * NS_PER_S),
            round(shortest * NS_PER_S),
            "agreement",
        )
        assert isinstance(new, Intervals) and new.values is not None
        assert [s["score"] for s in old] == [round(v, 4) for v in new.values[:, 0].tolist()]
        assert [(s["label"], round(s["start_s"] * 1000), round(s["end_s"] * 1000)) for s in old] == [
            (label, round(a / MS), round(b / MS))
            for label, a, b in zip(new.label.tolist(), new.start_ns.tolist(), new.end_ns.tolist(), strict=True)
        ]


@pytest.mark.usecase
def test_member_merge_windows_points_parity() -> None:
    """Point events chain as 1.x chains zero-length segments: one event per chain, at 1.x's merged start."""
    one_x = _one_x()
    rng = numpy.random.default_rng(11)
    for _ in range(CASES):
        windows, found = _per_window(rng)
        points = [[(lab, a, a) for lab, a, _ in rows] for rows in found]
        absolute = [
            one_x["windows"].shift_segments(_dicts(rows), a) for (a, _), rows in zip(windows, points, strict=True)
        ]
        if not any(absolute):
            continue
        old = one_x["merge"].merge_windows(list(zip(windows, absolute, strict=True)), gap_s=1.0, min_len_s=0.0)
        new = merge(
            [_events(f"w{i}", rows) for i, rows in enumerate(points)],
            _intervals("parent", [("w", a, b) for a, b in windows]),
            NS_PER_S,
            0,
        )
        assert isinstance(new, Events)
        assert sorted((s["label"], round(s["start_s"] * 1000)) for s in old) == sorted(
            (label, round(t / MS)) for label, t in zip(new.label.tolist(), new.time_ns.tolist(), strict=True)
        )


def _events(clock: str, rows: list[tuple[str, float, float]]) -> Events:
    return Events(
        time_ns=numpy.array([round(a * NS_PER_S) for _, a, _ in rows], dtype=numpy.int64),
        label=numpy.array([lab for lab, _, _ in rows], dtype=str),
        value=None,
        clock_id=clock,
        time_step_ns=NS_PER_S // 10,
    )


def _dicts(rows: list[tuple[str, float, float]]) -> list[dict[str, Any]]:
    return [{"label": lab, "start_s": a, "end_s": b} for lab, a, b in rows]


@pytest.mark.usecase
def test_member_shift_segments_parity() -> None:
    """A window's segments placed at its start (`signal.place`'s rebase, run by the merge) are 1.x `shift_segments`."""
    one_x = _one_x()["windows"]
    rng = numpy.random.default_rng(7)
    for _ in range(CASES):
        windows, found = _per_window(rng)
        for (a, b), rows in zip(windows, found, strict=True):
            if not rows:
                continue
            old = one_x.shift_segments(_dicts(rows), a)
            new = place([_intervals("w", rows)], _intervals("parent", [("w", a, b)]))
            assert sorted((s["label"], round(s["start_s"] * 1000), round(s["end_s"] * 1000)) for s in old) == sorted(
                (label, round(x / MS), round(y / MS))
                for label, x, y in zip(new.label.tolist(), new.start_ns.tolist(), new.end_ns.tolist(), strict=True)
            )


@pytest.mark.logic
def test_defaults_declared_per_member() -> None:
    """Each member's former defaults are the packaged settings, a declared param default, or not ported (named)."""
    members = _members()
    settings = packaged_settings()
    params = LocalizeEventsParams.model_validate({"instruction": "x", "labels": {"a": "A"}})
    old = members["localize_events"].former_defaults
    assert float(old["win_s"]) == settings.window.length_s
    assert float(old["stride_s"]) == settings.window.hop_s
    assert float(old["gap_s"]) == settings.gap_s
    assert float(old["min_win_s"]) == params.min_window_s == settings.min_window_s
    assert old["strict"] == "False" and params.strict is False and params.point_labels == ()
    assert float(members["merge_windows"].former_defaults["gap_s"]) == settings.gap_s
    assert float(members["merge_windows"].former_defaults["min_len_s"]) == 0.0
    for name in ("localize_events", "build_prompt", "segment_list_schema", "parse_reply", "split_window"):
        assert (members[name].task, members[name].status, members[name].owner) == (
            "video.localize_events",
            "ported",
            "29h",
        )
    assert (members["plan_windows"].task, members["plan_windows"].params) == ("signal.windows", {"tail": "pin"})
    for name in ("merge_windows", "shift_segments"):
        assert (members[name].task, members[name].status) == ("signal.merge_windows", "ported")
