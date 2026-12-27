"""Score the replies that `localize_events_times.py` saved, and print the tables in Markdown.

    python benchmarks/localize_events_scores.py OUT.json [--bar 0.7]

Needs no GPU, video or network. A share's interval resamples whole videos or layouts; a comparison is paired on them.

To score another tool, ask it the clips of `localize_events_times.cells(localize_events_times.public_files("offline"))`
and write a file of the same form: `model`, `commit`, `gpu`, `complete`, `gap_s` and `cells`. A cell needs its `name`,
`joined` and `answers`; an answer its clip's fields and `windows`; a window its `span` in the clip, its `rows` as
[start, end] in seconds from the window's start (an empty list for no event) and `asked`, one entry with its `seconds`
for each request.
"""

import argparse
import json
import statistics
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy

NS = 1_000_000_000
USUALLY = 0.70
"""The share of starts within `NEAR_S` from which they are called usually right; `--bar` sets another."""
MADE_UP = 0.10
"""The largest share of made-up answers of a model that is called usually right."""
ABOVE_CHANCE = 0.20
"""How far above evenly spaced answers the starts must be to show where an event is."""
WITHIN_S = (1.0, 2.0, 5.0)
NEAR_S = WITHIN_S[0]
WHOLE = 0.9
"""The part of a window from which an answer is one of the whole window."""
RUNAWAY = 8
"""The answers in one window from which it is a runaway list."""
WRONGLY_FLAGGED = 0.02
"""The largest share of rightly answered windows that the warning may flag."""
SAME_S = 0.11
"""Lengths or gaps that differ by no more are equal; the model answers in steps of 0.1 s."""
DRAWS, PLACINGS = 10_000, 60
"""The resamples of an interval, and the random and evenly spaced placings that a chance is the mean of."""
MAIN, HINT = 0.99, 0.95
"""The coverage of the intervals of the main comparisons and of the others."""

Rows = Sequence[Sequence[float]]


def matched(events: Rows, rows: Rows, within_s: float, both: bool) -> int:
    """Return how many events have a row of their own whose start, and with `both` whose end, is `within_s` away."""
    near = [
        [j for j, r in enumerate(rows) if abs(r[0] - e[0]) <= within_s and (not both or abs(r[1] - e[1]) <= within_s)]
        for e in events
    ]
    owner: dict[int, int] = {}

    def place(i: int, seen: set[int]) -> bool:
        for j in near[i]:
            if j not in seen:
                seen.add(j)
                if j not in owner or place(owner[j], seen):
                    owner[j] = i
                    return True
        return False

    return sum(place(i, set()) for i in range(len(events)))


def joined(windows: Sequence[Mapping[str, Any]], gap_s: float) -> list[list[float]]:
    """Return the rows of a video's windows, those up to `gap_s` apart joined as `signal.merge_windows` does."""
    from senselab.signal.tasks.merge_windows import merge
    from senselab_core.kernel.results import Intervals

    def intervals(clock: str, rows: Rows) -> Intervals:
        start, end = (numpy.array([round(r[i] * NS) for r in rows], dtype=numpy.int64) for i in (0, 1))
        label = numpy.array(["event"] * len(rows), dtype=str)
        return Intervals(start_ns=start, end_ns=end, label=label, clock_id=clock, time_step_ns=NS // 10)

    spans = intervals("video", [w["span"] for w in windows])
    merged = merge([intervals(f"w{i}", w["rows"] or []) for i, w in enumerate(windows)], spans, round(gap_s * NS), 0)
    assert isinstance(merged, Intervals)
    return [[int(a) / NS, int(b) / NS] for a, b in zip(merged.start_ns, merged.end_ns, strict=True)]


def _apart(a: Sequence[float], b: Sequence[float]) -> bool:
    return a[1] <= b[0] or a[0] >= b[1]


def _equal(values: Sequence[float]) -> bool:
    return max(values) - min(values) < SAME_S


@dataclass(frozen=True)
class Window:
    """One reply, in seconds from the window's start."""

    length_s: float
    events: Rows
    rows: Rows

    @property
    def under_way(self) -> bool:
        """Whether an event is on when the window starts."""
        return any(a <= 0 for a, _ in self.events)

    @property
    def whole(self) -> int:
        """How many rows are as long as the window, when no event is."""
        least = WHOLE * self.length_s
        return 0 if any(b - a >= least for a, b in self.events) else sum(b - a >= least for a, b in self.rows)

    @property
    def right(self) -> bool:
        """Whether every event's start is found within `NEAR_S`, and nothing is made up."""
        found = matched(self.events, self.rows, NEAR_S, both=False) == len(self.events)
        return found and not any(all(_apart(r, e) for e in self.events) for r in self.rows)

    def same_lengths(self) -> bool:
        """Whether all rows have one length."""
        return _equal([b - a for a, b in self.rows])

    def same_gaps(self) -> bool:
        """Whether all rows start one time apart."""
        return _equal([b[0] - a[0] for a, b in zip(self.rows, self.rows[1:], strict=False)])

    def flagged(self, count: int) -> bool:
        """Whether the warning is given: `count` rows of one length, one time apart, or a row over the window."""
        listed = len(self.rows) >= max(count, 2) and self.same_lengths() and self.same_gaps()
        return listed or any(b - a >= WHOLE * self.length_s for a, b in self.rows)


class Unit:
    """One video or layout at one setting: its events, the rows it got and the windows they are from."""

    def __init__(self, answer: Mapping[str, Any], gap_s: float) -> None:
        """Take `answer` from the saved file; rows up to `gap_s` apart are joined."""
        self.unit, self.label, self.split = (str(answer[k]) for k in ("unit", "label", "split"))
        self.events: Rows = answer["events"]
        given = [w for w in answer["windows"] if w["rows"] is not None]
        self.unanswered = len(answer["windows"]) - len(given) + ("error" in answer)
        self.rows = joined(given, gap_s) if given else []
        self.seconds = max((w["span"][1] for w in given), default=float(answer["seconds"]))
        self.asked = [q for w in given for q in w["asked"]]
        self.windows = []
        for w in given:
            start, end = w["span"]
            here = [(max(a, start) - start, min(b, end) - start) for a, b in self.events if a < end and b > start]
            self.windows.append(Window(end - start, here, sorted(w["rows"])))

    def hits(self, within_s: float = NEAR_S, both: bool = False) -> int:
        """Return how many events were found within `within_s`."""
        return matched(self.events, self.rows, within_s, both)

    def _placed(self, starts: Iterable[Iterable[float]], within_s: float, both: bool) -> float:
        """Return the mean hits of as many rows of the same lengths at each of `starts`."""
        lengths = [b - a for a, b in self.rows]
        rows = ([(s, s + n) for s, n in zip(placed, lengths, strict=True)] for placed in starts)
        return statistics.fmean(matched(self.events, r, within_s, both) for r in rows)

    def even(self, within_s: float = NEAR_S, both: bool = False) -> float:
        """Return the hits of evenly spaced rows, the mean over where the first one is."""
        if not self.rows:
            return 0.0
        step = self.seconds / len(self.rows)
        starts = [[(k + i / PLACINGS) * step for k in range(len(self.rows))] for i in range(PLACINGS)]
        return self._placed(starts, within_s, both)

    def random(self, within_s: float = NEAR_S, both: bool = False) -> float:
        """Return the mean hits of rows placed at random."""
        if not self.rows:
            return 0.0
        draw = numpy.random.default_rng(0)
        room = [max(self.seconds - (b - a), 0.0) for a, b in self.rows]
        return self._placed(draw.uniform(0, room, (PLACINGS, len(room))).tolist(), within_s, both)

    @cached_property
    def made_up(self) -> int:
        """How many rows touch no event."""
        return sum(all(_apart(r, e) for e in self.events) for r in self.rows)

    @cached_property
    def untouched(self) -> int:
        """How many events no row touches."""
        return sum(all(_apart(r, e) for r in self.rows) for e in self.events)


@dataclass(frozen=True)
class Measure:
    """A share: what is counted in a unit, of how many."""

    name: str
    count: Callable[[Unit], float]
    of: Callable[[Unit], float]


def _events(unit: Unit) -> int:
    return len(unit.events)


START = Measure("start within 1 s", Unit.hits, _events)
BOTH = Measure("both edges within 1 s", lambda u: u.hits(both=True), _events)
OVER_CHANCE = Measure("start within 1 s, less evenly spaced", lambda u: u.hits() - u.even(), _events)
INVENTED = Measure("made up, of the answers", lambda u: u.made_up, lambda u: len(u.rows))
RUNAWAYS = Measure(
    "windows with a runaway list", lambda u: sum(len(w.rows) >= RUNAWAY for w in u.windows), lambda u: len(u.windows)
)


def share(units: Sequence[Unit], measure: Measure) -> float | None:
    """Return the share over all of `units`, or None of nothing."""
    of = sum(measure.of(u) for u in units)
    return sum(measure.count(u) for u in units) / of if of else None


def interval(
    a: Sequence[Unit], measure: Measure, coverage: float, b: Sequence[Unit] = ()
) -> tuple[float, float, float] | None:
    """Return the share of `a`, less that of `b` if given, and its interval; None if a sample can have no share.

    Resamples the units; with `b`, the units that both have.
    """
    sides = [a, b] if b else [a]
    names = sorted(set.intersection(*({u.unit for u in side} for side in sides)))
    if len(names) < 3:  # noqa: PLR2004 - two units cannot tell how units differ
        return None
    draw = numpy.random.default_rng(0).integers(0, len(names), (DRAWS, len(names)))
    values, points = [], []
    for side in sides:
        parts = [[u for u in side if u.unit == name] for name in names]
        count = numpy.array([sum(measure.count(u) for u in part) for part in parts], dtype=float)
        of = numpy.array([sum(measure.of(u) for u in part) for part in parts], dtype=float)
        if not of.sum():
            return None
        drawn = of[draw].sum(axis=1)
        values.append(numpy.divide(count[draw].sum(axis=1), drawn, out=numpy.full(DRAWS, numpy.nan), where=drawn > 0))
        points.append(count.sum() / of.sum())
    less = values[0] - values[1] if b else values[0]
    low, high = numpy.nanquantile(less, [(1 - coverage) / 2, (1 + coverage) / 2])
    return float(points[0] - points[1] if b else points[0]), float(low), float(high)


def _percent(value: float | None) -> str:
    return "" if value is None else f"{100 * value:.0f} %"


def _range(found: tuple[float, float, float] | None) -> str:
    return "too few to say" if found is None else f"{100 * found[1]:.0f} to {100 * found[2]:.0f}"


def _table(head: Sequence[str], rows: Iterable[Sequence[Any]]) -> list[str]:
    lines = [head, ["---"] * len(head), *rows]
    return [f"| {' | '.join(map(str, line))} |" for line in lines] + [""]


def fitness(cells: Mapping[str, Sequence[Unit]], bar: float) -> str:
    """Return what may be said of the default model's times, by the plan's table."""
    short, door = cells["landscape, 640x360"], cells["door, 640x360"]
    start, chance = interval(short, START, MAIN), interval(short, OVER_CHANCE, MAIN)
    if start is None or chance is None:
        return "too few videos to say"
    if start[1] >= bar and (share(short, INVENTED) or 0) <= MADE_UP:
        long = (share(door, OVER_CHANCE) or 0) >= ABOVE_CHANCE and (share(door, INVENTED) or 0) <= MADE_UP
        return "usually right to 1 s" if long else "usually right in short clips; not shown for longer video"
    if chance[1] >= ABOVE_CHANCE:
        return "rough: shows where to look, not when it happened"
    return "not fit for event times"


def warning(windows: Sequence[Window]) -> tuple[int | None, list[tuple[int, int, int]]]:
    """Return the least count from `RUNAWAY` that flags few right windows, and per count the right and wrong flagged."""
    right = [w for w in windows if w.right]
    wrong = [w for w in windows if not w.right]
    tried = [(n, sum(w.flagged(n) for w in right), sum(w.flagged(n) for w in wrong)) for n in range(4, 13)]
    fit = [n for n, flagged, _ in tried if n >= RUNAWAY and flagged <= WRONGLY_FLAGGED * len(right)]
    return min(fit, default=None), tried


MAIN_COMPARISONS = (
    ("frame size", "landscape, 960x540", "landscape, 640x360"),
    ("rate", "landscape, 640x360, 4 fps", "landscape, 640x360"),
    ("upright, padded", "upright, padded to 640x360", "upright, 360x640"),
)
"""The main comparisons of public videos: a name and two cells."""
OTHER_COMPARISONS = (
    ("no sound", "landscape, 640x360, silent", "landscape, 640x360"),
    ("rate, upright", "upright, 360x640, 4 fps", "upright, 360x640"),
    ("upright, padded, larger", "upright, padded to 1136x640", "upright, 360x640"),
    ("padded, larger against smaller", "upright, padded to 1136x640", "upright, padded to 640x360"),
    ("made-up upright", "made-up upright, 360x640", "made-up landscape, 640x360"),
    ("made-up upright, padded", "made-up upright, padded, 640x360", "made-up upright, 360x640"),
    ("made-up upright, padded, larger", "made-up upright, padded, 1136x640", "made-up upright, 360x640"),
    ("made-up, rate", "made-up long, 4 fps", "made-up long, 2 fps"),
    *(
        (f"made-up {what}, {seconds} s, {size}", f"{what}, {seconds} s, {size}", f"{what}, {seconds} s, {less}")
        for what in ("one event, old clip", "one event, new clip", "2 events")
        for seconds in (7, 14, 30)
        for size, less in (("960x540", "640x360"), ("960x544", "960x540"))
    ),
    *(
        (
            f"old against new clip, {seconds} s, {size}",
            f"one event, old clip, {seconds} s, {size}",
            f"one event, new clip, {seconds} s, {size}",
        )
        for seconds in (7, 14, 30)
        for size in ("640x360", "960x540", "960x544")
    ),
)
"""The others."""


def _by_kind(cells: Mapping[str, Sequence[Unit]]) -> list[str]:
    """Return the starts within 1 s by kind of event, for the landscape and the upright videos."""
    said = ["## By kind of event: starts within 1 s", ""]
    for shown in ("landscape", "upright"):
        names = [n for n in cells if n.startswith(f"{shown}, ")]
        by_kind = []
        for kind in dict.fromkeys(u.label for u in cells[names[0]]):
            held = [[u for u in cells[n] if u.label == kind] for n in names]
            chance = share(held[0], Measure("", Unit.even, _events))
            shares = [_percent(share(h, START)) for h in held]
            by_kind.append([kind, len(held[0]), sum(map(_events, held[0])), _percent(chance), *shares])
        said += _table(("kind", "videos", "events", "evenly spaced", *names), by_kind)
    silent = [u for u in cells["landscape, 640x360, silent"] if u.label != "turning on"]
    said += [
        f"Silent, without 'turning on', which is mostly heard: {_percent(share(silent, START))} within 1 s, against "
        f"{_percent(share([u for u in cells['landscape, 640x360'] if u.label != 'turning on'], START))} with sound.",
        "",
    ]
    return said


def tables(found: Mapping[str, Any], bar: float) -> list[str]:  # noqa: PLR0914 - one table after another
    """Return the report's lines."""
    # The upright videos' events are nearer than the pipeline's gap, so they are scored before joining; overlaps join.
    gap, cells, others = found["gap_s"], {}, {}
    for c in found["cells"]:
        turned = c["name"].startswith("upright")
        cells[c["name"]] = [Unit(a, gap if c["joined"] and not turned else 0.0) for a in c["answers"]]
        if c["joined"]:
            when = "after" if turned else "before"
            others[f"{c['name']}, {when} joining"] = [Unit(a, gap if turned else 0.0) for a in c["answers"]]
    everything = [u for units in cells.values() for u in units]
    said = [
        f"Model {found['model']}, commit {found['commit']}, {found['gpu']}. "
        f"Complete: {found['complete']}. Windows not answered: {sum(u.unanswered for u in everything)}. "
        f"Frames sent that show the wrong thing: {sum(q.get('wrong_frames', 0) for u in everything for q in u.asked)}.",
        "",
        "The model may have been trained on the Perception Test (the landscape and upright videos), and more likely on "
        "its train split than on its validation split.",
        "",
        f"**The times are: {fitness(cells, bar)}** (bar {_percent(bar)}).",
        "",
        "## Every cell",
        "",
    ]
    rows = []
    for name, units in {**cells, **others}.items():
        splits = sorted({u.split for u in units if u.split})
        for split in ("", *splits) if splits else ("",):
            some = [u for u in units if not split or u.split == split]
            windows = [w for u in some for w in u.windows]
            several = [w for w in windows if len(w.rows) > 1]
            more = [w for w in windows if len(w.rows) > 2]  # noqa: PLR2004 - two gaps can be compared

            def of(count: Callable[[Unit, float], float], some: Sequence[Unit] = some) -> str:
                return " / ".join(f"{sum(count(u, t) for u in some):.3g}" for t in WITHIN_S)

            rows.append(
                [
                    f"{name}{f' ({split})' if split else ''}",
                    len(some),
                    sum(map(_events, some)),
                    of(Unit.hits),
                    of(Unit.even),
                    of(Unit.random),
                    _range(interval(some, START, HINT)),
                    of(lambda u, t: u.hits(t, both=True)),
                    of(lambda u, t: u.even(t, both=True)),
                    sum(u.untouched for u in some),
                    sum(len(u.rows) for u in some),
                    sum(u.made_up for u in some),
                    sum(w.whole for w in windows),
                    f"{sum(len(w.rows) >= RUNAWAY for w in windows)} of {len(windows)}",
                    f"{sum(w.same_lengths() for w in several)} of {len(several)}",
                    f"{sum(w.same_gaps() for w in more)} of {len(more)}",
                    max((q.get("video_tokens", 0) for u in some for q in u.asked), default=0),
                    round(statistics.fmean([q["seconds"] for u in some for q in u.asked] or [0]), 2),
                ]
            )
    head = (
        "cell",
        "videos",
        "events",
        "starts within 1 / 2 / 5 s",
        "evenly spaced",
        "random",
        "within 1 s, 95 % interval, %",
        "both edges within 1 / 2 / 5 s",
        "evenly spaced",
        "events not touched",
        "answers",
        "made up",
        "whole window",
        "runaway lists",
        "one length",
        "one gap",
        "most video tokens",
        "seconds a window",
    )
    said += _table(head, rows)

    said += ["## Main comparisons (points, 99 % intervals)", ""]
    reference = cells["landscape, 640x360"]
    compared = [
        ["against evenly spaced answers", START.name, *_compared(interval(reference, OVER_CHANCE, MAIN))],
        *(
            [name, m.name, *_compared(interval(cells[a], m, MAIN if m is START else HINT, cells[b]))]
            for name, a, b in MAIN_COMPARISONS
            for m in (START, BOTH, INVENTED)
        ),
    ]
    cut, uncut = ([u for n, c in cells.items() if n.startswith(p) for u in c] for p in ("event under way", "no event"))
    uncut = [u for u in uncut if u.unit.startswith("later")]
    compared.append(["event under way", RUNAWAYS.name, *_compared(interval(cut, RUNAWAYS, MAIN, uncut))])
    said += _table(("comparison", "measure", "difference", "interval", "reads as"), compared)
    said += ["Only the start within 1 s and the runaway lists are main ones; the other rows are 95 % hints.", ""]

    said += ["## Hints (points, 95 % intervals)", ""]
    hints = []
    for name, a, b in OTHER_COMPARISONS:
        hints += [[name, m.name, *_compared(interval(cells[a], m, HINT, cells[b]))] for m in (START, BOTH)]
    for split in ("valid", "train"):
        for name, a, b in MAIN_COMPARISONS:
            one, other = ([u for u in cells[c] if u.split == split] for c in (a, b))
            hints.append([f"{name}, {split} split", START.name, *_compared(interval(one, START, HINT, other))])
    said += _table(("comparison", "measure", "difference", "interval", "reads as"), hints)

    said += _by_kind(cells)

    count, tried = warning([w for u in everything for w in u.windows])
    right = sum(w.right for u in everything for w in u.windows)
    said += [
        "## The warning",
        "",
        f"{right} windows are answered right. Least count that flags few of them: {count}.",
        "",
    ]
    said += _table(("answers of one length and gap from", "right windows flagged", "other windows flagged"), tried)
    return said


def _compared(found: tuple[float, float, float] | None) -> tuple[str, str, str]:
    if found is None:
        return "", _range(found), ""
    reads = "higher" if found[1] > 0 else "lower" if found[2] < 0 else "no difference shown"
    return f"{100 * found[0]:+.0f}", _range(found), reads


def main() -> int:
    """Print the report."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("file", type=Path)
    parser.add_argument("--bar", type=float, default=USUALLY)
    args = parser.parse_args()
    print("\n".join(tables(json.loads(args.file.read_text()), args.bar)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
