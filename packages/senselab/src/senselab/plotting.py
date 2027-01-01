"""Figures of what tools take and give, one under the other on one time axis, and sound played in a notebook.

These are helpers for people: they are not tools, so they are not in the catalogue and record no provenance. They need
the extra `plot` (`pip install 'senselab[plot]'`).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

import numpy
from senselab_core.kernel.results import Events, Intervals, Transcript, TranscriptNode
from senselab_core.kernel.signals import Audio, IrregularGroup, Recording, RegularGroup
from senselab_core.kernel.time import clocks_in
from senselab_worker.units import NS_PER_S

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

__all__ = ["play", "plot_aligned"]

COLORS = ("#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#000000", "#999999")
"""The palette of Okabe and Ito, which people with a color vision deficiency can tell apart."""
WORD_COLOR = "#56B4E9"
MOST_LINES = 8
"""A table with more value columns than this is drawn as an image."""
MOST_CHANNELS_PLAYED = 2
WORD_GAP = 3.0
"""The least space in points between two words, and between two rows of words."""
NAMED_ROWS = 5
"""The most rows of an image that are named beside it."""

Draw = Callable[["Axes"], tuple[float, float]]
"""Draws one value and returns the time in seconds it starts and ends at."""


def plot_aligned(
    values: Sequence[object] | Mapping[str, object],
    *,
    max_columns: int = 1000,
    figsize: tuple[float, float] | None = None,
) -> Figure:
    """Draw `values` one under the other on one time axis in seconds, and return the figure without showing it.

    | Value | Drawn as |
    |---|---|
    | a recording: sound, movement, or tracks | a line per channel, a panel per group |
    | `Intervals` with up to 8 value columns | a line per column, at the middle of each row's time |
    | `Intervals` with more value columns | an image, a row per column |
    | `Intervals` without values | a bar per row of the table, a line of bars per label |
    | `Events` | a mark per event, a line of marks per label |
    | `Transcript` | a bar per word, with the word on it |

    A label has the same color in every panel. A missing value is a gap. Where a label of a table repeats, as those of
    two people do, each label gets its own lines, and a line breaks where its next row does not touch the rows before.

    An image draws each row from its start to its end; where rows overlap, the later one covers. Its color scale is
    logarithmic for power (units that end in `^2`, none negative), and zero has the color of the least positive value;
    it is linear for all else, such as MFCC. Words are staggered over rows so that they do not overlap, and the panel
    says how many do not fit. Text is drawn as given, not read as math.

    Args:
        values: What to draw, from the top; with a mapping, each under its name.
        max_columns: The columns that a longer line or image is reduced to. A line keeps the least and the greatest
            value of each column, so no peak is lost, and a missing value in a stretch shorter than two columns may
            not show; an image with more rows than this shows the mean of the rows in each column.
        figsize: The width and height in inches; by default 10, and 2 for each panel.

    Raises:
        ValueError: There is nothing to draw, in all or in one value; a value is of another type; the values are on
            different clocks, so their times cannot be compared; or a table to be drawn as an image has several rows
            at one time.
        ImportError: matplotlib is not installed.
    """
    if max_columns < 1:
        raise ValueError(f"max_columns must be at least 1, not {max_columns}")
    named = values if isinstance(values, Mapping) else {n: value for n, value in enumerate(values)}
    if not named:
        raise ValueError("there is nothing to draw")
    clocks = {name: clocks_in(value) for name, value in named.items()}
    if len(frozenset().union(*clocks.values())) > 1:
        told = "; ".join(f"{name}: {', '.join(sorted(own))}" for name, own in clocks.items())
        raise ValueError(f"the values are on different clocks, so their times cannot be compared ({told})")
    colors: dict[str, str] = {}
    after: list[Callable[[], None]] = []
    panels = [
        (title if not isinstance(values, Mapping) else name if len(own) == 1 else f"{name}: {title}", draw)
        for name, value in named.items()
        for own in [list(_panels(value, colors, max_columns, after))]
        for title, draw in own
    ]
    try:
        from matplotlib import pyplot  # noqa: PLC0415 - only a figure needs it
    except ImportError as exc:
        raise ImportError("matplotlib is not installed: pip install 'senselab[plot]'") from exc
    figure, grid = pyplot.subplots(
        len(panels), sharex=True, squeeze=False, figsize=figsize or (10, 2 * len(panels)), layout="constrained"
    )
    try:
        ends = []
        for axes, (title, draw) in zip(grid[:, 0], panels, strict=True):
            ends.append(draw(axes))
            axes.set_title(_literal(str(title)), fontsize="medium", loc="left")
        first, last = min(start for start, _ in ends), max(end for _, end in ends)
        grid[-1, 0].set_xlim(first, last if last > first else first + 1)
        grid[-1, 0].set_xlabel("Time (s)")
        if after:
            figure.draw_without_rendering()  # lays the panels out, so text can be measured
            for finish in after:
                finish()
    except Exception:
        pyplot.close(figure)
        raise
    return figure


def play(audio: Audio) -> None:
    """Show a player for `audio`, of one or two channels, in a notebook, at its own level.

    Raises:
        TypeError: `audio` is not an `Audio`.
        ValueError: It has more than two channels, or a sample beyond 1 or -1.
        ImportError: IPython is not installed.
    """
    if not isinstance(audio, Audio):
        raise TypeError(f"play takes an Audio, not a {type(audio).__name__}")
    if len(audio.channels) > MOST_CHANNELS_PLAYED:
        raise ValueError(f"a notebook plays one or two channels, not {len(audio.channels)}: pick or mix them first")
    try:
        from IPython import display  # noqa: PLC0415 - only a notebook needs it
    except ImportError as exc:
        raise ImportError("IPython is not installed: pip install 'senselab[plot]'") from exc
    data, shown = _samples(audio.group), cast("Any", display)
    peak = float(numpy.abs(data).max(initial=0.0))
    if peak > 1:
        raise ValueError(
            f"the sound reaches {peak:.4g}, beyond full scale, and would clip: divide its samples by {peak:.4g} or "
            "more before playing it"
        )
    player = shown.Audio(data[0] if len(data) == 1 else data, rate=int(audio.sampling_rate), normalize=False)
    shown.display(player)


def _panels(
    value: object, colors: dict[str, str], most: int, after: list[Callable[[], None]]
) -> Iterator[tuple[str, Draw]]:
    """Yield the title and the drawing of each panel of `value`."""
    if isinstance(value, Recording):
        if not value.groups:
            raise ValueError(f"the {type(value).__name__} holds no group to draw")
        for name, group in value.groups.items():
            yield name, _group(name, group, most)
    elif isinstance(value, Intervals):
        _holds(value, len(value.start_ns))
        if value.values is None:
            yield "Intervals", _bars(value.start_ns, value.end_ns, value.label, colors)
        elif len(value.value_names) > MOST_LINES:
            yield "Intervals", _image(value, most)
        else:
            yield "Intervals", _table(value, most)
    elif isinstance(value, Events):
        _holds(value, len(value.time_ns))
        yield "Events", _bars(value.time_ns, None, value.label, colors)
    elif isinstance(value, Transcript):
        yield "Transcript", _words(value, after)
    else:
        raise ValueError(f"a {type(value).__name__} is not drawn: give a recording, Intervals, Events, or a Transcript")


def _holds(value: object, rows: int) -> None:
    if not rows:
        raise ValueError(f"the {type(value).__name__} hold no row to draw")


def _seconds(times: Any) -> Any:  # noqa: ANN401 - an integer or an array of them
    return times / NS_PER_S


def _literal(text: str) -> str:
    """Return `text` so that matplotlib draws its dollar signs instead of reading math between them."""
    return text.replace("$", r"\$")


def _samples(group: RegularGroup) -> numpy.ndarray:
    from senselab_core.runtime.audio_io import READER  # noqa: PLC0415 - only a series that is read needs it

    return group.read(reader=READER)


def _group(name: str, group: RegularGroup | IrregularGroup, most: int) -> Draw:
    """Return the drawing of one line per channel of `group`."""
    if isinstance(group, RegularGroup):
        data = _samples(group)
        times = numpy.arange(data.shape[1]) / group.sampling_rate
        end = data.shape[1] / group.sampling_rate
    else:
        data, times = group.data, _seconds(group.timestamps_ns)
        end = float(times[-1]) if len(times) else 0.0
    if not len(times):
        raise ValueError(f"the group {name} holds no sample to draw")
    lines = [(channel.name, times, row, times[:0]) for channel, row in zip(group.channels, data, strict=True)]
    return _lines(lines, _unit([channel.units for channel in group.channels]), (float(times[0]), end), most)


def _middles(value: Intervals) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Return the order of the rows of `value` by the middle of their time, and those middles in seconds."""
    middles = _seconds(value.start_ns + (value.end_ns - value.start_ns) / 2)
    order = numpy.argsort(middles, kind="stable")
    return order, middles[order]


def _extent(value: Intervals) -> tuple[float, float]:
    return float(_seconds(value.start_ns.min())), float(_seconds(value.end_ns.max()))


def _table(value: Intervals, most: int) -> Draw:
    """Return the drawing of one line per column, or per column and label where a label repeats."""
    assert value.values is not None
    order, times = _middles(value)
    rows, labels = value.values[order], value.label[order]
    starts, ends = value.start_ns[order], value.end_ns[order]
    names = dict.fromkeys(labels.tolist())
    parts = [("", numpy.ones(len(times), dtype=bool))]
    if 1 < len(names) < len(labels):
        parts = [(f"{label} ", labels == label) for label in names]
    lines = []
    for label, own in parts:
        reached = numpy.maximum.accumulate(ends[own])[:-1]
        apart = starts[own][1:] > reached
        breaks = _seconds(reached[apart] + (starts[own][1:][apart] - reached[apart]) / 2)
        lines += [
            (f"{label}{name}", times[own], rows[own, column], breaks) for column, name in enumerate(value.value_names)
        ]
    return _lines(lines, _unit(value.value_units), _extent(value), most)


def _lines(
    lines: Iterable[tuple[str, numpy.ndarray, numpy.ndarray, numpy.ndarray]],
    unit: str,
    extent: tuple[float, float],
    most: int,
) -> Draw:
    """Return the drawing of `lines`, each a name, times, values, and the times at which it breaks.

    A value between two gaps is a dot.
    """
    drawn = []
    for name, times, values, breaks in lines:
        at_times, kept = _reduced(times, values.astype(numpy.float64), most)
        at = numpy.searchsorted(at_times, breaks)
        drawn.append(
            (name, numpy.insert(at_times.astype(numpy.float64), at, breaks), numpy.insert(kept, at, numpy.nan))
        )

    def draw(axes: Axes) -> tuple[float, float]:
        for n, (name, times, values) in enumerate(drawn):
            color = COLORS[n % len(COLORS)]
            axes.plot(times, values, label=_literal(name), color=color, linewidth=1)
            missing = numpy.concatenate([[True], numpy.isnan(values), [True]])
            alone = ~missing[1:-1] & missing[:-2] & missing[2:]
            if alone.any():
                axes.plot(times[alone], values[alone], ".", color=color)
        if len(drawn) > 1:
            axes.legend(fontsize="small", loc="upper right")
        axes.set_ylabel(_literal(unit))
        return extent

    return draw


def _reduced(times: numpy.ndarray, values: numpy.ndarray, columns: int) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Return the least and the greatest value of each of `columns` columns, in order; an empty column stays a gap."""
    if len(values) <= 2 * columns:
        return times, values
    edges = numpy.linspace(0, len(values), columns + 1).astype(int)
    kept: list[int] = []
    for start, end in zip(edges[:-1], edges[1:], strict=True):
        own = values[start:end]
        if numpy.isnan(own).all():
            kept.append(start)
        else:
            kept += sorted({start + int(numpy.nanargmin(own)), start + int(numpy.nanargmax(own))})
    return times[kept], values[kept]


def _image(value: Intervals, most: int) -> Draw:
    """Return the drawing of an image with a row per column of the table, each row of the table at its own time.

    Raises:
        ValueError: Several rows are at one time.
    """
    assert value.values is not None
    order, times = _middles(value)
    if (numpy.diff(times) == 0).any():
        raise ValueError(
            f"the table has {len(value.value_names)} value columns, so it is drawn as an image, and several rows at "
            "one time: give the rows of one label"
        )
    starts, ends = value.start_ns[order], value.end_ns[order]
    rows = value.values[order].astype(numpy.float64)
    if len(rows) > most:
        first, last = _extent(value)
        cell = numpy.minimum(((times - first) / (last - first) * most).astype(int), most - 1)
        heads = numpy.unique(cell, return_index=True)[1]
        starts, ends = numpy.minimum.reduceat(starts, heads), numpy.maximum.reduceat(ends, heads)
        sums = numpy.add.reduceat(numpy.nan_to_num(rows, nan=0.0), heads)
        counts = numpy.add.reduceat((~numpy.isnan(rows)).astype(int), heads)
        rows = numpy.divide(sums, counts, out=numpy.full_like(sums, numpy.nan), where=counts > 0)
    edges = numpy.unique(numpy.concatenate([starts, ends]))
    cells = numpy.full((len(edges) - 1, rows.shape[1]), numpy.nan)
    for start, end, row in zip(starts, ends, rows, strict=True):
        cells[numpy.searchsorted(edges, start) : numpy.searchsorted(edges, end)] = row
    positive = cells[cells > 0]
    power = all(unit.endswith("^2") for unit in value.value_units) and not (cells < 0).any() and positive.size > 0
    names = value.value_names

    def draw(axes: Axes) -> tuple[float, float]:
        from matplotlib.colors import LogNorm  # noqa: PLC0415 - only a figure needs it

        shown = axes.pcolormesh(
            _seconds(edges),
            numpy.arange(len(names) + 1) - 0.5,
            cells.T,
            norm=LogNorm(positive.min(), positive.max(), clip=True) if power else None,
        )
        ticks = numpy.unique(numpy.linspace(0, len(names) - 1, NAMED_ROWS).astype(int))
        axes.set_yticks(ticks, [_literal(names[n]) for n in ticks])
        axes.figure.colorbar(shown, ax=axes, label=_literal(_unit(value.value_units)))
        return _extent(value)

    return draw


def _bars(
    starts_ns: numpy.ndarray, ends_ns: numpy.ndarray | None, labels: numpy.ndarray, colors: dict[str, str]
) -> Draw:
    """Return the drawing of a line of bars per label, or of marks where there are no `ends_ns`."""
    starts = _seconds(starts_ns)
    ends = starts if ends_ns is None else _seconds(ends_ns)
    of = numpy.array([str(label) for label in labels])
    names = list(dict.fromkeys(of.tolist()))
    for name in names:
        colors.setdefault(name, COLORS[len(colors) % len(COLORS)])

    def draw(axes: Axes) -> tuple[float, float]:
        for row, name in enumerate(names):
            own = of == name
            if ends_ns is None:
                axes.vlines(starts[own], row - 0.4, row + 0.4, color=colors[name])
            else:
                axes.barh(
                    numpy.full(own.sum(), row),
                    (ends - starts)[own],
                    left=starts[own],
                    height=0.6,
                    color=colors[name],
                    edgecolor=colors[name],
                )
        axes.set_yticks(range(len(names)), [_literal(name) for name in names])
        axes.set_ylim(len(names) - 0.5, -0.5)
        return float(starts.min()), float(ends.max())

    return draw


def _words(value: Transcript, after: list[Callable[[], None]]) -> Draw:
    """Return the drawing of a bar per timed word, or per timed segment where the words have no times.

    The words are put on the bars by a call that it adds to `after`, for when the figure is laid out.
    """
    timed = [(node.text, node.span) for segment in value.segments for node in _finest(segment) if node.span is not None]
    if not timed or value.extent is None:
        raise ValueError("the transcript holds no word or segment with a time to draw")
    timed.sort(key=lambda one: one[1].start_ns + one[1].end_ns)
    starts = numpy.array([_seconds(span.start_ns) for _, span in timed])
    ends = numpy.array([_seconds(span.end_ns) for _, span in timed])
    extent = _seconds(value.extent.start_ns), _seconds(value.extent.end_ns)

    def draw(axes: Axes) -> tuple[float, float]:
        bars = axes.barh(
            numpy.zeros(len(timed)), ends - starts, left=starts, height=0.6, color=WORD_COLOR, edgecolor="white"
        )
        texts = [
            axes.text(middle, 0, text, ha="center", va="center", fontsize="small", clip_on=True, parse_math=False)
            for (text, _), middle in zip(timed, (starts + ends) / 2, strict=True)
        ]
        for text in texts:
            text.set_in_layout(False)
        axes.set_yticks([])
        after.append(lambda: _stagger(axes, list(bars), texts))
        return extent

    return draw


def _stagger(axes: Axes, bars: Sequence[Any], texts: Sequence[Any]) -> None:
    """Move each word and its bar to the first row where it overlaps no word, and hide the words that fit in none."""
    panel = axes.get_window_extent()
    gap = WORD_GAP * axes.figure.dpi / 72
    sizes = [text.get_window_extent() for text in texts]
    most = max(1, int(panel.height // (max(size.height for size in sizes) + gap)))
    taken: list[float] = []  # the right end of the last word of each row, in pixels
    rows = []
    for text, size in zip(texts, sizes, strict=True):
        middle = (size.x0 + size.x1) / 2
        inside = min(max(middle, panel.x0 + size.width / 2), panel.x1 - size.width / 2)
        left = inside - size.width / 2
        row = next((n for n, right in enumerate(taken) if right + gap <= left), len(taken))
        if size.width > panel.width or row == most:
            text.set_visible(False)
            rows.append(0)
            continue
        taken[row : row + 1] = [left + size.width]
        rows.append(row)
        if inside != middle:
            text.set_x(axes.transData.inverted().transform((inside, size.y0))[0])
    for bar, text, row in zip(bars, texts, rows, strict=True):
        bar.set_y(row - bar.get_height() / 2)
        text.set_y(row)
    axes.set_ylim(max(len(taken), 1) - 0.5, -0.5)
    hidden = sum(not text.get_visible() for text in texts)
    if hidden:
        axes.set_title(f"{hidden} word{'s' if hidden > 1 else ''} not shown", fontsize="small", loc="right")


def _finest(node: TranscriptNode) -> list[TranscriptNode]:
    """Return the timed nodes below `node` that hold no timed node themselves, or `node`."""
    below = [found for child in node.children for found in _finest(child) if found.span is not None]
    return below or [node]


def _unit(units: Sequence[str]) -> str:
    """Return the unit that all `units` are, or nothing where they differ or count."""
    return units[0] if len(set(units)) == 1 and units[0] != "1" else ""
