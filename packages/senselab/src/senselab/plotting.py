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

    A label has the same color in every panel. A missing value is a gap. Where rows of a table are at the same time, as
    those of two people are, each label gets its own lines.

    Args:
        values: What to draw, from the top; with a mapping, each under its name.
        max_columns: The columns that a longer line or image is reduced to. A line keeps the least and the greatest
            value of each column, so no peak is lost, and a gap shorter than two columns may close; an image shows
            the mean.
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
    panels = [
        (title if not isinstance(values, Mapping) else name if len(own) == 1 else f"{name}: {title}", draw)
        for name, value in named.items()
        for own in [list(_panels(value, colors, max_columns))]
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
            axes.set_title(title, fontsize="medium", loc="left")
        first, last = min(start for start, _ in ends), max(end for _, end in ends)
        grid[-1, 0].set_xlim(first, last if last > first else first + 1)
        grid[-1, 0].set_xlabel("Time (s)")
    except Exception:
        pyplot.close(figure)
        raise
    return figure


def play(audio: Audio) -> None:
    """Show a player for `audio`, of one or two channels, in a notebook.

    Raises:
        TypeError: `audio` is not an `Audio`.
        ValueError: It has more than two channels.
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
    shown.display(shown.Audio(data[0] if len(data) == 1 else data, rate=int(audio.sampling_rate)))


def _panels(value: object, colors: dict[str, str], most: int) -> Iterator[tuple[str, Draw]]:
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
        yield "Transcript", _words(value)
    else:
        raise ValueError(f"a {type(value).__name__} is not drawn: give a recording, Intervals, Events, or a Transcript")


def _holds(value: object, rows: int) -> None:
    if not rows:
        raise ValueError(f"the {type(value).__name__} hold no row to draw")


def _seconds(times: Any) -> Any:  # noqa: ANN401 - an integer or an array of them
    return times / NS_PER_S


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
    lines = [(channel.name, times, row) for channel, row in zip(group.channels, data, strict=True)]
    return _lines(lines, _unit([channel.units for channel in group.channels]), (float(times[0]), end), most)


def _middles(value: Intervals) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Return the order of the rows of `value` by the middle of their time, and those middles in seconds."""
    middles = _seconds(value.start_ns + (value.end_ns - value.start_ns) / 2)
    order = numpy.argsort(middles, kind="stable")
    return order, middles[order]


def _extent(value: Intervals) -> tuple[float, float]:
    return float(_seconds(value.start_ns.min())), float(_seconds(value.end_ns.max()))


def _table(value: Intervals, most: int) -> Draw:
    """Return the drawing of one line per column, or per column and label where rows are at the same time."""
    assert value.values is not None
    order, times = _middles(value)
    rows, labels = value.values[order], value.label[order]
    parts = [("", numpy.ones(len(times), dtype=bool))]
    if len(numpy.unique(times)) < len(times):
        parts = [(f"{label} ", labels == label) for label in dict.fromkeys(labels.tolist())]
    lines = [
        (f"{label}{name}", times[own], rows[own, column])
        for label, own in parts
        for column, name in enumerate(value.value_names)
    ]
    return _lines(lines, _unit(value.value_units), _extent(value), most)


def _lines(
    lines: Iterable[tuple[str, numpy.ndarray, numpy.ndarray]], unit: str, extent: tuple[float, float], most: int
) -> Draw:
    """Return the drawing of `lines`, each a name, times, and values; a value between two gaps is a dot."""
    drawn = [(name, *_reduced(times, values.astype(numpy.float64), most)) for name, times, values in lines]

    def draw(axes: Axes) -> tuple[float, float]:
        for n, (name, times, values) in enumerate(drawn):
            color = COLORS[n % len(COLORS)]
            axes.plot(times, values, label=name, color=color, linewidth=1)
            missing = numpy.concatenate([[True], numpy.isnan(values), [True]])
            alone = ~missing[1:-1] & missing[:-2] & missing[2:]
            if alone.any():
                axes.plot(times[alone], values[alone], ".", color=color)
        if len(drawn) > 1:
            axes.legend(fontsize="small", loc="upper right")
        axes.set_ylabel(unit)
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
    """Return the drawing of an image with a row per column of the table, on even cells of time.

    Raises:
        ValueError: Several rows are at one time.
    """
    assert value.values is not None
    order, times = _middles(value)
    steps = numpy.diff(times)
    if (steps == 0).any():
        raise ValueError(
            f"the table has {len(value.value_names)} value columns, so it is drawn as an image, and several rows at "
            "one time: give the rows of one label"
        )
    step = float(numpy.median(steps)) if len(steps) else _extent(value)[1] - _extent(value)[0] or 1.0
    start, end = float(times[0]) - step / 2, float(times[-1]) + step / 2
    cells = min(most, max(1, round((end - start) / step)))
    at = numpy.minimum(((times - start) / (end - start) * cells).astype(int), cells - 1)
    rows = value.values[order].astype(numpy.float64)
    sums, counts = numpy.zeros((cells, rows.shape[1])), numpy.zeros((cells, rows.shape[1]))
    numpy.add.at(sums, at, numpy.nan_to_num(rows, nan=0.0))
    numpy.add.at(counts, at, ~numpy.isnan(rows))
    means = numpy.divide(sums, counts, out=numpy.full_like(sums, numpy.nan), where=counts > 0)
    names = value.value_names

    def draw(axes: Axes) -> tuple[float, float]:
        shown = axes.imshow(
            means.T,
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            extent=(start, end, -0.5, len(names) - 0.5),
        )
        ticks = numpy.unique(numpy.linspace(0, len(names) - 1, NAMED_ROWS).astype(int))
        axes.set_yticks(ticks, [names[n] for n in ticks])
        axes.figure.colorbar(shown, ax=axes, label=_unit(value.value_units))
        return min(start, _extent(value)[0]), max(end, _extent(value)[1])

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
        axes.set_yticks(range(len(names)), names)
        axes.set_ylim(len(names) - 0.5, -0.5)
        return float(starts.min()), float(ends.max())

    return draw


def _words(value: Transcript) -> Draw:
    """Return the drawing of a bar per timed word, or per timed segment where the words have no times."""
    timed = [(node.text, node.span) for segment in value.segments for node in _finest(segment) if node.span is not None]
    if not timed or value.extent is None:
        raise ValueError("the transcript holds no word or segment with a time to draw")
    starts = numpy.array([_seconds(span.start_ns) for _, span in timed])
    ends = numpy.array([_seconds(span.end_ns) for _, span in timed])
    extent = _seconds(value.extent.start_ns), _seconds(value.extent.end_ns)

    def draw(axes: Axes) -> tuple[float, float]:
        axes.barh(numpy.zeros(len(timed)), ends - starts, left=starts, height=0.6, color=WORD_COLOR, edgecolor="white")
        for (text, _), middle in zip(timed, (starts + ends) / 2, strict=True):
            axes.text(middle, 0, text, ha="center", va="center", fontsize="small", clip_on=True)
        axes.set_ylim(-0.5, 0.5)
        axes.set_yticks([])
        return extent

    return draw


def _finest(node: TranscriptNode) -> list[TranscriptNode]:
    """Return the timed nodes below `node` that hold no timed node themselves, or `node`."""
    below = [found for child in node.children for found in _finest(child) if found.span is not None]
    return below or [node]


def _unit(units: Sequence[str]) -> str:
    """Return the unit that all `units` are, or nothing where they differ or count."""
    return units[0] if len(set(units)) == 1 and units[0] != "1" else ""
