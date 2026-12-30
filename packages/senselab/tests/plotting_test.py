"""`senselab.plotting` draws each kind of value on one time axis, and refuses what it cannot draw truly."""

import sys
from collections.abc import Iterator, Sequence
from typing import Any

import numpy
import pytest
from senselab.plotting import MOST_LINES, _reduced, play
from senselab_core.kernel.results import Events, Intervals, Transcript, TranscriptNode
from senselab_core.kernel.signals import Audio, ChannelInfo, IrregularGroup, Recording
from senselab_core.kernel.time import Span, TimeAnchor

from senselab import plotting

pytestmark = pytest.mark.logic

NS = 1_000_000_000
CLOCK = "content:made-up"
NAN = numpy.nan
plot_aligned: Any = plotting.plot_aligned
"""Untyped here: what a figure holds is typed too widely to read back."""


@pytest.fixture(autouse=True)
def pyplot() -> Iterator[Any]:
    """Give pyplot without a screen, and close every figure afterwards."""
    pytest.importorskip("matplotlib").use("Agg")
    pyplot = pytest.importorskip("matplotlib.pyplot")

    yield pyplot
    pyplot.close("all")


def table(rows: Sequence[tuple[float, float, str]], values: Any = None, names: tuple[str, ...] = ("a",)) -> Intervals:  # noqa: ANN401 - rows of numbers
    """Return the `rows`, each a start and end in seconds and a label, with a column of `values` per name."""
    given = {} if values is None else {"value_names": names, "value_units": ("Hz",) * len(names)}
    return Intervals(
        start_ns=numpy.array([round(start * NS) for start, _, _ in rows], dtype=numpy.int64),
        end_ns=numpy.array([round(end * NS) for _, end, _ in rows], dtype=numpy.int64),
        label=numpy.array([label for *_, label in rows], dtype=str),
        clock_id=CLOCK,
        time_step_ns=1,
        values=None if values is None else numpy.array(values, dtype=numpy.float64),
        **given,
    )


def events(rows: Sequence[tuple[float, str]]) -> Events:
    """Return an event per row."""
    times = numpy.array([round(time * NS) for time, _ in rows], dtype=numpy.int64)
    labels = numpy.array([label for _, label in rows], dtype=str)
    return Events(time_ns=times, label=labels, value=None, clock_id=CLOCK, time_step_ns=1)


def span(start: float, end: float) -> Span:
    """Return a span in seconds."""
    return Span(start_ns=round(start * NS), end_ns=round(end * NS), clock_id=CLOCK)


def sound(values: Any, rate: int = 100) -> Audio:  # noqa: ANN401 - rows of numbers
    """Return the audio of `values` on the clock of the other values."""
    held = Audio.from_array(numpy.atleast_2d(numpy.array(values, dtype=numpy.float32)), rate)
    return held.model_copy(update={"anchor": TimeAnchor(clock_id=CLOCK, absolute_start_ns=None)})


def test_every_panel_shares_the_time_axis_of_all_values() -> None:
    """The axis runs from the first start to the last end, and each panel has its name."""
    words = Transcript(
        segments=(TranscriptNode(text="hello there", children=(TranscriptNode(text="hello", span=span(1, 1.5)),)),),
        extent=span(0, 3),
        time_step_ns=1,
    )
    figure = plot_aligned(
        {
            "voice": sound(numpy.zeros(200)),
            "turns": table([(1, 3, "ann")]),
            "coughs": events([(2, "cough")]),
            "said": words,
        }
    )
    assert [axes.get_title(loc="left") for axes in figure.axes] == ["voice", "turns", "coughs", "said"]
    assert {axes.get_xlim() for axes in figure.axes} == {(0.0, 3.0)}
    assert [text.get_text() for text in figure.axes[3].texts] == ["hello"]
    assert figure.axes[3].texts[0].get_position()[0] == pytest.approx(1.25)


def test_a_label_has_one_color_and_one_row() -> None:
    """The bars of one label stand in its row, and the other panel gives it the same color."""
    figure = plot_aligned([table([(0, 1, "ann"), (1, 2, "bo"), (2, 3, "ann")]), events([(1, "bo"), (2, "ann")])])
    bars = figure.axes[0].patches
    where = {(round(bar.get_x()), bar.get_y() + bar.get_height() / 2): bar.get_facecolor() for bar in bars}
    assert set(where) == {(0, 0), (2, 0), (1, 1)}
    marks = {marks.get_color()[0].tolist().__repr__() for marks in figure.axes[1].collections}
    assert marks == {list(color).__repr__() for color in where.values()}
    assert [tick.get_text() for tick in figure.axes[0].get_yticklabels()] == ["ann", "bo"]


def test_rows_at_the_same_time_get_a_line_per_label() -> None:
    """Two people measured at the same times are two lines, not one that jumps between them."""
    rows = [(0, 1, "ann"), (0, 1, "bo"), (1, 2, "ann"), (1, 2, "bo")]
    lines = plot_aligned([table(rows, [[1], [5], [2], [6]])]).axes[0].lines
    assert {line.get_label(): line.get_ydata().tolist() for line in lines} == {"ann a": [1, 2], "bo a": [5, 6]}


def test_rows_are_drawn_in_the_order_of_time() -> None:
    """A table whose rows are out of order is one line forward in time."""
    [line] = plot_aligned([table([(2, 3, "x"), (0, 1, "y")], [[2], [1]])]).axes[0].lines
    assert line.get_xdata().tolist() == [0.5, 2.5] and line.get_ydata().tolist() == [1, 2]


def test_a_value_between_gaps_is_a_dot() -> None:
    """A line needs two points; a lone value is marked, and a gap is not bridged."""
    rows = [(n, n + 1, "x") for n in range(5)]
    line, dots = plot_aligned([table(rows, [[1], [NAN], [2], [NAN], [NAN]])]).axes[0].lines
    assert numpy.isnan(line.get_ydata()).sum() == 3
    assert dots.get_marker() == "." and dots.get_ydata().tolist() == [1, 2]


def test_a_long_line_keeps_its_peaks_and_its_gaps() -> None:
    """The least and the greatest value of each column stay, and a long gap stays a gap."""
    values = numpy.sin(numpy.arange(100_000) / 50)
    values[12_345], values[50_000:60_000] = 9.0, NAN
    times, kept = _reduced(numpy.arange(100_000), values, 100)
    assert len(kept) <= 200 and numpy.nanmax(kept) == 9.0 and times[numpy.nanargmax(kept)] == 12_345
    assert numpy.isnan(kept[(times >= 50_000) & (times < 60_000)]).all() and (numpy.diff(times) > 0).all()


WIDE = tuple(f"bin{n}" for n in range(MOST_LINES + 1))


def test_an_image_leaves_the_time_without_rows_empty() -> None:
    """Rows from 0 to 2 s and from 6 to 8 s stand where they are; between them the image is empty."""
    rows = [(start, start + 1, "frame") for start in (0, 1, 6, 7)]
    values = numpy.arange(4)[:, None] + numpy.zeros(len(WIDE))
    axes = plot_aligned([table(rows, values, WIDE)]).axes[0]
    shown = axes.images[0].get_array().filled(NAN)
    assert axes.images[0].get_extent()[:2] == [0, 8] and axes.get_xlim() == (0, 8)
    numpy.testing.assert_array_equal(shown[0], [0, 1, NAN, NAN, NAN, NAN, 2, 3])


def test_a_long_image_shows_the_mean_of_each_cell() -> None:
    """Four rows in two cells give two means; a missing value is left out."""
    values = numpy.array([[1.0], [3.0], [NAN], [5.0]]) + numpy.zeros(len(WIDE))
    rows = [(n, n + 1, "frame") for n in range(4)]
    axes = plot_aligned([table(rows, values, WIDE)], max_columns=2).axes[0]
    assert axes.images[0].get_array()[0].tolist() == [2, 5]


def test_an_image_of_several_rows_at_one_time_is_refused(pyplot: Any) -> None:  # noqa: ANN401 - a module
    """Which of the two rows to show is not guessed, and no empty figure is left open."""
    with pytest.raises(ValueError, match="one label"):
        plot_aligned([table([(0, 1, "ann"), (0, 1, "bo")], numpy.zeros((2, len(WIDE))), WIDE)])
    assert not pyplot.get_fignums()


def test_a_recording_gets_a_panel_per_group_with_its_unit() -> None:
    """Each group is a panel, a line per channel, at the times of its samples."""
    group = IrregularGroup(
        channels=(ChannelInfo(name="x", type="misc", units="m"), ChannelInfo(name="y", type="misc", units="m")),
        timestamps_ns=numpy.array([1, 3], dtype=numpy.int64) * NS,
        data=numpy.array([[1.0, 2.0], [3.0, 4.0]]),
    )
    anchor = TimeAnchor(clock_id=CLOCK, absolute_start_ns=None)
    figure = plot_aligned({"walk": Recording(groups={"left": group, "right": group}, anchor=anchor)})
    assert [axes.get_title(loc="left") for axes in figure.axes] == ["walk: left", "walk: right"]
    assert figure.axes[0].get_ylabel() == "m" and figure.axes[0].lines[1].get_xdata().tolist() == [1, 3]


@pytest.mark.parametrize(
    ("values", "said"),
    [
        ([], "nothing to draw"),
        ([table([])], "no row"),
        ([events([])], "no row"),
        ([Transcript(segments=(TranscriptNode(text="hello"),))], "no word or segment"),
        ([3], "int is not drawn"),
        ([table([(0, 1, "a")]), Audio.from_array(numpy.zeros((1, 4), dtype=numpy.float32), 4)], "different clocks"),
    ],
)
def test_what_cannot_be_drawn_is_refused(values: list[object], said: str) -> None:
    """Nothing to draw, another type, and times that cannot be compared are refused with the reason."""
    with pytest.raises(ValueError, match=said):
        plot_aligned(values)


def test_without_the_extra_the_error_says_how_to_get_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing matplotlib or IPython names the extra."""
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    monkeypatch.setitem(sys.modules, "IPython", None)
    with pytest.raises(ImportError, match=r"senselab\[plot\]"):
        plot_aligned([events([(1, "a")])])
    with pytest.raises(ImportError, match=r"senselab\[plot\]"):
        play(sound([0.0, 1.0]))


def test_play_shows_a_player_at_the_rate_of_the_sound(capsys: pytest.CaptureFixture[str]) -> None:
    """One and two channels are played; three, and what is not sound, are refused."""
    pytest.importorskip("IPython")
    play(sound([[0.0, 1.0]]))
    play(sound([[0.0, 1.0], [1.0, 0.0]]))
    assert capsys.readouterr().out.count("Audio object") == 2
    with pytest.raises(ValueError, match="not 3"):
        play(sound(numpy.zeros((3, 4))))
    with pytest.raises(TypeError, match="not a list"):
        play([0.0])
