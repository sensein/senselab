"""`senselab.plotting` draws each kind of value on one time axis, and refuses what it cannot draw truly."""

import io
import sys
import wave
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
    [line] = plot_aligned([table([(1, 2, "x"), (0, 1, "y")], [[2], [1]])]).axes[0].lines
    assert line.get_xdata().tolist() == [0.5, 1.5] and line.get_ydata().tolist() == [1, 2]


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


def test_a_repeated_label_gets_its_own_line_which_breaks_between_apart_rows(pyplot: Any) -> None:  # noqa: ANN401
    """Two people who never share a midpoint are two lines, and neither bridges the minute without them."""
    rows = [(0, 2, "ann"), (1.5, 3, "bo"), (60, 62, "ann"), (61, 64, "bo")]
    axes = plot_aligned([table(rows, [[1], [5], [2], [6]])]).axes[0]
    lines = {line.get_label(): line.get_ydata() for line in axes.lines if not line.get_label().startswith("_")}
    assert set(lines) == {"ann a", "bo a"}
    numpy.testing.assert_array_equal(lines["ann a"], [1, NAN, 2])
    numpy.testing.assert_array_equal(lines["bo a"], [5, NAN, 6])
    assert [text.get_text() for text in axes.get_legend().get_texts()] == ["ann a", "bo a"]


def test_rows_labelled_by_number_stay_one_line() -> None:
    """Labels that never repeat do not split a table."""
    [line] = plot_aligned([table([(n, n + 1, str(n)) for n in range(4)], numpy.arange(4)[:, None])]).axes[0].lines
    assert line.get_ydata().tolist() == [0, 1, 2, 3]


def test_a_line_that_is_reduced_still_breaks_between_apart_rows() -> None:
    """A long table with a gap does not join across it after it is reduced."""
    rows = [(n, n + 1, "x") for n in (*range(500), *range(5000, 5500))]
    [line] = plot_aligned([table(rows, numpy.ones((1000, 1)))], max_columns=10).axes[0].lines
    times, values = line.get_xdata(), line.get_ydata()
    assert times[numpy.isnan(values)].tolist() == [2750] and (numpy.diff(times) > 0).all()


def image(axes: Any) -> tuple[list[float], numpy.ndarray]:  # noqa: ANN401 - axes
    """Return the time edges of the image of `axes`, and the values of its first row, NaN where it is empty."""
    mesh = axes.collections[0]
    return mesh.get_coordinates()[0, :, 0].tolist(), numpy.ma.filled(mesh.get_array(), NAN)[0]


@pytest.mark.parametrize(
    ("spans", "edges", "shown"),
    [
        ([(0, 1), (2, 12), (13, 14)], [0, 1, 2, 12, 13, 14], [1, NAN, 2, NAN, 3]),
        ([(0, 1), (1, 2), (6, 7)], [0, 1, 2, 6, 7], [1, 2, NAN, 3]),
        ([(0, 2), (1, 3)], [0, 1, 2, 3], [1, 2, 2]),
    ],
)
def test_an_image_draws_each_row_from_its_start_to_its_end(
    spans: list[tuple[float, float]], edges: list[float], shown: list[float]
) -> None:
    """Rows of any length stand at their times, the time without rows is empty, and a later row covers."""
    values = numpy.arange(1, len(spans) + 1)[:, None] + numpy.zeros(len(WIDE))
    axes = plot_aligned([table([(*span, "frame") for span in spans], values, WIDE)]).axes[0]
    drawn_edges, drawn = image(axes)
    assert drawn_edges == edges and axes.get_xlim() == (edges[0], edges[-1])
    numpy.testing.assert_array_equal(drawn, shown)


def test_a_long_image_shows_the_mean_of_each_cell() -> None:
    """Four rows in two cells give two means; a missing value is left out."""
    values = numpy.array([[1.0], [3.0], [NAN], [5.0]]) + numpy.zeros(len(WIDE))
    rows = [(n, n + 1, "frame") for n in range(4)]
    edges, shown = image(plot_aligned([table(rows, values, WIDE)], max_columns=2).axes[0])
    assert edges == [0, 2, 4] and shown.tolist() == [2, 5]


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize(
    ("unit", "values", "scale"),
    [
        ("FS^2", [0.0, 1e-6, 1.0, NAN], "LogNorm"),
        ("FS^2", [0.0, 2.0, 2.0, 2.0], "LogNorm"),
        ("FS^2", [0.0, 0.0, 0.0, 0.0], "Normalize"),
        ("1", [-5.0, 0.0, 1.0, 2.0], "Normalize"),
        ("Hz", [1.0, 10.0, 100.0, 1000.0], "Normalize"),
    ],
)
def test_the_color_scale_is_logarithmic_for_power_only(unit: str, values: list[float], scale: str) -> None:
    """Power is on a logarithmic scale with its true values, zeros and all; signed and other values are linear."""
    rows = [(n, n + 1, "frame") for n in range(4)]
    held = table(rows, numpy.array(values)[:, None] + numpy.zeros(len(WIDE)), WIDE)
    figure = plot_aligned([held.model_copy(update={"value_units": (unit,) * len(WIDE)})])
    figure.savefig(io.BytesIO())
    mesh = figure.axes[0].collections[0]
    assert type(mesh.norm).__name__ == scale
    numpy.testing.assert_array_equal(image(figure.axes[0])[1], values)
    if scale == "LogNorm" and 1e-6 in values:
        assert (mesh.norm.vmin, mesh.norm.vmax) == (1e-6, 1.0)
        colors = mesh.to_rgba(mesh.get_array()).reshape(len(WIDE), 4, 4)[0]
        assert colors[0].tolist() == colors[1].tolist() and colors[3, 3] == 0


@pytest.mark.parametrize("seconds", [10, 60])
def test_words_do_not_overlap(seconds: int) -> None:
    """Words 0.3 s apart are staggered over rows; those that fit in none are counted in the panel."""
    nodes = tuple(
        TranscriptNode(text=("a", "people", "everything")[n % 3], span=span(n * 0.3, (n + 1) * 0.3))
        for n in range(round(seconds / 0.3))
    )
    said = Transcript(segments=(TranscriptNode(text="all", children=nodes),), extent=span(0, seconds), time_step_ns=1)
    figure = plot_aligned([said])
    figure.savefig(io.BytesIO())
    [axes] = figure.axes
    drawn = [text.get_window_extent() for text in axes.texts if text.get_visible()]
    assert not [(a, b) for n, a in enumerate(drawn) for b in drawn[n + 1 :] if a.overlaps(b)]
    panel = axes.get_window_extent()
    assert all(panel.x0 - 1 <= box.x0 and box.x1 <= panel.x1 + 1 and panel.y0 <= box.y0 <= panel.y1 for box in drawn)
    hidden = len(nodes) - len(drawn)
    assert axes.get_title(loc="right") == ("" if not hidden else f"{hidden} words not shown")
    assert len(drawn) == len(nodes) if seconds == 10 else len(drawn) > len(nodes) / 2


def test_words_too_many_for_the_panel_are_counted() -> None:
    """In a panel with room for one row, the words that would overlap are left out and the panel says so."""
    nodes = tuple(TranscriptNode(text="everything", span=span(n * 0.1, (n + 1) * 0.1)) for n in range(100))
    said = Transcript(segments=(TranscriptNode(text="all", children=nodes),), extent=span(0, 10), time_step_ns=1)
    [axes] = plot_aligned([said], figsize=(4, 0.8)).axes
    shown = sum(text.get_visible() for text in axes.texts)
    assert 0 < shown < 100 and axes.get_title(loc="right") == f"{100 - shown} words not shown"


def test_dollar_signs_in_data_are_drawn_as_they_are() -> None:
    """Text between dollar signs is not read as math, wherever it is drawn."""
    text = r"from $5_a\foo$ x"
    said = Transcript(segments=(TranscriptNode(text=text, span=span(0, 3)),), extent=span(0, 3), time_step_ns=1)
    measured = table([(0, 1, text), (1, 2, "bo"), (2, 3, text)], numpy.ones((3, 1)), (text,))
    wide = table([(0, 1, "frame")], numpy.ones((1, len(WIDE))), tuple(f"{text}{n}" for n in range(len(WIDE))))
    figure = plot_aligned({text: said, "turns": table([(0, 1, text)]), "line": measured, "image": wide})
    figure.savefig(io.BytesIO())
    words, bars, lines, colored = figure.axes[:4]
    literal = text.replace("$", r"\$")
    assert words.get_title(loc="left") == literal and words.texts[0].get_text() == text
    assert not words.texts[0].get_parse_math()
    assert bars.get_yticklabels()[0].get_text() == literal
    assert lines.get_legend().get_texts()[0].get_text() == f"{literal} {literal}"
    assert colored.get_yticklabels()[0].get_text() == f"{literal}0"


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
    samples: Any = [0.0]
    with pytest.raises(TypeError, match="not a list"):
        play(samples)


def test_play_keeps_the_level_of_the_sound(monkeypatch: pytest.MonkeyPatch) -> None:
    """A quiet sound is played quiet; a sample beyond full scale is refused with what to do."""
    display = pytest.importorskip("IPython.display")
    played: list[Any] = []
    monkeypatch.setattr(display, "display", played.append)
    play(sound([0.0, 0.1, -0.05]))
    with wave.open(io.BytesIO(played[0].data)) as held:
        samples = numpy.frombuffer(held.readframes(held.getnframes()), dtype=numpy.int16)
    assert numpy.abs(samples).max() / 32767 == pytest.approx(0.1, abs=1e-3)
    with pytest.raises(ValueError, match="divide its samples by 1.5"):
        play(sound([0.0, -1.5]))
    assert len(played) == 1
