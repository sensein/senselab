"""How the backends of `audio.speaker_roles` turn a score of each frame into spans and roles."""

from typing import Any

import numpy
import pytest
from senselab.audio.tasks.speaker_roles import spans
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.wire import from_wire_form

pytestmark = pytest.mark.logic

STEP = 20_000_000


def _frames(text: str) -> numpy.ndarray:
    """Return one frame per character of `text`, active where it is `#`."""
    return numpy.array([c == "#" for c in text])


def _rows(wire: dict[str, Any]) -> list[tuple[str, float, float, float]]:
    """Return `(label, start, end, score)` of each row, in frames."""
    read = from_wire_form(wire)
    assert isinstance(read, Intervals) and read.values is not None and read.value_names == (spans.SCORE,)
    return [
        (str(label), int(a) / STEP, int(b) / STEP, round(float(v), 6))
        for label, a, b, v in zip(read.label, read.start_ns, read.end_ns, read.values[:, 0], strict=True)
    ]


def _shown(active: numpy.ndarray) -> str:
    return "".join("#" if a else "." for a in active)


@pytest.mark.parametrize(
    ("given", "gap", "span", "want"),
    [
        ("##..##", 3, 1, "######"),
        ("##...##", 3, 1, "##...##"),
        ("..#..##..", 1, 2, ".....##.."),
        ("#.#.#", 2, 5, "#####"),
        ("..##", 9, 1, "..##"),
        ("....", 9, 9, "...."),
        ("", 1, 1, ""),
    ],
)
def test_gaps_are_filled_and_then_short_runs_dropped(given: str, gap: int, span: int, want: str) -> None:
    """A gap or run of exactly the limit stays; silence before the first and after the last run is no gap."""
    frames = _frames(given)
    assert _shown(spans.tidy(frames, STEP, gap * STEP, span * STEP)) == want
    assert _shown(frames) == given


def test_a_span_has_the_mean_score_of_its_frames_and_ends_with_the_audio() -> None:
    """Rows are ordered by start, labels overlap, and the last frame is cut at the end of the audio."""
    active = {"b": _frames(".###"), "a": _frames("##.#")}
    scores = {"b": numpy.array([0, 0.3, 0.6, 0.9]), "a": numpy.array([0.2, 0.4, 0, 1.0])}
    wire = spans.spans_wire(active, scores, "c", STEP, 3 * STEP + STEP // 2)
    assert _rows(wire) == [("a", 0, 2, 0.3), ("b", 1, 3.5, 0.6), ("a", 3, 3.5, 1.0)]
    assert wire["time_step_ns"] == STEP and wire["clock_id"] == "c"


def test_nothing_heard_gives_no_rows() -> None:
    """Silence is two empty tables."""
    empty = {"x": _frames("..."), "y": _frames("...")}
    out = spans.outputs(
        empty, dict.fromkeys(empty, numpy.zeros(3)), {"child": ["x"], "adult": ["y"]}, numpy.max, "c", STEP, 3 * STEP
    )
    assert _rows(out["spans"]) == _rows(out["roles"]) == []


def test_a_role_is_heard_where_any_of_its_labels_is() -> None:
    """`both` counts for each role, touching labels of one role are one row, and roles overlap."""
    active = {"child": _frames("##...."), "adult": _frames("....##"), "both": _frames("..##..")}
    scores = {"child": numpy.full(6, 0.5), "adult": numpy.full(6, 0.25), "both": numpy.full(6, 0.125)}
    out = spans.outputs(
        active,
        scores,
        {"child": ["child", "both"], "adult": ["adult", "both"]},
        lambda s: s.sum(axis=0),
        "c",
        STEP,
        6 * STEP,
    )
    assert [r[:3] for r in _rows(out["spans"])] == [("child", 0, 2), ("both", 2, 4), ("adult", 4, 6)]
    assert _rows(out["roles"]) == [("child", 0, 4, 0.625), ("adult", 2, 6, 0.375)]
