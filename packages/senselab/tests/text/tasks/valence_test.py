"""`text.valence`: the positive score less the negative one of each scored span, a host task that runs no model."""

from typing import Any

import numpy
import pytest
from hypothesis import given
from hypothesis import strategies as st
from senselab.text.tasks import valence as subject
from senselab.text.tasks.valence import ValenceParams, valence_of
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import TextSpans
from senselab_core.kernel.signals import PlainText
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_worker.faults import ContentFault

LOCK_RECORDS = packaged_lock_records("senselab")
TEXT = PlainText(content="a fine day, then rain")
NAMES = ("negative", "neutral", "positive")
PARAMS = ValenceParams()


def _scores(
    rows: list[list[float]], names: tuple[str, ...] = NAMES, spans: tuple[tuple[int, int], ...] = ((0, 10), (5, 21))
) -> TextSpans:
    flat = [(*span, name, score) for span, row in zip(spans, rows, strict=False) for name, score in zip(names, row)]
    start, end, label, score = zip(*flat, strict=True)
    return TextSpans.over(TEXT, start=start, end=end, label=numpy.array(label), score=score)


@pytest.mark.logic
def test_each_span_has_its_valence() -> None:
    """A row per scored span, labelled `valence`, holding the positive less the negative score over the same text."""
    out = valence_of(_scores([[0.1, 0.2, 0.7], [0.6, 0.3, 0.1]]), PARAMS)
    assert (out.text, out.length) == (TEXT.identity, len(TEXT.content))
    assert (out.start.tolist(), out.end.tolist()) == ([0, 5], [10, 21])
    assert out.label.tolist() == ["valence", "valence"]
    assert out.score is not None and numpy.allclose(out.score, [0.6, -0.5])


@pytest.mark.logic
@given(st.lists(st.tuples(st.floats(0, 1), st.floats(0, 1)), min_size=1, max_size=2), st.permutations(range(3)))
def test_the_order_of_the_labels_does_not_matter(pairs: list[tuple[float, float]], order: list[int]) -> None:
    """Permuting each span's rows leaves its valence unchanged, and swapping the two labels negates it."""
    rows = [[n, 0.0, p] for n, p in pairs]
    out = valence_of(_scores(rows), PARAMS)
    moved = valence_of(_scores([[r[i] for i in order] for r in rows], tuple(NAMES[i] for i in order)), PARAMS)
    swapped = valence_of(_scores(rows), ValenceParams(positive="negative", negative="positive"))
    assert out.score is not None and moved.score is not None and swapped.score is not None
    assert numpy.array_equal(out.score, moved.score) and numpy.array_equal(out.score, -swapped.score)


@pytest.mark.logic
def test_scores_of_a_blank_text_have_no_valence_rows() -> None:
    """No scored span gives no row."""
    none = numpy.array([], dtype=numpy.int64)
    empty = TextSpans.over(TEXT, start=none, end=none, label=none.astype(str), score=none)
    assert len(valence_of(empty, PARAMS).start) == 0


@pytest.mark.logic
def test_spans_that_do_not_hold_each_label_once_are_refused() -> None:
    """Emotion scores, a span with one label only, a label given twice for a span, and unscored spans are faults."""
    both = _scores([[0.1, 0.2, 0.7]])
    partial = TextSpans.over(TEXT, start=[0, 5], end=[4, 9], label=numpy.array(["negative", "positive"]), score=[0, 1])
    for bad in (
        _scores([[0.5, 0.5]], ("joy", "anger")),
        partial,
        _scores([[0.1, 0.2, 0.7]], ("negative", "positive", "positive")),
        both.model_copy(update={"score": None}),
    ):
        with pytest.raises(ContentFault):
            valence_of(bad, PARAMS)


@pytest.mark.logic
def test_one_label_for_both_sides_is_refused() -> None:
    """A label less itself is always 0, so the params refuse it."""
    with pytest.raises(ValueError, match="positive"):
        ValenceParams(positive="joy", negative="joy")


@pytest.mark.logic
def test_the_worker_answers_a_wire_form() -> None:
    """`handle` reads and writes `text-spans@1.0`; a fault is its item's own."""
    good, bad = _scores([[0.1, 0.2, 0.7]]), _scores([[0.5, 0.5]], ("joy", "anger"))
    items = [{"id": i, "inputs": {"scores": wire_form(v)}} for i, v in (("a", good), ("b", bad))]
    a, b = subject.handle(None, items, {})
    out = from_wire_form(a["outputs"]["valence"])
    assert isinstance(out, TextSpans) and out.score is not None and numpy.allclose(out.score, [0.6])
    assert isinstance(b["error"], ContentFault)


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("text.valence::", "text.valence/numpy::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()
