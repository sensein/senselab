"""`labels.membership`: the labels with the largest scores in each window or span.

The backend `numpy` and its worker (`load`, `handle`) are this module. It reads scores a classifier wrote and runs no
model, so changing `top_k` never reruns the classifier.
"""

from collections.abc import Mapping
from typing import Any, overload

import numpy
from senselab_core.kernel.results import Intervals, Labeled, TextSpans
from senselab_worker.faults import ContentFault

from senselab._api.declarations import MembershipParams
from senselab.signal.tasks import series
from senselab.text.tasks.pii_spans.profile import SLICE_SOURCE

WORKER_MODULE = "senselab.labels.tasks.membership"
SCORE = "score"


@series.host_backend("labels.membership", WORKER_MODULE, requirements=("numpy",), data_sources=(SLICE_SOURCE,))
class Numpy:
    """The ranking in numpy: a stable sort of each window's or span's scores, descending."""


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _top_text_spans(scores: TextSpans, top_k: int) -> TextSpans:
    """Return the `top_k` largest-scoring rows of each span of `scores`, best first, spans in their first order.

    A tie keeps the earlier row first.

    Raises:
        ContentFault: rows have no scores, or a span holds a label twice.
    """
    if not len(scores.label):
        return scores
    if scores.score is None:
        raise ContentFault("the spans carry no scores to rank")
    spans = numpy.stack((scores.start, scores.end), axis=1)
    _, first_row, span = numpy.unique(spans, axis=0, return_index=True, return_inverse=True)
    group = first_row[span.reshape(-1)]
    if len(set(zip(group.tolist(), scores.label.tolist(), strict=True))) != len(group):
        raise ContentFault("a span holds one label twice; give one score per span and label")
    order = numpy.lexsort((-scores.score, group))
    rank = numpy.arange(len(order)) - numpy.searchsorted(group[order], group[order])
    kept = order[rank < top_k]
    return TextSpans(
        text=scores.text,
        length=scores.length,
        start=scores.start[kept],
        end=scores.end[kept],
        label=scores.label[kept],
        score=scores.score[kept],
    )


@overload
def top_labels(scores: Intervals, top_k: int) -> Intervals: ...
@overload
def top_labels(scores: TextSpans, top_k: int) -> TextSpans: ...
@overload
def top_labels(scores: Labeled, top_k: int) -> Intervals | TextSpans: ...
def top_labels(scores: Labeled, top_k: int) -> Intervals | TextSpans:
    """Return the `top_k` largest-scoring labels of each window or span of `scores`, best first, one row each.

    A tie keeps the earlier column, or row, first; a window or span has `min(top_k, labels)` rows. The result is of
    the type of `scores`.

    Raises:
        ContentFault: `scores` are not `Intervals` or `TextSpans`, carry no scores, or hold columns in different
            units or one label twice in a span.
    """
    if isinstance(scores, TextSpans):
        return _top_text_spans(scores, top_k)
    if not isinstance(scores, Intervals):
        raise ContentFault(f"labels.membership ranks `Intervals` or `TextSpans`, not {type(scores).__name__}")
    if scores.values is None or not scores.value_names:
        raise ContentFault("the scores carry no values to rank")
    units = set(scores.value_units)
    if len(units) > 1:
        raise ContentFault(f"the scores' columns are in different units {sorted(units)}, which cannot be ranked")
    keep = min(top_k, len(scores.value_names))
    order = numpy.argsort(-scores.values, axis=1, kind="stable")[:, :keep]
    kept = numpy.take_along_axis(scores.values, order, axis=1)
    return Intervals(
        start_ns=numpy.repeat(scores.start_ns, keep),
        end_ns=numpy.repeat(scores.end_ns, keep),
        label=numpy.asarray(scores.value_names, dtype=str)[order].reshape(-1),
        clock_id=scores.clock_id,
        time_step_ns=scores.time_step_ns,
        value_names=(SCORE,),
        value_units=scores.value_units[:1],
        values=kept.reshape(-1, 1),
    )


def _work(inputs: Mapping[str, Any], params: MembershipParams) -> dict[str, Any]:
    return {"labels": top_labels(series.series_of(inputs["scores"]), params.top_k)}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"labels": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, MembershipParams, _work)
