"""`metrics.span_f1`: micro F1, precision or recall of hypothesis `TextSpans` against reference spans of the same text.

A hypothesis span is correct when a reference span has the same start, end and label; each reference span
is matched at most once. Precision is correct over hypothesis spans, recall correct over reference spans.
`label` scores the spans of one label; without it all are pooled.
"""

from collections import Counter
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import Field
from senselab_core.kernel.declare import InputsAgree, TaskParams, backend, task
from senselab_core.kernel.results import Metric, TextSpans

from senselab.metrics.tasks import _worker
from senselab.metrics.tasks._detection import SETTINGS_FILE, prf_metric

WORKER_MODULE = "senselab.metrics.tasks.span_f1"
load = _worker.load
EMPTY_VALUE = 1.0


class SpanF1Params(TaskParams):
    """Params of `metrics.span_f1`: the `measure` and one `label`."""

    measure: Literal["f1", "precision", "recall"] = Field(default="f1", description="What to score.")
    label: str | None = Field(default=None, description="The one label to score; none pools every label.")


@task(
    name="metrics.span_f1",
    replaces=("span_f1",),
    version="1",
    kind="transform",
    constraints=(InputsAgree(ports=("reference", "hypothesis"), property="text"),),
    data_sources=(SETTINGS_FILE,),
)
class SpanF1:
    """Score hypothesis text spans against reference spans: exact-match micro F1, precision or recall."""

    inputs = {"reference": TextSpans, "hypothesis": TextSpans}
    outputs = {"metric": Metric}
    Params = SpanF1Params


@backend(
    task="metrics.span_f1",
    name="numpy-span-f1",
    worker=WORKER_MODULE,
    data_sources=(SETTINGS_FILE,),
    **_worker.HOST_BACKEND,
)
class NumpySpanF1:
    """Multiset intersection of `(start, end, label)` triples."""


def _triples(spans: TextSpans) -> Counter[tuple[int, int, str]]:
    return Counter(zip(spans.start.tolist(), spans.end.tolist(), (str(x) for x in spans.label.tolist())))


def score(inputs: Mapping[str, Any], params: SpanF1Params | None = None) -> Metric:
    """Return `params.measure` of `inputs["hypothesis"]` against `inputs["reference"]`; no params is the defaults."""
    params = params or SpanF1Params()
    ref: TextSpans = inputs["reference"]
    hyp: TextSpans = inputs["hypothesis"]
    _worker.require_same("text", ref.text, hyp.text)
    expected, found = _triples(ref), _triples(hyp)
    if params.label is not None:
        expected, found = (
            Counter({triple: n for triple, n in spans.items() if triple[2] == params.label})
            for spans in (expected, found)
        )
    if params.measure != "f1":
        matched = sum((expected & found).values())
        return prf_metric("span_f1", params.measure, matched, sum(expected.values()), sum(found.values()))
    numerator, denominator = 2.0 * sum((expected & found).values()), float(sum(expected.values()) + sum(found.values()))
    return Metric(
        name="span_f1",
        value=numerator / denominator if denominator else EMPTY_VALUE,
        unit="ratio",
        items=max(1, sum(expected.values()) + sum(found.values())),
        numerator=numerator,
        denominator=denominator,
        empty_value=EMPTY_VALUE,
    )


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `metric@2.0` wire form per item, or its fault."""
    return _worker.serve(state, items, params, SpanF1Params, score)
