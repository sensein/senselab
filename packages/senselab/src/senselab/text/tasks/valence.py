"""`text.valence`: the positive score less the negative one of each span `text.classify` scored for sentiment.

The task, its backend `numpy` and its worker (`load`, `handle`) are this module. It runs no model.
"""

from collections.abc import Mapping
from typing import Any

import numpy
from pydantic import Field, model_validator
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.results import TextSpans
from senselab_worker.faults import ContentFault

from senselab.signal.tasks import series

WORKER_MODULE = "senselab.text.tasks.valence"
MEASURE = "valence"


class ValenceParams(TaskParams):
    """Params of `text.valence`: the labels whose scores are the `positive` and the `negative` side."""

    positive: str = Field(
        default="positive",
        min_length=1,
        description="The label whose score counts for.",
        examples=["joy"],
        json_schema_extra={"contract_probe": "phone"},
    )
    negative: str = Field(
        default="negative",
        min_length=1,
        description="The label whose score counts against.",
        examples=["sadness"],
        json_schema_extra={"contract_probe": "call"},
    )

    @model_validator(mode="after")
    def _two_labels(self) -> "ValenceParams":
        if self.positive == self.negative:
            raise ValueError(f"positive and negative are both {self.positive!r}; valence needs two labels")
        return self


@task(name="text.valence", version="1", kind="transform")
class Valence:
    """Reduce each scored span of a text to one signed number: its positive less its negative score, in [-1, 1].

    The output is a row per span, labelled `valence`. A span that does not hold both labels once is refused.
    """

    inputs = {"scores": TextSpans}
    outputs = {"valence": TextSpans}
    Params = ValenceParams


@series.host_backend("text.valence", WORKER_MODULE, requirements=("numpy",))
class Numpy:
    """The difference in numpy, in float64."""


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def valence_of(scores: TextSpans, params: ValenceParams) -> TextSpans:
    """Return a row per distinct span of `scores`, in start order, its score `params.positive` less `params.negative`.

    Raises:
        ContentFault: the spans carry no scores, or one does not hold each of the two labels once.
    """
    if scores.score is None:
        raise ContentFault("the spans carry no scores")
    spans = numpy.stack([scores.start, scores.end], axis=1)
    distinct = numpy.unique(spans, axis=0)
    sides = []
    for label in (params.positive, params.negative):
        rows = numpy.flatnonzero(scores.label == label)
        rows = rows[numpy.lexsort((scores.end[rows], scores.start[rows]))]
        if not numpy.array_equal(spans[rows], distinct):
            raise ContentFault(
                f"each span needs one {label!r} score; the labels are {sorted(set(scores.label.tolist()))}"
            )
        sides.append(scores.score[rows])
    return TextSpans(
        text=scores.text,
        length=scores.length,
        start=distinct[:, 0],
        end=distinct[:, 1],
        label=numpy.full(len(distinct), MEASURE),
        score=sides[0] - sides[1],
    )


def _work(inputs: Mapping[str, Any], params: ValenceParams) -> dict[str, Any]:
    return {"valence": valence_of(series.series_of(inputs["scores"]), params)}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"valence": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, ValenceParams, _work)
