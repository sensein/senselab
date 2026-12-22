"""What the detection metrics share: the packaged settings and the precision, recall or F1 `Metric` of a matching."""

from importlib import resources
from typing import Any, Literal

from senselab_core.kernel.results import Metric
from senselab_core.runtime.config import load_yaml

SETTINGS_FILE = "metrics/data/detection.yaml"
SETTINGS: dict[str, Any] = load_yaml(resources.files("senselab").joinpath(SETTINGS_FILE), "detection.yaml")
EMPTY_VALUE = 1.0
Measure = Literal["precision", "recall", "f1"]


def prf_metric(task: str, measure: Measure, matched: int, n_reference: int, n_hypothesis: int) -> Metric:
    """Return `measure` of `matched` one-to-one matches between `n_reference` and `n_hypothesis` items, as parts.

    Precision is `matched / n_hypothesis`, recall `matched / n_reference` and F1 `2 * matched` over their sum. A
    measure whose denominator is 0 is `EMPTY_VALUE` and adds nothing to a pooled ratio.
    """
    numerator, denominator = {
        "precision": (matched, n_hypothesis),
        "recall": (matched, n_reference),
        "f1": (2 * matched, n_reference + n_hypothesis),
    }[measure]
    return Metric(
        name=f"{task}_{measure}",
        value=numerator / denominator if denominator else EMPTY_VALUE,
        unit="ratio",
        items=max(1, n_reference + n_hypothesis),
        numerator=float(numerator),
        denominator=float(denominator),
        empty_value=EMPTY_VALUE,
    )
