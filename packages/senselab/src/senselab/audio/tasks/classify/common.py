"""What the `audio.classify` workers share: the wire form of a model's scores over its windows.

Imports are stdlib and numpy, so an isolated backend's env needs nothing else.
"""

from collections.abc import Sequence
from typing import Any

import numpy

SCORE_UNIT = "1"
"""The unit of a score: a probability, or a dimensionless logit."""


def scores_wire(  # noqa: PLR0913 - the windows' times, their scores and names, the clock and the time step
    starts_ns: Sequence[int],
    ends_ns: Sequence[int],
    scores: numpy.ndarray,
    names: Sequence[str],
    clock_id: str,
    step_ns: int,
    units: Sequence[str] | None = None,
    labels: numpy.ndarray | None = None,
) -> dict[str, Any]:
    """Return the `intervals@3.0` wire form of windows `[starts_ns, ends_ns)` holding `scores` `(windows, labels)`.

    Row `i` is labelled `labels[i]`, `i` when no labels are given. Column `j` is named `names[j]`, in `units[j]`
    (`SCORE_UNIT` for each when none are given).
    """
    return {
        "format": "intervals@3.0",
        "start_ns": numpy.array(starts_ns, dtype=numpy.int64),
        "end_ns": numpy.array(ends_ns, dtype=numpy.int64),
        "label": numpy.arange(len(starts_ns), dtype=numpy.int64) if labels is None else labels,
        "clock_id": clock_id,
        "time_step_ns": step_ns,
        "value_names": list(names),
        "value_units": [SCORE_UNIT] * len(names) if units is None else list(units),
        "values": numpy.asarray(scores, dtype=numpy.float64).reshape(len(starts_ns), len(names)),
    }
