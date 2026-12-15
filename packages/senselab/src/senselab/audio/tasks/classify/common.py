"""What the `audio.classify` workers share: the label names of a model and the wire form of its windows' scores.

Imports are stdlib and numpy, so an isolated backend's env needs nothing else.
"""

from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy

SCORE_UNIT = "1"
"""The unit of a score: a probability, or a dimensionless logit."""


def check_names(names: Sequence[str], who: str) -> tuple[str, ...]:
    """Return `names` as a tuple, each a column of the scores.

    Raises:
        ValueError: when there is none, or a name repeats (two columns could not be told apart).
    """
    kept = tuple(names)
    repeated = sorted(name for name, count in Counter(kept).items() if count > 1)
    if not kept or repeated:
        raise ValueError(f"{who} needs distinct label names, got {len(kept)} with repeats {repeated}")
    return kept


def scores_wire(  # noqa: PLR0913 - the windows' times, their scores and names, the clock and the time step
    starts_ns: Sequence[int],
    ends_ns: Sequence[int],
    scores: numpy.ndarray,
    names: Sequence[str],
    clock_id: str,
    step_ns: int,
    units: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Return the `intervals@3.0` wire form of windows `[starts_ns, ends_ns)` holding `scores` `(windows, labels)`.

    Row `i` is labelled `i`; column `j` is named `names[j]`, in `units[j]` (`SCORE_UNIT` for each when none are given).
    """
    return {
        "format": "intervals@3.0",
        "start_ns": numpy.array(starts_ns, dtype=numpy.int64),
        "end_ns": numpy.array(ends_ns, dtype=numpy.int64),
        "label": numpy.arange(len(starts_ns), dtype=numpy.int64),
        "clock_id": clock_id,
        "time_step_ns": step_ns,
        "value_names": list(names),
        "value_units": [SCORE_UNIT] * len(names) if units is None else list(units),
        "values": numpy.asarray(scores, dtype=numpy.float64).reshape(len(starts_ns), len(names)),
    }
