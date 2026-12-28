"""Places in a list a task was given, and which of its values were absent."""

import itertools
from collections.abc import Sequence
from typing import Annotated

import numpy
from pydantic import BeforeValidator

from senselab_core.kernel._base import ArrayForm, as_int64_array


def _places(v: object) -> numpy.ndarray:
    a = as_int64_array(v, "places")
    if numpy.any(a < 0):
        raise ValueError("a place is counted from 0")
    return a


PlaceArray = Annotated[
    numpy.ndarray,
    BeforeValidator(_places),
    ArrayForm(("integer",), 1, None, "One place or count per row, from 0."),
]


def check_absent_places(absent_source: numpy.ndarray, absent_cause: Sequence[str], held: numpy.ndarray) -> None:
    """Check that `absent_source` names each absent value once, in order and with a cause, and none that `held` names.

    Raises:
        ValueError: it does not.
    """
    places = absent_source.tolist()
    if len(places) != len(absent_cause) or any(a >= b for a, b in itertools.pairwise(places)):
        raise ValueError("absent_source names each absent value once, in the order given, with one absent_cause")
    if both := sorted(set(places) & set(held.tolist())):
        raise ValueError(f"the values at {both} are absent and hold rows")
