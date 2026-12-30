"""What the embedding tasks share: one space and size, and what rounding leaves of a vector."""

from collections import Counter
from collections.abc import Sequence

import numpy
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.results import Embedded
from senselab_worker.faults import ContentFault

MIN_EMBEDDINGS = 2
"""The fewest embeddings a pool or an enrolment is made of; one is not a sample of a distribution."""
ROUNDING = float(numpy.finfo(numpy.float32).eps)
"""The relative error of an embedding's components, which are float32: a vector within this many times its length of
zero, or of a centre, is rounding noise and has no direction."""


def rank_of(singular: numpy.ndarray, centre: numpy.ndarray, count: int) -> int:
    """Return in how many directions `count` vectors vary, from the `singular` values of the vectors less `centre`.

    A singular value counts when it is over `ROUNDING` times the length of all the vectors together, before the centre
    was taken off (the root of the sum of their squares): the rounding of float32 components can add no more than that
    in any direction, so a column that is a sum of others adds none.
    """
    together = numpy.sqrt(numpy.sum(singular**2) + count * numpy.sum(centre**2))
    return int(numpy.count_nonzero(singular > ROUNDING * together))


def varying_columns(values: numpy.ndarray) -> numpy.ndarray:
    """Return which columns of `values` vary: range over `ROUNDING` times the column's largest magnitude."""
    varies: numpy.ndarray = numpy.ptp(values, axis=0) > ROUNDING * numpy.abs(values).max(axis=0)
    return varies


def one_space(embeddings: Sequence[Embedded | Absent], what: str) -> str:
    """Return the space the `what` (a plural noun) share, the absent ones aside.

    Raises:
        ContentFault: there is no embedding, or they differ in space or in size.
    """
    present = [(i, e) for i, e in enumerate(embeddings) if not isinstance(e, Absent)]
    if not present:
        raise ContentFault(f"no {what}: the list is empty" if not embeddings else f"no {what}: every one is absent")
    _, first = present[0]
    for i, e in present:
        where = f"embedding {i} of the {what}, counting from 0,"
        if e.space != first.space:
            raise ContentFault(f"{where} is in the space {e.space!r}, the first in {first.space!r}; give one space")
        size, first_size = e.vectors.shape[1], first.vectors.shape[1]
        if size != first_size:
            raise ContentFault(f"{where} has size {size}, the first {first_size}; give one size")
    return first.space


def stacked(
    embeddings: Sequence[Embedded | Absent], what: str
) -> tuple[numpy.ndarray, tuple[str | None, ...], numpy.ndarray, numpy.ndarray]:
    """Return every row of the `what` in order, its cause (None where it has a vector), and its value and row there.

    An `Absent` is one row of NaN, with its cause.

    Raises:
        ContentFault: as `one_space`.
    """
    one_space(embeddings, what)
    sample = next(e.vectors for e in embeddings if not isinstance(e, Absent))
    gap = numpy.full((1, sample.shape[1]), numpy.nan, dtype=sample.dtype)
    causes = [(e.cause,) if isinstance(e, Absent) else e.missing for e in embeddings]
    vectors = numpy.concatenate([gap if isinstance(e, Absent) else e.vectors for e in embeddings])
    counts = [len(rows) for rows in causes]
    source = numpy.repeat(numpy.arange(len(counts)), counts)
    row = numpy.concatenate([numpy.arange(count) for count in counts])
    return vectors, tuple(cause for rows in causes for cause in rows), source, row


def rows_of(embeddings: Sequence[Embedded | Absent], what: str) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    """Return the embeddings of the `what` as the rows of one matrix, and the place of each: its value and row there.

    An `Absent` has no row and keeps its place.

    Raises:
        ContentFault: as `one_space`, or there is no embedding in any of them.
    """
    vectors, every, source, row = stacked(embeddings, what)
    here = numpy.array([cause is None for cause in every], dtype=bool)
    if not here.any():
        causes = [cause for e in embeddings if not isinstance(e, Absent) for cause in e.missing]
        counted = ", ".join(f"{cause} {n}" for cause, n in Counter(causes).items())
        why = f"every row is missing ({counted})" if counted else "there are no rows"
        absent = Counter(e.cause for e in embeddings if isinstance(e, Absent))
        why += "; absent as a whole: " * bool(absent) + ", ".join(f"{cause} {n}" for cause, n in absent.items())
        raise ContentFault(f"no {what} in the list of {len(embeddings)}: {why}")
    return vectors[here], source[here], row[here]
