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


def rows_of(embeddings: Sequence[Embedded | Absent], what: str) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    """Return the embeddings of the `what` as the rows of one matrix, and the place of each: its value and row there.

    An `Absent` has no row and keeps its place.

    Raises:
        ContentFault: as `one_space`, or there is no embedding in any of them.
    """
    one_space(embeddings, what)
    missing = [() if isinstance(e, Absent) else e.missing for e in embeddings]
    causes = [cause for rows in missing for cause in rows]
    here = numpy.array([cause is None for cause in causes], dtype=bool)
    if not here.any():
        counted = ", ".join(f"{cause} {n}" for cause, n in Counter(causes).items())
        why = f"every row is missing ({counted})" if counted else "there are no rows"
        absent = Counter(e.cause for e in embeddings if isinstance(e, Absent))
        why += "; absent as a whole: " * bool(absent) + ", ".join(f"{cause} {n}" for cause, n in absent.items())
        raise ContentFault(f"no {what} in the list of {len(embeddings)}: {why}")
    counts = [len(rows) for rows in missing]
    source = numpy.repeat(numpy.arange(len(counts)), counts)
    row = numpy.concatenate([numpy.arange(count) for count in counts])
    vectors = numpy.concatenate([e.vectors for e in embeddings if not isinstance(e, Absent)])
    return vectors[here], source[here], row[here]
