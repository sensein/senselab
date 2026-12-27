"""What the embedding tasks share: one space and size, and what rounding leaves of a vector."""

from collections import Counter
from collections.abc import Sequence

import numpy
from senselab_core.kernel.results import Embedded
from senselab_worker.faults import ContentFault

MIN_EMBEDDINGS = 2
"""The fewest embeddings a pool or an enrolment is made of; one is not a sample of a distribution."""
ROUNDING = float(numpy.finfo(numpy.float32).eps)
"""The relative error of an embedding's components, which are float32: a vector within this many times its length of
zero, or of a centre, is rounding noise and has no direction."""


def one_space(embeddings: Sequence[Embedded], what: str) -> str:
    """Return the space the `what` (a plural noun) share.

    Raises:
        ContentFault: there is no embedding, or they differ in space or in size.
    """
    if not embeddings:
        raise ContentFault(f"no {what}: the list is empty")
    first = embeddings[0]
    for i, e in enumerate(embeddings):
        where = f"embedding {i} of the {what}, counting from 0,"
        if e.space != first.space:
            raise ContentFault(f"{where} is in the space {e.space!r}, the first in {first.space!r}; give one space")
        size, first_size = e.vectors.shape[1], first.vectors.shape[1]
        if size != first_size:
            raise ContentFault(f"{where} has size {size}, the first {first_size}; give one size")
    return first.space


def rows_of(embeddings: Sequence[Embedded], what: str) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    """Return the embeddings of the `what` as the rows of one matrix, and the place of each: its value and row there.

    Raises:
        ContentFault: as `one_space`, or there is no embedding in any of them.
    """
    one_space(embeddings, what)
    causes = [cause for e in embeddings for cause in e.missing]
    here = numpy.array([cause is None for cause in causes], dtype=bool)
    if not here.any():
        counted = ", ".join(f"{cause} {n}" for cause, n in Counter(causes).items())
        why = f"every row is missing ({counted})" if counted else "there are no rows"
        raise ContentFault(f"no {what} in the list of {len(embeddings)}: {why}")
    counts = [len(e.missing) for e in embeddings]
    source = numpy.repeat(numpy.arange(len(counts)), counts)
    row = numpy.concatenate([numpy.arange(count) for count in counts])
    return numpy.concatenate([e.vectors for e in embeddings])[here], source[here], row[here]
