"""What the embedding tasks share: one space and size, and what rounding leaves of a vector."""

from collections.abc import Sequence

import numpy
from senselab_core.kernel.results import Embedding
from senselab_worker.faults import ContentFault

MIN_EMBEDDINGS = 2
"""The fewest embeddings a pool or an enrolment is made of; one is not a sample of a distribution."""
ROUNDING = float(numpy.finfo(numpy.float32).eps)
"""The relative error of an embedding's components, which are float32: a vector within this many times its length of
zero, or of a centre, is rounding noise and has no direction."""


def one_space(embeddings: Sequence[Embedding], what: str) -> str:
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
        if len(e.vector) != len(first.vector):
            raise ContentFault(f"{where} has size {len(e.vector)}, the first {len(first.vector)}; give one size")
    return first.space
