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
        raise ContentFault(f"no embedding in the {what}")
    spaces = sorted({e.space for e in embeddings})
    if len(spaces) > 1:
        raise ContentFault(f"the {what} are in {len(spaces)} spaces {spaces}; give embeddings of one space")
    sizes = sorted({len(e.vector) for e in embeddings})
    if len(sizes) > 1:
        raise ContentFault(f"the {what} have sizes {sizes}; give embeddings of one size")
    return spaces[0]
