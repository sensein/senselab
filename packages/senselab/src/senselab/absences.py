"""What the absent values of a list mean for a task that takes the others."""

from collections.abc import Sequence

from senselab_core.kernel.absent import Absent


def absence_of_all(values: Sequence[object]) -> Absent | None:
    """Return the absence that a result made of the list `values` is, None when it can be made of those present.

    It is the first one whose cause is the environment's, which a rerun may fill, or the first when all are absent.
    """
    absent = [v for v in values if isinstance(v, Absent)]
    passing = [a for a in absent if a.cause_class == "environment"]
    return (passing or absent)[0] if passing or (absent and len(absent) == len(values)) else None
