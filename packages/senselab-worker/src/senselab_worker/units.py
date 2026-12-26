"""Unit conversions shared by the kernel, the runtime and the worker modules."""

import math
from fractions import Fraction
from typing import Final

NS_PER_S: Final = 10**9  # invariant: nanoseconds in one second


def frame_at(t_ns: int, sampling_rate: float) -> int:
    """Index of the first sample at or after `t_ns`, sample k lying at k / sampling_rate seconds."""
    return math.ceil(Fraction(t_ns) * Fraction(sampling_rate) / NS_PER_S)
