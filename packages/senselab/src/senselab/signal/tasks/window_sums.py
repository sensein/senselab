"""The sum of every stretch of samples of one length."""

import numpy


def window_sums(x: numpy.ndarray, width: int) -> numpy.ndarray:
    """Return the sum of each `width` samples in a row of `x`, empty when `x` is shorter; `inf` in one gives `inf`.

    A sum is over its own samples alone, those up to the end of a block of `width` and those from the start of the next,
    so nothing of the samples before them is left in it. The work does not grow with `width`.
    """
    if x.size < width:
        return numpy.zeros(0)
    count = x.size - width + 1
    blocks = numpy.concatenate((x, numpy.zeros(-x.size % width))).reshape(-1, width)
    sums = numpy.cumsum(blocks[:, ::-1], axis=1)[:, ::-1].reshape(-1)[:count]
    ahead = numpy.cumsum(blocks, axis=1).reshape(-1)[width - 1 : x.size]
    ahead[::width] = 0.0
    sums += ahead
    return sums
