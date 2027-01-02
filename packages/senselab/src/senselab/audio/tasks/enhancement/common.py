"""Shared helpers of the `audio.enhance` workers: the wire form of samples, and the residual of an enhancement."""

from collections.abc import Mapping
from typing import Any

import numpy


def audio_like(wire: Mapping[str, Any], samples: numpy.ndarray) -> dict[str, Any]:
    """Return the `audio@5.0` wire form of `samples` `(channels, n)`, in the rate and clock of `wire`.

    The channel descriptions of `wire` are kept when `samples` has as many channels as it holds; otherwise one
    description is made per channel of `samples`, of the type and units of the first, named `ch0`, `ch1`, and so on.
    """
    group = wire["groups"]["audio"]
    data = numpy.asarray(samples, dtype=numpy.float32)
    if data.ndim != 2:  # noqa: PLR2004 - (channels, samples)
        raise ValueError(f"audio_like takes samples of shape (channels, samples), got {data.shape}")
    if data.shape[0] == len(group["channels"]):
        channels = group["channels"]
    else:
        first = group["channels"][0]
        channels = [{**first, "name": f"ch{i}", "placement": None, "reference": None} for i in range(data.shape[0])]
    held = {"channels": channels, "sampling_rate": group["sampling_rate"], "data": data}
    return {"format": "audio@5.0", "groups": {"audio": held}, "anchor": wire["anchor"]}


def residual_of(original: numpy.ndarray, enhanced: numpy.ndarray) -> numpy.ndarray:
    """Return `original - enhanced`, sample by sample, as float32.

    Both are one-channel, one-dimensional samples of the same length, on the same clock. A different length is
    refused: subtracting across a shift would put a sample against the wrong one.

    Raises:
        ValueError: when either is not one-dimensional, or their lengths differ.
    """
    original = numpy.asarray(original, dtype=numpy.float32)
    enhanced = numpy.asarray(enhanced, dtype=numpy.float32)
    if original.ndim != 1 or enhanced.ndim != 1:  # noqa: PLR2004 - one channel, one dimension
        raise ValueError(f"residual_of takes one-dimensional samples, got {original.shape} and {enhanced.shape}")
    if original.size != enhanced.size:
        raise ValueError(f"residual_of takes samples of one length, got {original.size} and {enhanced.size}")
    result: numpy.ndarray = (original - enhanced).astype(numpy.float32)
    return result
