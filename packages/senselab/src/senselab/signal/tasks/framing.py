"""The centred, reflect-padded, Hann-windowed frames of one channel's samples."""

from collections.abc import Iterator

import numpy
from scipy import signal as scipy_signal

__all__ = ["frame_spectra"]
BLOCK_FRAMES = 4096
"""Frames transformed at once; it bounds memory and changes no value."""


def frame_spectra(x: numpy.ndarray, n_fft: int, hop: int, remove_mean: bool) -> Iterator[numpy.ndarray]:
    """Yield the spectra `(frames, bins)` of `x`'s `1 + n // hop` reflect-padded, periodic-Hann frames, in blocks."""
    pad = n_fft // 2
    padded = numpy.pad(x, pad, mode="reflect")
    count = 1 + x.size // hop
    view = numpy.lib.stride_tricks.sliding_window_view(padded, n_fft)[::hop][:count]
    taper = scipy_signal.get_window("hann", n_fft, fftbins=True)
    for first in range(0, count, BLOCK_FRAMES):
        block = view[first : first + BLOCK_FRAMES]
        if remove_mean:
            block = block - block.mean(axis=1, keepdims=True)
        yield numpy.fft.rfft(block * taper, axis=1)
