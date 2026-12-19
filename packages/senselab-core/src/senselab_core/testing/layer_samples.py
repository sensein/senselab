"""Samples of `LayerEmbeddings`, for the value contracts."""

from collections.abc import Callable

import numpy

from senselab_core.kernel.results import LayerEmbeddings

Register = Callable[..., None]

STEP_NS = 5
"""The frame step of the samples, in ns."""


def register_layer_samples(register: Register) -> None:
    """Register samples of `LayerEmbeddings` with `register` (`values.register_samples`)."""
    starts = numpy.array([0, 10, 20])

    def sample(states: numpy.ndarray, layers: tuple[int, ...], step: int) -> LayerEmbeddings:
        return LayerEmbeddings(
            states=states,
            layers=layers,
            start_ns=starts,
            end_ns=starts + STEP_NS,
            clock_id="c",
            time_step_ns=step,
            space="s",
        )

    register(
        LayerEmbeddings,
        lambda: [
            sample(numpy.arange(12, dtype=numpy.float32).reshape(2, 3, 2), (0, 12), STEP_NS),
            sample(numpy.ones((1, 3, 1)), (4,), 1),
        ],
        invalid_updates=[
            {"states": numpy.ones((3, 2))},
            {"states": numpy.full((2, 3, 2), numpy.nan)},
            {"layers": (1, 2, 3)},
            {"layers": (3, 3)},
            {"end_ns": starts - 1},
            {"time_step_ns": 0},
        ],
    )
