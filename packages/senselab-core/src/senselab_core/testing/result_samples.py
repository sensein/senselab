"""Samples of `LayerEmbeddings` and `RecognizerAgreement`, for the value contracts."""

from collections.abc import Callable

import numpy

from senselab_core.kernel.absent import Absent
from senselab_core.kernel.results import Intervals, LayerEmbeddings, RecognizerAgreement

Register = Callable[..., None]

STEP_NS = 5
"""The frame step of the samples, in ns."""


def register_result_samples(register: Register) -> None:
    """Register the samples of this module's types with `register` (`values.register_samples`)."""
    _register_layers(register)
    _register_agreement(register)


def _register_layers(register: Register) -> None:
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


def _register_agreement(register: Register) -> None:
    def sample(value: float, cause: str) -> RecognizerAgreement:
        measures = Intervals(
            start_ns=numpy.array([0]),
            end_ns=numpy.array([10]),
            label=numpy.array(["a"]),
            clock_id="c",
            time_step_ns=10,
            value_names=("d",),
            value_units=("ratio",),
            values=numpy.array([[value]]),
        )
        return RecognizerAgreement(measures=measures, estimate=Absent(cause_class="content", cause=cause))

    register(
        RecognizerAgreement,
        lambda: [sample(0.2, "no-verified-producer"), sample(0.4, "unfitted")],
        invalid_updates=[{"estimate": None}, {"measures": None}, {"format": "recognizer-agreement@2.0"}],
    )
