"""The form the contract input of `audio.vocal_affect` takes, made of any spans (`input_forms`)."""

from senselab_core.kernel.results import Intervals

SHORTER = 40  # invariant: the contract's spans end within a second and its shortest recording lasts a fortieth
"""How many times shorter and earlier the spans are made."""


def inside(spans: Intervals) -> Intervals:
    """Return `spans` with every time divided by `SHORTER`, so that they lie inside the contract's recording."""
    return spans.model_copy(update={"start_ns": spans.start_ns // SHORTER, "end_ns": spans.end_ns // SHORTER})
