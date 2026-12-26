"""The form the contract input of `labels.overlaps` takes, made of any spans (`input_forms`)."""

from senselab_core.kernel.results import Intervals


def overlapping(spans: Intervals) -> Intervals:
    """Return `spans` with each but the last ending in the middle of the next, which it then overlaps."""
    ends = spans.end_ns.copy()
    ends[:-1] = (spans.start_ns[1:] + spans.end_ns[1:]) // 2
    return Intervals(
        start_ns=spans.start_ns,
        end_ns=ends,
        label=spans.label,
        clock_id=spans.clock_id,
        time_step_ns=spans.time_step_ns,
        value_names=spans.value_names,
        value_units=spans.value_units,
        values=spans.values,
    )
