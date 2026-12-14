"""A sample of `Intervals` that carries value columns."""

import numpy

from senselab_core.kernel.results import Intervals


def valued_intervals(start_ns: numpy.ndarray) -> Intervals:
    """Return intervals at `start_ns`, five ns long, with a power column in dB and a roll-off column in Hz."""
    rows = len(start_ns)
    return Intervals(
        start_ns=start_ns,
        end_ns=start_ns + 5,
        label=numpy.arange(rows),
        clock_id="c",
        time_step_ns=1,
        values=numpy.arange(2.0 * rows).reshape(rows, 2),
        value_names=("power", "rolloff"),
        value_units=("dB", "Hz"),
    )
