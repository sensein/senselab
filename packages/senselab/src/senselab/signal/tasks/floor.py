"""The level an unmeasurable decibel value reads."""

import numpy
from senselab_core.kernel.signals import AUDIO_DTYPE

FLOOR_AMPLITUDE = float(numpy.finfo(AUDIO_DTYPE).eps)
FLOOR_DBFS = float(20.0 * numpy.log10(FLOOR_AMPLITUDE))
"""The level of a `dbfs` sample whose envelope is at or under float32's spacing at full scale (about -138.47 dBFS).

A choice, not a limit of float32: such a sample has no decibel value and reads this level. Mask samples
equal to `numpy.float32(FLOOR_DBFS)` before taking a statistic over a `dbfs` envelope."""
