"""The forms the turn-taking tasks take their inputs in, each made of any value of the port's type (`input_forms`)."""

import numpy
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio, ChannelInfo
from senselab_worker.units import NS_PER_S

from senselab.audio.tasks.turn_taking.maai import BACKCHANNEL_MEASURE, FRAME_NS, VAP_MEASURES
from senselab.signal.tasks import series

SPEAKERS = ("spk0", "spk1")
MS = NS_PER_S // 1000


def two_speakers(audio: Audio) -> Audio:
    """Return the first channel of `audio` and the same in reverse as the channels of two speakers."""
    samples = series.samples_of(audio)[0]
    channels = tuple(ChannelInfo(name=s, type="audio", units="FS") for s in SPEAKERS)
    pair: Audio = series.like_series(audio, channels, audio.sampling_rate, numpy.stack([samples, samples[::-1]]))
    return pair


def projection(turns: Intervals) -> Intervals:
    """Return the frames of a projection to the end of two `turns`, the first speaker projected in the first turn."""
    ends = numpy.arange(FRAME_NS, int(turns.end_ns.max()) + 1, FRAME_NS)
    first = numpy.where(ends <= turns.end_ns[0], 0.9, 0.1)
    names = tuple(f"{m}.{s}" for m in (*VAP_MEASURES, BACKCHANNEL_MEASURE) for s in turns.label.tolist())
    return Intervals(
        start_ns=ends - FRAME_NS,
        end_ns=ends,
        label=numpy.arange(ends.size),
        clock_id=turns.clock_id,
        time_step_ns=FRAME_NS,
        value_names=names,
        value_units=("1",) * len(names),
        values=numpy.tile(numpy.column_stack([first, 1 - first]), len(names) // turns.label.size),
    )


def units(turns: Intervals) -> Intervals:
    """Return interpausal units of two `turns` with a 300 ms pause set by the first's end, and 60 ms by the other."""
    end = int(turns.end_ns[1])
    pause = end // 10 + int(turns.end_ns[0]) // 2
    return Intervals(
        start_ns=numpy.array([0, 20 * MS, pause + 300 * MS]),
        end_ns=numpy.array([pause, 80 * MS, end]),
        label=turns.label[[0, 1, 1]],
        clock_id=turns.clock_id,
        time_step_ns=turns.time_step_ns,
    )
