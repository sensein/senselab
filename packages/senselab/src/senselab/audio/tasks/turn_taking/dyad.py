"""`audio.separate_dyad`: a mix as one channel per speaker, each the mix under a mask of the speaker's turns.

The backend `numpy` and its worker (`load`, `handle`) are this module; `turn_gain` is the mask on samples.
"""

from collections.abc import Mapping
from fractions import Fraction
from typing import Any

import numpy
from pydantic import Field, field_validator
from senselab_core.kernel.declare import InputsAgree, TaskParams, task
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio
from senselab_worker.faults import ContentFault
from senselab_worker.units import NS_PER_S

from senselab.audio.tasks.turn_taking.settings import SETTINGS, SETTINGS_FILE
from senselab.signal.tasks import series

WORKER_MODULE = "senselab.audio.tasks.turn_taking.dyad"
DYAD = 2  # invariant: a dyad is two speakers


class SeparateDyadParams(TaskParams):
    """Params of `audio.separate_dyad`: the two `speakers` and the `ramp_s` of each mask's edges."""

    speakers: tuple[str, ...] | None = Field(
        default=None,
        description="The labels of the two speakers, in channel order; None takes the two with the most speech, the "
        "first to speak first.",
        examples=[["SPEAKER_00", "SPEAKER_01"]],
    )
    ramp_s: float = Field(
        default=SETTINGS["mask_ramp_s"],
        ge=0,
        allow_inf_nan=False,
        description="Seconds over which a mask rises before a turn and falls after it.",
        examples=[0.05],
    )

    @field_validator("speakers")
    @classmethod
    def _a_pair(cls, value: tuple[str, ...] | None) -> tuple[str, ...] | None:
        if value is not None and (len(value) != DYAD or len(set(value)) != DYAD):
            raise ValueError(f"speakers are two distinct labels, got {list(value)}")
        return value


@task(
    name="audio.separate_dyad",
    version="1",
    kind="transform",
    constraints=(InputsAgree(ports=("audio", "turns"), property="clock_id"),),
    data_sources=(SETTINGS_FILE,),
)
class SeparateDyad:
    """Give each of two speakers a channel of a one-channel recording: the mix inside their turns, silence outside.

    `turns` are labelled by speaker, as `audio.diarize` gives them. A channel is named by its speaker's label and is
    the mix times a gain of 1 inside the speaker's turns, with a raised-cosine ramp of `ramp_s` outside each edge.
    Overlapped speech is in both channels: nothing is separated inside a turn. The result keeps the recording's rate,
    length and clock.
    """

    inputs = {"audio": Audio, "turns": Intervals}
    outputs = {"audio": Audio}
    Params = SeparateDyadParams


@series.host_backend("audio.separate_dyad", WORKER_MODULE, requirements=("numpy",), data_sources=(SETTINGS_FILE,))
class Numpy:
    """The masks in numpy."""


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def choose_speakers(turns: Intervals, speakers: tuple[str, ...] | None) -> tuple[str, ...]:
    """Return `speakers`, or the two labels of `turns` with the most speech in order of their first turn.

    Raises:
        ContentFault: a given speaker has no turn, or the turns have fewer than two speakers.
    """
    labels = turns.label.astype(str)
    found, of = numpy.unique(labels, return_inverse=True)
    if speakers is not None:
        missing = sorted(set(speakers) - set(found.tolist()))
        if missing:
            raise ContentFault(f"speakers {missing} have no turn; the turns are of {found.tolist()}")
        return speakers
    if found.size < DYAD:
        raise ContentFault(f"a dyad needs two speakers, the turns have {found.tolist()}")
    speech = numpy.zeros(found.size, dtype=numpy.int64)
    numpy.add.at(speech, of, turns.end_ns - turns.start_ns)
    first = numpy.full(found.size, numpy.iinfo(numpy.int64).max)
    numpy.minimum.at(first, of, turns.start_ns)
    most = numpy.lexsort((first, -speech))[:DYAD]
    return tuple(found[most[numpy.argsort(first[most], kind="stable")]].tolist())


def turn_gain(starts: numpy.ndarray, stops: numpy.ndarray, frames: int, ramp: int) -> numpy.ndarray:
    """Return the float32 gain of `frames` samples: 1 in each `[starts[i], stops[i])`, ramps of `ramp` samples outside.

    Where ramps meet, a sample takes the larger gain. A turn outside `[0, frames)` adds nothing.
    """
    gain = numpy.zeros(frames, dtype=numpy.float32)
    rise = (0.5 - 0.5 * numpy.cos(numpy.pi * numpy.arange(1, ramp + 1) / (ramp + 1))).astype(numpy.float32)
    for first, stop in zip(numpy.maximum(starts, 0).tolist(), numpy.minimum(stops, frames).tolist(), strict=True):
        if first >= stop:
            continue
        gain[first:stop] = 1.0
        before = gain[max(0, first - ramp) : first]
        numpy.maximum(before, rise[ramp - before.size :], out=before)
        after = gain[stop : stop + ramp]
        numpy.maximum(after, rise[::-1][: after.size], out=after)
    return gain


def _frames_at(times_ns: numpy.ndarray, rate: float) -> numpy.ndarray:
    """Return the sample nearest to each of `times_ns` at `rate` Hz."""
    per_ns = Fraction(rate) / NS_PER_S
    return numpy.array([round(t * per_ns) for t in times_ns.tolist()], dtype=numpy.int64)


def _work(inputs: Mapping[str, Any], params: SeparateDyadParams) -> dict[str, Any]:
    audio, turns = (series.series_of(inputs[port]) for port in ("audio", "turns"))
    mix = series.samples_of(audio)
    if mix.shape[0] != 1:
        raise ContentFault(f"a mix has one channel, got {mix.shape[0]}; make one with signal.channels")
    speakers = choose_speakers(turns, params.speakers)
    rate, labels = audio.sampling_rate, turns.label.astype(str)
    starts, stops = _frames_at(turns.start_ns, rate), _frames_at(turns.end_ns, rate)
    ramp = round(series.samples_in(params.ramp_s, rate))
    gains = [turn_gain(starts[labels == s], stops[labels == s], mix.shape[1], ramp) for s in speakers]
    channels = tuple(audio.channels[0].model_copy(update={"name": s}) for s in speakers)
    return {"audio": series.like_series(audio, channels, rate, mix.astype(numpy.float32) * numpy.stack(gains))}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"audio": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, SeparateDyadParams, _work)
