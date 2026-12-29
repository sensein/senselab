"""`audio.unwritten_speech`: where someone speaks and a transcript has no word, and where several people speak at once.

The backend `numpy` and its worker (`load`, `handle`) are this module.
"""

from collections.abc import Iterator, Mapping
from typing import Any

import numpy
from pydantic import Field
from senselab_core.kernel.declare import InputsAgree, TaskParams, task
from senselab_core.kernel.results import Intervals, Transcript
from senselab_worker.units import NS_PER_S

from senselab.signal.tasks import series
from senselab.signal.tasks.spans import Normal, meet, merged, minus

WORKER_MODULE = "senselab.audio.tasks.unwritten_speech"
UNRECOGNIZED = "UNRECOGNIZED_SPEECH"
"""The label of speech for which the transcript has no word."""
OVERLAPPED = "OVERLAPPED_SPEECH"
"""The label of speech of two or more people at once."""


class UnwrittenSpeechParams(TaskParams):
    """Params of `audio.unwritten_speech`: how far from a word speech still counts as written."""

    margin_s: float = Field(
        ge=0,
        allow_inf_nan=False,
        description="Seconds before and after each word in which speech counts as written, as the times of words are "
        "not exact.",
        examples=[0.3],
        json_schema_extra={"contract_probe": 0.3},
    )


@task(
    name="audio.unwritten_speech",
    version="1",
    kind="transform",
    constraints=(InputsAgree(ports=("turns", "transcript"), property="clock_id"),),
)
class UnwrittenSpeech:
    """List where someone speaks and the transcript has no word, and where two or more people speak at once.

    `turns` says who speaks when, labeled by speaker, as `audio.diarize` gives it. A row labeled `UNRECOGNIZED_SPEECH`
    is a stretch of the turns farther than `margin_s` from every word. A word without a time counts from the end of the
    timed word before it to the start of the one after it, or to the edge of its segment, and as nowhere when these
    have no time; a segment without words counts whole. A row labeled `OVERLAPPED_SPEECH` is a stretch in which turns
    of two or more speakers overlap, whether or not a word is written there: a transcript of one line of words may lack
    those of the others. The rows are ordered by their start, and rows of the two kinds may overlap. `duration_s` is
    how long each lasts.
    """

    inputs = {"turns": Intervals, "transcript": Transcript}
    outputs = {"unwritten": Intervals}
    Params = UnwrittenSpeechParams


@series.host_backend("audio.unwritten_speech", WORKER_MODULE, requirements=("numpy",))
class Numpy:
    """The comparison of turns and words in numpy."""


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _written(transcript: Transcript) -> Iterator[tuple[int, int]]:
    """Yield the start and end of each word, or of what is known of it, in ns."""
    for segment in transcript.segments:
        first, last = (segment.span.start_ns, segment.span.end_ns) if segment.span is not None else (None, None)
        if not segment.children and first is not None and last is not None:
            yield first, last
        spans = [word.span for word in segment.children]
        for k, span in enumerate(spans):
            if span is not None:
                yield span.start_ns, span.end_ns
                continue
            start = next((s.end_ns for s in reversed(spans[:k]) if s is not None), first)
            end = next((s.start_ns for s in spans[k + 1 :] if s is not None), last)
            if start is not None and end is not None and start < end:
                yield start, end


def _normal(starts: numpy.ndarray, ends: numpy.ndarray) -> Normal:
    full = ends > starts
    return merged(starts[full], ends[full], numpy.zeros(int(full.sum()), dtype=numpy.int8), 0)


def _union(a: Normal, b: Normal) -> Normal:
    return _normal(numpy.concatenate((a[0], b[0])), numpy.concatenate((a[1], b[1])))


def _work(inputs: Mapping[str, Any], params: UnwrittenSpeechParams) -> dict[str, Any]:
    turns, transcript = series.series_of(inputs["turns"]), series.series_of(inputs["transcript"])
    margin = series.seconds_ns(params.margin_s)
    written = numpy.array(list(_written(transcript)), dtype=numpy.int64).reshape(-1, 2)
    nothing = numpy.zeros(0, dtype=numpy.int64)
    voice, several = _normal(nothing, nothing), _normal(nothing, nothing)
    for who in numpy.unique(turns.label):
        one = _normal(turns.start_ns[turns.label == who], turns.end_ns[turns.label == who])
        several = _union(several, meet(one, voice))
        voice = _union(voice, one)
    gaps = minus(voice, _normal(written[:, 0] - margin, written[:, 1] + margin))
    starts, ends = (numpy.concatenate((gaps[k], several[k])) for k in (0, 1))
    labels = numpy.array([UNRECOGNIZED] * len(gaps[0]) + [OVERLAPPED] * len(several[0]), dtype=str)
    order = numpy.lexsort((ends, starts))
    unwritten = Intervals(
        start_ns=starts[order],
        end_ns=ends[order],
        label=labels[order],
        value_names=("duration_s",),
        value_units=("s",),
        values=((ends - starts)[order] / NS_PER_S)[:, None],
        clock_id=turns.clock_id,
        time_step_ns=max(turns.time_step_ns, transcript.time_step_ns or 0),
    )
    return {"unwritten": unwritten}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"unwritten": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, UnwrittenSpeechParams, _work)
