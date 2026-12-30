"""The places where a recognizer gave segments times that cannot be right."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from senselab_core.runtime.call import Result
from senselab_core.runtime.execution.results import ResultSet

from senselab.audio.tasks.segment_times import DOUBTFUL
from senselab.unread import contexts, record_of

__all__ = ["DoubtfulTime", "doubtful_times"]

TASK = "audio.speech_to_text"


@dataclass(frozen=True)
class DoubtfulTime:
    """A place in a recording where a time cannot be right, in ns from the start of the recording.

    `kind` is `crowded_segments` for a segment too short for its text, `unordered_segments` for one of two neighbors
    that are out of order, and `speech_outside_segments` for speech that is in no segment. `step` is the id of the
    plan's node that transcribed it, and `record` its record; both are None for a call, and `record` for a step over
    several.
    """

    step: str | None
    record: str | None
    kind: str
    start_ns: int
    end_ns: int


def doubtful_times(results: ResultSet | Result) -> list[DoubtfulTime]:
    """Return where the times of the transcripts of a run, or of a call of `audio.speech_to_text`, cannot be right.

    They were found when the transcript was made, and the stored result keeps them: an earlier run is read by
    `senselab.resume`. A backend that does not check its times has none, which does not say that they are right.

    Raises:
        ValueError: `results` is a set of results but not a run's.
        FileNotFoundError: a transcript is no longer in the run's store.
        OSError, ValueError, LookupError: a stored result cannot be read.
    """
    if not isinstance(results, ResultSet):
        from senselab_core.runtime.execution.portable import read_context, reading_store  # noqa: PLC0415 - needs pydra

        return _places(None, None, read_context(reading_store(results.store), results.entry))
    if results.run is None:
        raise ValueError("these results are not of a run: give what senselab.run or senselab.resume returned")
    run = results.run
    return [
        place
        for step, element, context in contexts(run, TASK)
        for place in _places(step, record_of(run, step, element), context)
    ]


def _places(step: str | None, record: str | None, context: Mapping[str, Any]) -> list[DoubtfulTime]:
    from senselab_core.runtime.execution.portable import recorded_validations  # noqa: PLC0415 - needs pydra

    return [
        DoubtfulTime(step, record, str(kind), int(start), int(end))
        for note in recorded_validations(context)
        if DOUBTFUL in note["counts"]
        for kind, spans in note["spans_ns"].items()
        for start, end in spans
    ]
