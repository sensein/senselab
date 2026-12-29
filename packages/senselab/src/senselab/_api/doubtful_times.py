"""The one line that says a recognizer gave segments times that cannot be right."""

import logging

from senselab_core.runtime.call import Result
from senselab_core.runtime.execution.run import Run

from senselab.audio.tasks.segment_times import DOUBTFUL
from senselab.unread import count_in, noted

logger = logging.getLogger("senselab")

TASK = "audio.speech_to_text"


def warn_of_run(run: Run) -> None:
    """Log one line when the times of any transcript of a run cannot be right.

    Raises:
        FileNotFoundError, OSError, ValueError, LookupError: as `senselab.unread.noted`.
    """
    _warn(sum(number for _, _, number in noted(run, TASK, DOUBTFUL)))


def warn_of_call(task: str, result: Result) -> None:
    """Log the same for a call; one whose record cannot be read says so, as its result stands."""
    if task != TASK:
        return
    from senselab_core.runtime.execution.portable import read_context, reading_store  # noqa: PLC0415 - needs pydra

    try:
        _warn(count_in(read_context(reading_store(result.store), result.entry), DOUBTFUL))
    except (OSError, ValueError, LookupError) as err:
        logger.warning("the places whose times cannot be right were not counted: %s", err)


def _warn(places: int) -> None:
    if places:
        logger.warning(
            "%s gave times that cannot be right, at %d %s: a segment too short for its text or before the one before "
            "it, or speech in no segment. Check these recordings by ear; to mask names in them, set "
            "`mask_doubtful_times` of audio.redact",
            TASK,
            places,
            "place" if places == 1 else "places",
        )
