"""The one line that says `audio.speaker_roles` heard a voice where a recording has no sound."""

import logging
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from senselab_core.runtime.call import Result
from senselab_core.runtime.execution.run import Run

from senselab.audio.tasks.speaker_roles.windows import VOICE_WITHOUT_SOUND
from senselab.unread import contexts, record_of

logger = logging.getLogger("senselab")

TASK = "audio.speaker_roles"
NAMED = 5
"""How many places the line names."""
Place = tuple[str, int, int]
"""The recording, and the start and end in ns, of a stretch without sound in which a voice was heard."""


def warn_of_run(run: Run) -> None:
    """Log one line that names where a run heard a voice without sound.

    Raises:
        FileNotFoundError, OSError, ValueError, LookupError: a stored result is gone or cannot be read.
    """
    _warn(
        [
            place
            for step, element, context in contexts(run, TASK)
            for place in _places(record_of(run, step, element) or f"step {step}", context)
        ]
    )


def warn_of_call(task: str, result: Result) -> None:
    """Log the same for a call; one whose record cannot be read says so, as its result stands."""
    if task != TASK:
        return
    from senselab_core.runtime.execution.portable import read_context, reading_store  # noqa: PLC0415 - needs pydra

    try:
        _warn(list(_places("this recording", read_context(reading_store(result.store), result.entry))))
    except (OSError, ValueError, LookupError) as err:
        logger.warning("voices heard in parts without sound were not looked for: %s", err)


def named(places: Sequence[Place]) -> str:
    """Return the first of `places` in words, times in seconds, and how many more there are."""
    said = [f"{who}: {start / 1e9:.1f} to {end / 1e9:.1f} s" for who, start, end in places[:NAMED]]
    return "; ".join([*said, *([f"and {len(places) - NAMED} more"] if len(places) > NAMED else [])])


def _places(who: str, context: Mapping[str, Any]) -> Iterator[Place]:
    from senselab_core.runtime.execution.portable import recorded_validations  # noqa: PLC0415 - needs pydra

    for note in recorded_validations(context):
        for start, end in note.get("spans_ns", {}).get(VOICE_WITHOUT_SOUND, []):
            yield who, int(start), int(end)


def _warn(places: Sequence[Place]) -> None:
    if places:
        logger.warning(
            "%s heard a voice where the samples are all 0, as in a muted part, so nobody speaks there: leave these "
            "times out. %s",
            TASK,
            named(places),
        )
