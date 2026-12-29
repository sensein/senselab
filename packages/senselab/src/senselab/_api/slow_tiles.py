"""The one line that says `video.track` had too few boxes a second to tell people apart well."""

import logging

from senselab_core.runtime.call import Result
from senselab_core.runtime.execution.run import Run

from senselab.unread import count_in, noted
from senselab.video.tasks.track import SLOW_TILES

logger = logging.getLogger("senselab")

TASK = "video.track"


def warn_of_run(run: Run) -> None:
    """Log one line when a run followed boxes in tiles that had few a second.

    Raises:
        FileNotFoundError, OSError, ValueError, LookupError: as `senselab.unread.noted`.
    """
    _warn(sum(number for _, _, number in noted(run, TASK, SLOW_TILES)))


def warn_of_call(task: str, result: Result) -> None:
    """Log the same for a call; one whose record cannot be read says so, as its result stands."""
    if task != TASK:
        return
    from senselab_core.runtime.execution.portable import read_context, reading_store  # noqa: PLC0415 - needs pydra

    try:
        _warn(count_in(read_context(reading_store(result.store), result.entry), SLOW_TILES))
    except (OSError, ValueError, LookupError) as err:
        logger.warning("the tiles with few boxes a second were not counted: %s", err)


def _warn(tiles: int) -> None:
    if tiles:
        logger.warning(
            "%d %s too few boxes a second for %s to tell people apart well: a track goes over to someone else more "
            "often there; set the `fps` of the tool that found the boxes to 10 or more",
            tiles,
            "tile had" if tiles == 1 else "tiles had",
            TASK,
        )
