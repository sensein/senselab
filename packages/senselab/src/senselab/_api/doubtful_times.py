"""The one line that says a recognizer gave segments times that cannot be right."""

import logging
from collections.abc import Sequence

from senselab_core.runtime.call import Result
from senselab_core.runtime.execution.results import ResultSet
from senselab_core.runtime.execution.run import Run

from senselab.doubtful import TASK, DoubtfulTime, doubtful_times

logger = logging.getLogger("senselab")

NAMED = 5
"""How many recordings the line names; `doubtful_times` has them all."""


def warn_of_run(results: ResultSet) -> None:
    """Log one line that names the recordings of a run with a transcript whose times cannot be right.

    Raises:
        FileNotFoundError, OSError, ValueError, LookupError: as `doubtful_times`.
    """
    if results.run is not None and (found := doubtful_times(results)):
        _warn(recordings(found), "results", masked=_masks_more(results.run))


def warn_of_call(task: str, result: Result) -> None:
    """Log the same for a call; one whose record cannot be read says so, as its result stands."""
    if task != TASK:
        return
    try:
        if doubtful_times(result):
            _warn("this recording", "result", masked=False)
    except (OSError, ValueError, LookupError) as err:
        logger.warning("the places whose times cannot be right were not found: %s", err)


def recordings(found: Sequence[DoubtfulTime]) -> str:
    """Return how many recordings `found` is of, and the first of them by name."""
    return named([f"step {d.step}" if d.record is None else d.record for d in found])


def named(recordings: Sequence[str]) -> str:
    """Return how many recordings there are in `recordings`, each counted once, and the first of them."""
    names = list(dict.fromkeys(recordings))
    more = [f"and {len(names) - NAMED} more"] if len(names) > NAMED else []
    return f"{len(names)} recording{'s' if len(names) > 1 else ''}: {', '.join([*names[:NAMED], *more])}"


def _masks_more(run: Run) -> bool:
    """Return whether every `audio.redact` of the run, of which there is one, has `mask_doubtful_times` on."""
    masks = [n.params.get("mask_doubtful_times", False) for n in run.plan.graph.nodes if n.task == "audio.redact"]
    return bool(masks) and all(masks)


def _warn(where: str, given: str, *, masked: bool) -> None:
    logger.warning(
        "%s gave times that cannot be right in %s. A segment is too short for its text or out of order with the one "
        "beside it, or speech is in no segment. senselab.doubtful.doubtful_times(%s) says where: check there by ear%s",
        TASK,
        where,
        given,
        "" if masked else "; to mask names there, set `mask_doubtful_times` of audio.redact",
    )
