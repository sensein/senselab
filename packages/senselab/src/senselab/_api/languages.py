"""The one line that says a run took recordings for English because nobody named their language."""

import logging
from collections import Counter

from senselab_core.runtime.execution.executor import LanguageNote
from senselab_core.runtime.execution.results import ResultSet

from senselab.languages import ASSUMED

logger = logging.getLogger("senselab")

_SAID: set[str] = set()
"""The tasks whose calls on one input have said it in this process."""


def assumed(results: ResultSet) -> dict[str, int]:
    """Return how many results of each task of a run were made with English assumed, by the task's name."""
    if results.run is None:
        return {}
    found: Counter[str] = Counter()
    nodes = results.run.plan.graph.nodes
    jobs = results.run.jobs().by_node
    for node in nodes:
        events = jobs.get(node.id, {}).values()
        found[node.task] += sum(e.language is not None and e.language.language_from == ASSUMED for e in events)
    return dict(+found)


def warn_of_run(results: ResultSet) -> None:
    """Log one line when a run took any item for English."""
    if found := assumed(results):
        _warn(", ".join(f"{count} of {task}" for task, count in sorted(found.items())))


def warn_of_call(task: str, note: LanguageNote | None) -> None:
    """Log that a call of `task` took its input for English, once per task and process: a loop makes many calls."""
    if note is not None and note.language_from == ASSUMED and task not in _SAID:
        _SAID.add(task)
        _warn(f"a call of {task}")


def _warn(what: str) -> None:
    logger.warning(
        "no language was given, so English was assumed for the results of: %s. If it is another language, give "
        "`language=` to the speech recognition or alignment, or `lexicon` or `normalise` to a step that has it",
        what,
    )
