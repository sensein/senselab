"""The one line that says a run took recordings for English because their language is not known."""

import logging
from collections import Counter

from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Transcript
from senselab_core.runtime.execution.executor import LanguageNote
from senselab_core.runtime.execution.results import ResultSet

from senselab.languages import ASSUMED

logger = logging.getLogger("senselab")

_SAID: set[str] = set()
"""The tasks whose calls on one input have said it in this process."""


def _can_be_told(task: str) -> bool:
    """Whether a caller can give `task` a language: it has a param for it, or reads a transcript, which holds one."""
    spec = REGISTRY.spec(task)
    return "language" in spec.params.model_fields or Transcript.__name__ in map(str, spec.inputs.values())


def assumed(results: ResultSet) -> dict[str, int]:
    """Return how many results of each task of a run took a language that could be given for English, by its name."""
    if results.run is None:
        return {}
    found: Counter[str] = Counter()
    nodes = [node for node in results.run.plan.graph.nodes if _can_be_told(node.task)]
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
    if note is not None and note.language_from == ASSUMED and task not in _SAID and _can_be_told(task):
        _SAID.add(task)
        _warn(f"a call of {task}")


def _warn(what: str) -> None:
    logger.warning(
        "English was assumed for the results of: %s. The language was not given there, or the speech recognition could "
        "not tell it. If it is another language, give `language=` to the speech "
        "recognition or alignment, or `lexicon` or `normalise` to a step that has it",
        what,
    )
