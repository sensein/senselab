"""The lines that say a run took items for English, or used a model whose languages are not known to senselab."""

import logging
from collections import Counter

from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Transcript
from senselab_core.runtime.execution.executor import LanguageNote
from senselab_core.runtime.execution.results import ResultSet

from senselab.languages import ASSUMED, NOT_STATED

logger = logging.getLogger("senselab")

_SAID: set[tuple[str, str]] = set()
"""The tasks whose calls on one input have said it in this process, each with what was said."""


_LINES = {
    ASSUMED: "English was assumed for the results of: %s. The language was not given there, or the speech recognition "
    "could not tell it. If it is another language, give `language=` to the speech recognition or to the step, or "
    "`lexicon` or `normalise` to a step that has it",
    NOT_STATED: "this model's languages are not known to senselab, for the results of: %s. Check on its model card "
    "that it was made for the language of your recordings or texts",
}
"""The line logged for each kind of note, by its `language_from`."""


def _can_be_told(task: str) -> bool:
    """Whether a caller can give `task` a language: it has a param for it, or reads a transcript, which holds one."""
    spec = REGISTRY.spec(task)
    return "language" in spec.params.model_fields or Transcript.__name__ in map(str, spec.inputs.values())


def noted(results: ResultSet, how: str = ASSUMED) -> dict[str, int]:
    """Return how many results of each task a language can be told to have the note `how` on it, by its name."""
    if results.run is None:
        return {}
    found: Counter[str] = Counter()
    nodes = [node for node in results.run.plan.graph.nodes if _can_be_told(node.task)]
    jobs = results.run.jobs().by_node
    for node in nodes:
        events = jobs.get(node.id, {}).values()
        found[node.task] += sum(e.language is not None and e.language.language_from == how for e in events)
    return dict(+found)


def warn_of_run(results: ResultSet) -> None:
    """Log a line when a run took any item for English, and one when it used a model of unknown languages."""
    for how, line in _LINES.items():
        if found := noted(results, how):
            logger.warning(line, ", ".join(f"{count} of {task}" for task, count in sorted(found.items())))


def warn_of_call(task: str, note: LanguageNote | None) -> None:
    """Log what `note` says of a call of `task`, once per task and process: a loop makes many calls."""
    if note is None or note.language_from not in _LINES or (task, note.language_from) in _SAID:
        return
    if _can_be_told(task):
        _SAID.add((task, note.language_from))
        logger.warning(_LINES[note.language_from], f"a call of {task}")
