"""The lines that say a run took items for English, or used a model whose languages are not known to senselab."""

import logging
from collections import Counter
from collections.abc import Iterable

from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Transcript
from senselab_core.runtime.execution.executor import LanguageNote
from senselab_core.runtime.execution.results import ResultSet
from senselab_core.runtime.execution.step_notes import StepLanguageNote

from senselab.languages import ASSUMED, NOT_STATED

logger = logging.getLogger("senselab")

_SAID: set[tuple[str, str]] = set()
"""The tasks whose calls on one input have said it in this process, each with what was said."""

_SAID_STEPS: set[tuple[str, str, str]] = set()
"""The steps that have said it in this process, each with its task and what was said."""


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
        found[node.task] += sum(any(n.language_from == how for n in e.language) for e in events)
    return dict(+found)


def warn_of_run(results: ResultSet) -> None:
    """Log a line when a run took any item for English, and one when it used a model of unknown languages."""
    for how, line in _LINES.items():
        if found := noted(results, how):
            logger.warning(line, ", ".join(f"{count} of {task}" for task, count in sorted(found.items())))


def warn_of_call(task: str, notes: Iterable[LanguageNote]) -> None:
    """Log what each of `notes` says of a call of `task`, once per task and process: a loop makes many calls."""
    for how in (n.language_from for n in notes):
        if how in _LINES and (task, how) not in _SAID and _can_be_told(task):
            _SAID.add((task, how))
            logger.warning(_LINES[how], f"a call of {task}")


def warn_of_steps(notes: Iterable[StepLanguageNote]) -> None:
    """Log what each of `notes` says of its step, once per step and process: a loop makes many calls."""
    for note in notes:
        for how in dict.fromkeys(n.language_from for n in note.notes):
            if how in _LINES and (note.step, note.task, how) not in _SAID_STEPS and _can_be_told(note.task):
                _SAID_STEPS.add((note.step, note.task, how))
                logger.warning(_LINES[how], f"step {note.step!r} of {note.task}")
