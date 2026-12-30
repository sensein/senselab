"""What a run notes of its steps beside their outputs: of a model's reply, and of how a language came about."""

from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

from senselab_core.runtime.execution.executor import LanguageNote


@dataclass(frozen=True)
class ReplyNote:
    """What was left out of a model's replies, or changed in them, when one step was run for one recording.

    `changed` maps the name of each such count to its number, and `senselab.describe(task)` says what the names mean.
    `not_described` is how many more counts there are, which the task does not declare: their names are not given, as a
    tool may count by what a model said. `record` is None for a job that ran once for the run;
    `step` is the id of the plan's node and `element` its job. It holds no text of a reply.
    """

    record: str | None
    step: str
    element: tuple[int, ...]
    task: str
    changed: Mapping[str, int]
    not_described: int


@dataclass(frozen=True)
class StepLanguageNote:
    """How the language of one step's item came about, when its call named none.

    `notes` are the `LanguageNote`s of the job: `detected` by a model, `assumed`, or `not-stated` when the model's
    languages are not known. `record` is None for a job that ran once for the run; `step` is the id of the plan's node
    and `element` its job, as `ReplyNote` names them.
    """

    record: str | None
    step: str
    element: tuple[int, ...]
    task: str
    notes: tuple[LanguageNote, ...]


def reply_lines(notes: Sequence[ReplyNote]) -> Iterator[str]:
    """Yield a line for each task of `notes` with a changed reply, and one for each with counts it does not declare."""
    for task in dict.fromkeys(note.task for note in notes):
        of = [note for note in notes if note.task == task]
        changed, unknown = [n for n in of if n.changed], [n for n in of if n.not_described]
        jobs = {(note.step, note.element): note for note in of}.values()
        if changed:
            total = sum((Counter(note.changed) for note in jobs), Counter[str]())
            counts = ", ".join(f"{name} {total[name]}" for name in sorted(total))
            yield f"\n  {task}: part of a model's reply was left out or changed ({counts}) for {_records(changed)}"
        if unknown:
            size = sum(note.not_described for note in jobs)
            yield f"\n  {task}: counts that are not described ({size}) for {_records(unknown)}"


def _records(notes: Sequence[ReplyNote]) -> str:
    """Return how many recordings `notes` are of, and where to see them."""
    records = {note.record for note in notes} - {None}
    size = f"{len(records)} record{'' if len(records) == 1 else 's'}" if records else "the run"
    return f"{size}: see results.reply_notes"
