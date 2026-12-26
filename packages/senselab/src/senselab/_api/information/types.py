"""The records of what a task or pipeline tells you: `Question`, `Output`, `About` and `PipelineAbout`."""

from pydantic import BaseModel, ConfigDict, Field


class _Record(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Question(_Record):
    """A question about a recording: its `id`, the `question` and what senselab gives towards its `answer`."""

    id: str
    question: str
    answer: str


class Output(_Record):
    """What one output port measures, in plain words.

    `units` and `resolution` say what its numbers are and how finely they are placed in time; `example` shows the
    shape of a value with illustrative numbers. `columns`, per backend, names a `module:ATTRIBUTE` mapping each value
    column to its unit, or to `(group, unit)`, when the backend's columns are declared in code.
    """

    measures: str
    units: str
    resolution: str
    example: str
    columns: dict[str, str] = Field(default_factory=dict)


class About(_Record):
    """What a task tells you: the `questions` it helps answer, its `outputs`, its research `use`, its `limits`.

    `backends` says, per declared backend, when to pick it.
    """

    questions: tuple[str, ...]
    outputs: dict[str, Output]
    use: str
    limits: tuple[str, ...]
    backends: dict[str, str]


class PipelineAbout(_Record):
    """What a packaged pipeline is for: the `questions` it answers, the research `need`, its `outputs` and `example`."""

    questions: tuple[str, ...]
    need: str
    outputs: dict[str, Output]
    example: str
