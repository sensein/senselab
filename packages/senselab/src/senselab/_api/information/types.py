"""The records of what a task or pipeline tells you: `Question`, `Output`, `About` and `PipelineAbout`."""

from importlib import resources

from pydantic import BaseModel, ConfigDict, Field
from senselab_core.runtime.config import load_yaml

CODE_EXAMPLES: dict[str, str] = load_yaml(
    resources.files("senselab._api.information").joinpath("examples.yaml"), "examples.yaml"
)
"""The multi-line code examples of `examples.yaml`, beside this module."""

GLIMMER_POLICY = (
    "Muse Glimmer comes with a use policy besides its license: read the model's entry in the catalogue first."
)
"""The limit that a backend running Muse Glimmer states."""


class _Record(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Question(_Record):
    """A question about a recording: its `id`, the `question`, what senselab gives towards its `answer`, and a `note`.

    The `note` is shown under the question's example.
    """

    id: str
    question: str
    answer: str
    note: str = ""


class Output(_Record):
    """What one output port measures, in plain words.

    `units` and `resolution` say what its numbers are and how finely they are placed in time. `columns`, per backend,
    names a `module:ATTRIBUTE` giving each value column its unit, or `(group, unit)`, as a mapping or pairs, when the
    backend's columns are declared in code.
    """

    measures: str
    units: str
    resolution: str
    columns: dict[str, str] = Field(default_factory=dict)

    @property
    def text(self) -> str:
        """The output in one paragraph: what it measures, its units and its resolution."""
        return f"{self.measures} Units: {self.units} Resolution: {self.resolution}"


class About(_Record):
    """What a task tells you: the `questions` it helps answer, its ports, its research `use`, its `limits`.

    `inputs` says what each input port is, and `outputs` what each output port measures. `backends` says, per declared
    backend, when to pick it. `example` is the task page's Python example where one call of the function on a file
    cannot run; empty means the generated one.
    """

    questions: tuple[str, ...]
    inputs: dict[str, str]
    outputs: dict[str, Output]
    use: str
    limits: tuple[str, ...]
    backends: dict[str, str]
    example: str = ""


class PipelineAbout(_Record):
    """What a packaged pipeline is for: its `questions`, the research `need`, its `steps`, `outputs` and `limits`."""

    questions: tuple[str, ...]
    need: str
    steps: str
    outputs: dict[str, Output]
    limits: tuple[str, ...] = ()
