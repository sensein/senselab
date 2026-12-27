"""The packaged defaults of the conversation tasks, and the params they share."""

from collections.abc import Callable, Mapping
from importlib import resources
from typing import Any

from pydantic import Field, model_validator
from senselab_core.kernel.declare import TaskParams
from senselab_core.runtime.config import load_yaml

from senselab.languages import english_only, language_of
from senselab.text.tasks.conversation.lexicon import LEXICON_FILE, PACKAGED

SETTINGS_FILE = "text/data/conversation.yaml"
SETTINGS: dict[str, Any] = load_yaml(resources.files("senselab").joinpath(SETTINGS_FILE), "conversation.yaml")
DATA_SOURCES = (SETTINGS_FILE, LEXICON_FILE)


class LexiconParams(TaskParams):
    """The `lexicon` param of the conversation tasks that read words."""

    lexicon: dict[str, tuple[str, ...]] = Field(
        default={},
        description=(
            "Word lists that replace the packaged English ones, by name: each a list of words or phrases. A list "
            "left out is the packaged one."
        ),
        examples=[{"fillers_um": ["um", "ehm"]}],
    )

    @model_validator(mode="after")
    def _known_lists(self) -> "LexiconParams":
        unknown = sorted(self.lexicon.keys() - PACKAGED.keys())
        if unknown:
            raise ValueError(f"the lexicon has no list {unknown}; it has {sorted(PACKAGED)}")
        return self


FILLERS = ("fillers_uh", "fillers_um", "fillers_other")
"""The lists of filled pauses."""
CONTENT = ("stopwords", *FILLERS)
"""The lists of the words that are not content words."""


def lexicon_notes(task: str, *reads: str) -> Callable[[Mapping[str, Any], LexiconParams], list[dict[str, Any]]]:
    """Return what gives the notes of an item of `task`, which reads the lists `reads` of the lexicon.

    An item whose transcript names no language is taken for English, which a note says; one in another language is
    refused. Neither when the call's `lexicon` gives each of the lists.
    """

    def notes(inputs: Mapping[str, Any], params: LexiconParams) -> list[dict[str, Any]]:
        packaged = sorted(set(reads) - params.lexicon.keys())
        if not packaged:
            return []
        what = f"the packaged lexicon of {task}"
        return english_only(task, language_of(inputs["transcript"]), what, f"give its lists {packaged} in `lexicon`")

    return notes
