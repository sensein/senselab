"""The packaged defaults of the conversation tasks, and the params they share."""

from importlib import resources
from typing import Any

from pydantic import Field, model_validator
from senselab_core.kernel.declare import TaskParams
from senselab_core.runtime.config import load_yaml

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
