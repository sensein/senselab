"""Backend `clef` of `text.judge_masking`: the decision model of `text.decide`, asked one question per kind."""

from importlib import resources

from pydantic import Field
from senselab_core.kernel.variations import Variation

from senselab.device_memory import stated_bytes
from senselab.text.tasks.decide.clef import MODEL_ID
from senselab.text.tasks.decide.clef_backend import FLASH_MEMORY_FILE, SETTINGS_FILE, ClefParams
from senselab.text.tasks.judge_masking.clef import WORKER_MODULE
from senselab.text.tasks.judge_masking.settings import SETTINGS_SOURCE, packaged
from senselab.text.tasks.loaded import loaded_backend

MEMORY_FILE = "data/device_memory/decide_clef.yaml"


class JudgeClefParams(ClefParams):
    """Backend params of `clef`: the pieces, the probability that makes a row, and the words for the placeholders."""

    least_probability: float = Field(
        default_factory=lambda: packaged()["clef"]["least_probability"],
        ge=0,
        le=1,
        description="The probability from which a kind is a row of `left`. With 0 every kind of every piece is a row.",
    )
    piece_words: int = Field(
        default_factory=lambda: packaged()["clef"]["piece_words"],
        ge=1,
        description="The most words asked about at once. A piece ends with a sentence where it can.",
    )
    stand_ins: dict[str, str] = Field(
        default_factory=lambda: packaged()["clef"]["stand_ins"],
        description="The words that replace a placeholder before the model reads the text, by what stands in its "
        "brackets.",
        examples=[{"NAME": "somebody", "HOSPITAL": "a hospital"}],
    )
    other_stand_in: str = Field(
        default_factory=lambda: packaged()["clef"]["other_stand_in"],
        min_length=1,
        description="The words that replace any other placeholder.",
    )


@loaded_backend(
    task="text.judge_masking",
    name="clef",
    version="1",
    env="clairic",
    model=MODEL_ID,
    worker=WORKER_MODULE,
    memory_bytes=stated_bytes(resources.files("senselab").joinpath(MEMORY_FILE)),
    data_sources=(MEMORY_FILE, FLASH_MEMORY_FILE, SETTINGS_FILE, SETTINGS_SOURCE),
    params=JudgeClefParams,
    varies=(Variation(on="cuda"),),
    imported=("senselab.text.tasks.decide.clef", "senselab.text.tasks.decide.engine"),
)
class Clef:
    """Clef asked, for each piece of the text, one question per kind: a probability, and no reason."""
