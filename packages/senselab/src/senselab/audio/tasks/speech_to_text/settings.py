"""The packaged defaults of the backends of `audio.speech_to_text`."""

from importlib import resources
from typing import Annotated, Any

from pydantic import Field
from senselab_core.runtime.config import load_yaml

SETTINGS_FILE = "audio/data/speech_to_text.yaml"
SETTINGS: dict[str, Any] = load_yaml(resources.files("senselab").joinpath(SETTINGS_FILE), "speech_to_text.yaml")

AcceptCutOff = Annotated[
    bool,
    Field(
        description=(
            "Whether to return a transcript that lost text at `max_new_tokens`, which is refused otherwise. The run "
            "records how many windows were cut off, and where. Do not mask private speech from such a transcript."
        ),
    ),
]

LanguageProbability = Annotated[
    float,
    Field(
        ge=0,
        le=1,
        description=(
            "Least probability at which the language detected in 30 s of a recording counts, when the call gives no "
            "`language`. A recording is `und` when none counts, or when they differ."
        ),
    ),
]
