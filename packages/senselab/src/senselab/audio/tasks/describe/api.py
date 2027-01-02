"""The task `audio.describe` and its packaged settings (`audio/data/describe.yaml`)."""

from functools import cache
from importlib import resources

from pydantic import Field
from senselab_core.kernel.declare import DeclaredParams, TaskParams, task
from senselab_core.kernel.signals import Audio, PlainText
from senselab_core.runtime.config import load_yaml

SETTINGS_SOURCE = "audio/data/describe.yaml"
"""The packaged settings' path under `senselab`, as a declaration's `data_sources` names it."""


class DescribeSettings(DeclaredParams):
    """The packaged defaults of the task's params."""

    prompt: str = Field(min_length=1)
    max_new_tokens: int = Field(ge=1)


@cache
def packaged_settings() -> DescribeSettings:
    """Return the packaged settings.

    Raises:
        ValueError: if the file is not a `describe-settings@1.0` document of this shape.
    """
    raw = load_yaml(resources.files("senselab").joinpath(SETTINGS_SOURCE), SETTINGS_SOURCE)
    if raw.get("format") != "describe-settings@1.0":
        raise ValueError(f"{SETTINGS_SOURCE} is not describe-settings@1.0: {raw.get('format')!r}")
    return DescribeSettings.model_validate({k: v for k, v in raw.items() if k != "format"})


class DescribeParams(TaskParams):
    """Params of `audio.describe`: the prompt asked about the recording, and the most tokens of a reply."""

    prompt: str = Field(
        default_factory=lambda: packaged_settings().prompt,
        min_length=1,
        pattern=r"\S",
        description="The question or instruction sent with the recording; the packaged caption prompt by default.",
    )
    max_new_tokens: int = Field(
        default_factory=lambda: packaged_settings().max_new_tokens,
        ge=1,
        description="The most tokens a reply may take; a reply cut off there is absent (`cut-off`), "
        "never a short answer.",
    )


@task(
    name="audio.describe",
    version="1",
    kind="transform",
    data_sources=(SETTINGS_SOURCE,),
    reply_changes={
        "cut_off": "replies that ended at `max_new_tokens`",
    },
)
class Describe:
    """Describe a recording in words: answer `prompt` about it, as a text in `description`.

    A language model writes the text. It may be wrong or invented. It is not a transcript and not a clinical
    statement, and senselab has not evaluated it.

    The item is mono 16 kHz audio, which the backend declares: convert other recordings first with
    `signal.channels` and `signal.resample`. A recording longer than 600 s, is refused: cut a
    long one first, for example with `signal.windows`. Silence is not refused, and the model may describe sounds
    that are not there. Sampling is off, so the reply is greedy. `max_new_tokens` is the most tokens a reply may
    take; a reply cut off there is `Absent` (`cut-off`) in `description`, counted in `results.reply_notes`, and
    never returned as a short answer. An empty reply is a fault.

    The default model, Qwen3-Omni (`vllm`), is Apache-2.0, needs no sign-up, and needs a large NVIDIA GPU.
    `nvidia/audio-flamingo-3-hf` (`audio-flamingo-3`) is for non-commercial research only; a run is refused until
    you allow it.
    """

    inputs = {"audio": Audio}
    outputs = {"description": PlainText}
    Params = DescribeParams
