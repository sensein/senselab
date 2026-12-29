"""Backend `glimmer` of `video.localize_events`: vLLM's engine over Muse Glimmer in the isolated `vllm-glimmer` env."""

from functools import cache
from importlib import resources
from typing import Literal, Self

from pydantic import Field, model_validator
from senselab_core.kernel.declare import DeclaredParams, Env, backend
from senselab_core.kernel.variations import Variation

from senselab.device_memory import stated_bytes
from senselab.multimodal.backend import FRAME_NOTES, FRAMES, VLLM_ENGINE, WINDOWING, worker_sources
from senselab.multimodal.vllm_settings import LAUNCH_VARIABLES, EngineParams, EngineSettings, engine_settings
from senselab.video.tasks.localize_events.api import SETTINGS_SOURCE as TASK_SOURCE
from senselab.video.tasks.localize_events.api import packaged_settings
from senselab.video.tasks.localize_events.glimmer import MUSE_GLIMMER, WORKER_MODULE
from senselab.video.tasks.packaged import video_settings
from senselab.video.tasks.rate import ExactRate

ENGINE_SOURCE = "data/server_settings/localize_events_glimmer.yaml"
MEMORY_SOURCE = "data/device_memory/localize_events_glimmer.yaml"
SETTINGS_SOURCE = "video/data/localize_events_glimmer.yaml"
UNUSED = ("min_window_s", "max_new_tokens", "audio_tolerance_s")
"""The task's params that do nothing here and are refused unless left at their defaults."""


PLACEHOLDERS = ("win", "a", "b", "n", "fps", "instruction", "labels", "label", "ex_a", "ex_b")
"""What the `text` of a `PicturesPrompt` takes."""


class PicturesPrompt(DeclaredParams):
    """The text after the pictures: `text`, then `points` when a call has point labels.

    `text` takes the window's length `{win}`, its start `{a}` and end `{b}`, the number of pictures `{n}` and their
    rate `{fps}`, `{instruction}`, `{labels}`, and for the example the first label `{label}` and two times `{ex_a}` and
    `{ex_b}`; `points` takes `{points}`, the point labels. `version` numbers the wording.
    """

    version: int = Field(ge=1)
    text: str = Field(min_length=1)
    points: str = Field(min_length=1)

    @model_validator(mode="after")
    def _check_placeholders(self) -> Self:
        for text, names in ((self.text, PLACEHOLDERS), (self.points, ("points",))):
            try:
                text.format(**dict.fromkeys(names, ""))
            except (AttributeError, LookupError, ValueError) as error:
                raise ValueError(
                    f"the wording takes only {', '.join(f'{{{n}}}' for n in names)}, and a plain brace is written "
                    f"twice, as {{{{ or }}}}: {error!r}"
                ) from error
        return self


class Request(DeclaredParams):
    """How the model is asked: the pictures' size, the reasoning, the sampling, and the prompt."""

    long_side_px: int = Field(ge=1, description="The longer side of each picture sent; none is enlarged.")
    reasoning_effort: Literal["low", "medium", "high", "xhigh"] = Field(description="How long the model reasons.")
    current_date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$", description="The date the model is told.")
    temperature: float = Field(ge=0, allow_inf_nan=False, description="0 takes the likeliest token.")
    top_p: float = Field(gt=0, le=1, description="Sample from the likeliest tokens that make up this share.")
    top_k: int = Field(ge=0, description="Sample from this many of the likeliest tokens; 0 for all.")
    seed: int = Field(ge=0, description="The seed of the sampling.")
    max_reply_tokens: int = Field(ge=1, description="The most tokens of a reply, its reasoning included.")
    queued_at_once: int = Field(ge=1, description="The most clips whose pictures are held in memory at once.")
    prompt: PicturesPrompt = Field(
        description="The text after the pictures, in place of the task's `prompt`, which is not used here."
    )


class Sweep(DeclaredParams):
    """The `sweep_events` pipeline's windows, pictures a second and merge gap; without a step the windows tile."""

    length_s: float = Field(gt=0, allow_inf_nan=False)
    hop_s: float | None = Field(gt=0, allow_inf_nan=False)
    fps: ExactRate
    gap_s: float = Field(ge=0, allow_inf_nan=False)


class GlimmerSettings(DeclaredParams):
    """The packaged settings: the backend's `request` and the pipeline's `sweep`."""

    request: Request
    sweep: Sweep


@cache
def glimmer_settings() -> GlimmerSettings:
    """Return the packaged settings.

    Raises:
        ValueError: if the file is not a `localize-events-glimmer@1.0` document of this shape.
    """
    return video_settings(
        resources.files("senselab").joinpath(SETTINGS_SOURCE), "localize-events-glimmer@1.0", GlimmerSettings
    )


class GlimmerParams(EngineParams):
    """Backend params of `glimmer`: the `request` and the engine `settings`, the packaged ones unless given."""

    MODALITY = "image"

    request: Request = Field(default_factory=lambda: glimmer_settings().request)
    settings: EngineSettings = Field(
        default_factory=lambda: engine_settings(resources.files("senselab").joinpath(ENGINE_SOURCE))
    )


@backend(
    task="video.localize_events",
    name="glimmer",
    version="1",
    stack="vllm",
    env=Env.isolated("vllm-glimmer"),
    models=(MUSE_GLIMMER,),
    devices=("cuda",),
    varies=(Variation(on="cuda"),),
    precision={"cuda": "bfloat16"},
    params=GlimmerParams,
    load_stub={"stub": True, "device": "cpu"},
    batch_invariant=False,
    output_affecting=("batch_formation",),
    reads_clips=True,
    supports={name: (getattr(packaged_settings(), name),) for name in UNUSED},
    launch_variables=LAUNCH_VARIABLES,
    device_memory_bytes=stated_bytes(resources.files("senselab").joinpath(MEMORY_SOURCE)),
    worker=WORKER_MODULE,
    worker_sources=worker_sources(
        WORKER_MODULE,
        FRAMES,
        FRAME_NOTES,
        VLLM_ENGINE,
        WINDOWING,
        "senselab.video.tasks.localize_events.reply",
        "senselab.video.tasks.localize_events.vllm",
    ),
    data_sources=(ENGINE_SOURCE, SETTINGS_SOURCE, TASK_SOURCE, MEMORY_SOURCE),
)
class Glimmer:
    """Experimental: Muse Glimmer 1.5 30B in vLLM's offline engine, sampled, on pictures alone, without the sound.

    Each frame at `fps` is one picture, after its own time in the recording. The trial had windows of 14 s at 4
    pictures a second, which the `sweep_events` pipeline gives; a direct call without `fps` gets the task's 2. The
    prompt, the reply's length and the sampling are the backend param `request`: the task's `prompt` is not used,
    its `min_window_s`, `max_new_tokens` (here `request.max_reply_tokens`) and `audio_tolerance_s` are refused unless
    left alone, and every reply is read strictly, whatever its `strict` says. A reply that is cut off or not exactly
    what was asked for makes both outputs `Absent` (`invalid-reply`), and a clip too
    long for the engine `Absent` (`too-long`); an empty result says that the model saw no event. The model comes
    with a use policy: see its entry in the catalogue.
    """
