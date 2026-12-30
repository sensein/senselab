"""The task `video.describe_scene` and its packaged settings (`video/data/describe_scene.yaml`)."""

from functools import cache
from importlib import resources

from pydantic import Field
from senselab_core.kernel.declare import DeclaredParams, TaskParams, task
from senselab_core.kernel.media import Video
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import PlainText

from senselab.video.tasks.packaged import video_settings

SETTINGS_SOURCE = "video/data/describe_scene.yaml"
"""The packaged settings' path under `senselab`, as a declaration's `data_sources` names it."""


class ScenePrompt(DeclaredParams):
    """The questions: `describe` is sent with the frame and `repair` with an invalid reply.

    Both take `{schema}`, `schema_text`; `repair` also takes `{error}` and `{text}`, each cut to `repair_max_chars`.
    `version` numbers the wording, so a changed text is a changed param.
    """

    version: int = Field(ge=1)
    schema_text: str = Field(min_length=1)
    describe: str = Field(min_length=1)
    repair: str = Field(min_length=1)
    repair_max_chars: int = Field(ge=1)


class DescribeSceneSettings(DeclaredParams):
    """The packaged defaults of the task's params."""

    long_side_px: int
    max_new_tokens: int
    max_tiles: int
    max_notes_chars: int
    prompt: ScenePrompt


@cache
def packaged_settings() -> DescribeSceneSettings:
    """Return the packaged settings.

    Raises:
        ValueError: if the file is not a `describe-scene-settings@1.0` document of this shape.
    """
    return video_settings(
        resources.files("senselab").joinpath(SETTINGS_SOURCE), "describe-scene-settings@1.0", DescribeSceneSettings
    )


class DescribeSceneParams(TaskParams):
    """Params of `video.describe_scene`: the frame's size, the questions, and whether the free text is kept."""

    notes: bool = Field(
        default=True,
        description="Keep the model's free-text remark, which may describe a person; False leaves `notes` `Absent` "
        "(`not-requested`).",
        examples=[False],
    )
    long_side_px: int = Field(
        default_factory=lambda: packaged_settings().long_side_px,
        ge=2,
        multiple_of=2,
        description="The frame is reduced to this many pixels on its longer side; a smaller frame is sent as it is. "
        "The GPU memory `transformers` needs beside the weights grows with its fourth power: about 20 GB in all at "
        "1920 for a 16:9 frame, or 10 with its backend param `deterministic` false; a square frame needs about twice "
        "that (an estimate). Placement checks a card for the default size only, so a card can pass and still run out "
        "of memory with a larger frame.",
        examples=[896],
    )
    max_new_tokens: int = Field(
        default_factory=lambda: packaged_settings().max_new_tokens,
        ge=1,
        description="The most tokens a reply may take; a reply cut off there is invalid.",
    )
    max_tiles: int = Field(
        default_factory=lambda: packaged_settings().max_tiles,
        ge=1,
        description="The most participant tiles a reply may list; a longer list is invalid.",
        examples=[49],
    )
    max_notes_chars: int = Field(
        default_factory=lambda: packaged_settings().max_notes_chars,
        ge=1,
        description="The most characters of the free-text remark; a longer one is invalid.",
    )
    prompt: ScenePrompt = Field(
        default_factory=lambda: packaged_settings().prompt,
        description="The questions asked; the packaged ones by default.",
    )


@task(
    name="video.describe_scene",
    version="1",
    kind="transform",
    data_sources=(SETTINGS_SOURCE,),
    reply_changes={
        "invalid_replies": "replies that were no valid description",
        "repaired": "frames whose second reply, a correction, was taken",
        "cut_off": "replies that ended at `max_new_tokens`",
    },
)
class DescribeScene:
    """Describe the visible environment of a recorded call in one frame, as a vision-language model answers.

    The item is a clip, usually of one frame of `video.sample_frames` (`signal.crop`), of which the first frame is
    described; every row is over that frame's span. `scene` has one row: `n_tiles` as the model counts them,
    `n_camera_on` and `n_people_visible` summed over the tiles it lists, then flags (1 or 0): `other_people_present` in
    any tile, `layout.<value>` and, in any tile, `distraction.<value>`. `tiles` has a row per participant tile,
    labeled 0 for the largest and on in the model's order: `camera_on`, `n_people_visible`, `other_people_present`,
    `setting.<value>`, `background_type.<value>`, `lighting.<value>`, `head_framing.<value>` and
    `distraction.<value>`. `notes` is the model's remark in one sentence. So the mean of a flag over frames
    (`signal.summarize`) is the fraction of frames that show it. The values are the model's judgment and carry no
    confidence. A reply that is not valid is sent back once for correction, unless it was cut off at `max_new_tokens`
    or lists more tiles than it counts; a frame with no valid reply is `Absent` (`invalid-reply`) in every output,
    never filled in, and one the model refuses as too long is `too-long`. A valid reply without a remark leaves `notes`
    `Absent` (`not-stated`). Invalid, repaired and cut-off replies are counted in `results.reply_notes`.

    On cuda, `transformers` gives the same reply to the same frame in every run on one kind of GPU with the locked env,
    alone or in a batch. Another GPU or driver may give another reply. That costs memory and time; its backend param
    `deterministic: false` gives it up for a smaller card. `vllm`, and `transformers` on mps or cpu, state no such
    guarantee.

    `transformers` is not placed on a GPU with too little memory for the default frame size. Where the profile also has
    a CPU class, the task then runs on the CPU, without a warning and much more slowly; elsewhere it is refused.

    A rotation that the file states, as many phone videos do, is applied: frames are upright. A file that states a
    mirroring, an angle that is no multiple of 90 degrees or a rotation that changes is refused.
    """

    inputs = {"video": Video}
    outputs = {"scene": Intervals, "tiles": Intervals, "notes": PlainText}
    Params = DescribeSceneParams
