"""The task `video.localize_events` and its packaged settings (`video/data/localize_events.yaml`)."""

from collections.abc import Mapping
from functools import cache
from importlib import resources
from typing import Any

from pydantic import Field, field_validator, model_validator
from senselab_core.kernel.declare import DeclaredParams, TaskParams, task
from senselab_core.kernel.media import Video
from senselab_core.kernel.results import Events, Intervals
from senselab_core.kernel.signals import Audio

from senselab.video.tasks.packaged import video_settings
from senselab.video.tasks.rate import DESCRIPTION, ExactRate

SETTINGS_SOURCE = "video/data/localize_events.yaml"
"""The packaged settings' path under `senselab`, as a declaration's `data_sources` names it."""


class PromptTemplate(DeclaredParams):
    """The text around a call's instruction and labels: `head` (or `head_without_audio`), `rules`, then `points`.

    Each takes `{win}`, the window's length in seconds; `rules` also takes `{example}`, the first label, and `points`,
    given only when a call has point labels, takes `{points}`, their names, and `{point}`, the first. `version`
    numbers the wording, so a changed text is a changed param.
    """

    version: int = Field(ge=1)
    head: str = Field(min_length=1)
    head_without_audio: str = Field(min_length=1)
    points: str = Field(min_length=1)
    rules: str = Field(min_length=1)


class Window(DeclaredParams):
    """The pipeline's windows: `length_s` and the `hop_s` between their starts."""

    length_s: float = Field(gt=0, allow_inf_nan=False)
    hop_s: float = Field(gt=0, allow_inf_nan=False)


class LocalizeSettings(DeclaredParams):
    """The packaged settings: the task's defaults and the pipeline's windows and merge gap."""

    prompt: PromptTemplate
    reply_resolution_s: float = Field(gt=0, allow_inf_nan=False)
    fps: ExactRate
    min_window_s: float = Field(gt=0, allow_inf_nan=False)
    max_new_tokens: int = Field(ge=1)
    window: Window
    audio_rate: int = Field(ge=1)
    audio_tolerance_s: float = Field(ge=0, allow_inf_nan=False)
    gap_s: float = Field(ge=0, allow_inf_nan=False)


@cache
def packaged_settings() -> LocalizeSettings:
    """Return the packaged settings.

    Raises:
        ValueError: if the file is not a `localize-events-settings@1.0` document of this shape.
    """
    return video_settings(
        resources.files("senselab").joinpath(SETTINGS_SOURCE), "localize-events-settings@1.0", LocalizeSettings
    )


class Label(DeclaredParams):
    """One label of the closed set and its definition, as the prompt states it."""

    name: str = Field(min_length=1)
    definition: str = Field(min_length=1)


def _defaults() -> LocalizeSettings:
    return packaged_settings()


class LocalizeEventsParams(TaskParams):
    """Params of `video.localize_events`: what to list, the closed label set, and how the reply is read."""

    instruction: str = Field(
        min_length=1,
        description="One sentence of what to list, as the prompt states it.",
        examples=["List every interval in which the child shows one of the behaviours below."],
        json_schema_extra={"contract_probe": "List when a picture is on screen, and the instant it first appears."},
    )
    labels: tuple[Label, ...] = Field(
        min_length=1,
        description="The closed label set, label to definition, in prompt order; a mapping is taken in its order.",
        examples=[{"red square": "a red square is on screen"}],
        json_schema_extra={
            "contract_probe": {
                "picture appears": "the moment the first image appears on screen",
                "picture": "any image is on screen",
            }
        },
    )
    point_labels: tuple[str, ...] = Field(
        default=(),
        description="Labels that are instants: their items go to `points` at their start; the rest to `segments`.",
        examples=[["tone"]],
        json_schema_extra={"contract_probe": ["picture appears"]},
    )
    strict: bool = Field(
        default=False,
        description="Accept only labels spelled exactly and times under `start_s` and `end_s`.",
        examples=[True],
    )
    fps: ExactRate = Field(
        default_factory=lambda: _defaults().fps,
        description=f"{DESCRIPTION} None: every frame. The packaged default is `video/data/localize_events.yaml`'s.",
        examples=["2", "5/2"],
        json_schema_extra={"contract_probe": "5"},
    )
    prompt: PromptTemplate = Field(
        default_factory=lambda: _defaults().prompt,
        description="The text around the instruction and labels; the packaged template by default.",
    )
    reply_resolution_s: float = Field(
        default_factory=lambda: _defaults().reply_resolution_s,
        gt=0,
        allow_inf_nan=False,
        description="The resolution the template asks the reply's times in, in seconds.",
    )
    min_window_s: float = Field(
        default_factory=lambda: _defaults().min_window_s,
        gt=0,
        allow_inf_nan=False,
        description="A window refused as too long is halved if it lasts at least twice this, in seconds. It is split "
        "at a frame's instant, so a half may be up to half a period of `fps` shorter.",
    )
    max_new_tokens: int = Field(
        default_factory=lambda: _defaults().max_new_tokens,
        ge=1,
        description="The most tokens a reply may take.",
    )
    audio_tolerance_s: float = Field(
        default_factory=lambda: _defaults().audio_tolerance_s,
        ge=0,
        allow_inf_nan=False,
        description=(
            "Audio that ends at most this long before the clip does is zero-filled to its end, in seconds; longer "
            "is refused."
        ),
    )

    @field_validator("labels", mode="before")
    @classmethod
    def _pairs_in_order(cls, value: Any) -> Any:  # noqa: ANN401 - whatever the caller wrote
        if isinstance(value, Mapping):
            return tuple({"name": k, "definition": v} for k, v in value.items())
        return value

    @model_validator(mode="after")
    def _labels_are_one_set(self) -> "LocalizeEventsParams":
        names = [label.name for label in self.labels]
        if len(set(names)) != len(names):
            raise ValueError(f"labels are named once each, got {names}")
        unknown = sorted(set(self.point_labels) - set(names))
        if unknown:
            raise ValueError(f"point_labels {unknown} are not labels {names}")
        return self


@task(
    name="video.localize_events",
    version="1",
    kind="transform",
    absent={"audio": "accept"},
    data_sources=(SETTINGS_SOURCE,),
    span_keyed=("video",),
)
class LocalizeEvents:
    """List when the labelled events of a closed set occur in one clip, as a video-language model answers.

    The item is one clip (a `Video`, or a `Video` with a span) and its source recording's audio (`multimodal.demux` of
    the source), of which the clip's span is taken as `signal.crop` takes it; an `Absent` audio (a video without sound)
    sends the video alone. Audio is mono at the model's rate (`signal.channels`, `signal.resample`). Frames are taken
    at `fps` by their own times, its instants counted from the item's first frame. An instant no frame falls in, as in
    a gap, is sent the frame on screen then, so frames and audio keep one clock; how many and where (`held_frames`),
    and where a frame may be one too late by the rounding of its time (`late_frames`) or because the one before it
    reads just too early (`passed_over`), is in the result's provenance. Nothing is sent for the time before the first
    frame. The last frame stays on screen to a clip's end, and no instant at or after the end is sent; a whole video,
    and a clip at a constant rate, ends with its last frame. The reply is constrained to the labels and validated;
    `segments` are the intervals of the other labels, `points` the instants of `point_labels`, both in ns from the
    item's start, at a time step that is the coarser of the model's temporal grid at `fps` and `reply_resolution_s`. A
    clip the model refuses as too long is halved at the instant nearest its middle, down to `min_window_s`, and the
    halves' items are put together as they are, so an event across the split is one item in each; a clip still refused
    is `Absent` (`too-long`). The counts of what validation dropped or repaired are in the result's provenance. The
    `localize_events` pipeline windows and crops a long video and joins the clips' segments and points. The clip enters
    the key by its span on its source's clock as well as by its frames (`span_keyed`), as the audio it is sent is the
    span's. The audio is cut by that span from the source's zero, so it must be the clip's source's: that is the
    caller's wiring (the pipeline demuxes the record's own video), not a clock the runtime checks.

    The default model does not place what it sees in large frames. On made-up clips without sound, each with one red
    square shown for 3 s, at 2 frames a second, both edges were within 1 s in 7 of 29 clips of 1280x720 (7 to 20 s
    long); 28 of the 29 replies started at 3.7 s, wherever the square was. They were in 6 of 6 clips of 640x360 (20 s).
    At 320x240 (7 to 40 s) the replies followed the square, usually 0.5 to 1 s early, with both edges within 1 s in 23
    of 41. Sizes between 640x360 and 1280x720 are not measured. Reduce a larger video first (`video.standardize` with
    `resolution=640`). A tone was placed within 1 s in 20 of 21 cases at 1280x720.

    Times drifted in long windows at a low rate, on made-up clips of 640x360 without sound. In windows of 58 s at 2
    frames a second, both edges were within 1 s in 10 of 21 cases: in 10 of the 11 that began before 20 s, and in none
    of the 10 that began at 29 s or later, which were placed 1.1 to 2.6 s early. In windows of 20 s at 6 frames a
    second it was 21 of 21. Rate and length changed together, so which of them matters is not known.

    A rotation that the file states, as many phone videos do, is not applied: turn such a
    video upright first (`video.standardize`).
    """

    inputs = {"video": Video, "audio": Audio}
    outputs = {"segments": Intervals, "points": Events}
    Params = LocalizeEventsParams
