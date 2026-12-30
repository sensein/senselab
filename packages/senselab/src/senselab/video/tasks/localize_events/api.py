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

from senselab.video.params import FRAME_COUNTS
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
        examples=["List every interval in which the child shows one of the behaviors below."],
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
        "at a frame's instant, so a half may be up to half a period of `fps` shorter, and far shorter when the first "
        "frame comes after the middle.",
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
    reply_changes={
        "unparsed": "replies that could not be read, so events may be missing",
        "salvaged": "replies cut off in their list, of which the whole events were kept",
        "cut_off": "replies that did not end by themselves, of which nothing was kept",
        "bad_item": "events without a usable time, or that are no event",
        "bad_label": "events with a label that was not asked for",
        "bad_order": "events that end before they start, or have no length",
        "outside": "events with a time outside the window, for which `glimmer` leaves out the reply",
        "clamped": "events with a time outside the window that was moved to its edge",
    },
    other_counts={
        **FRAME_COUNTS,
        "empty": "replies that say there is no event",
        "folded": "labels that were matched after changes of case, spaces, or hyphens",
        "refused": "windows the model refused as too long",
        "audio_filled_samples": "samples of silence added to sound that ends before the clip",
        "audio_absent": "clips without sound",
        "audio_unused": "clips whose sound was not given to the model",
        "first_frame_gap": "clips whose first frame is after their start",
        "upscaled_frames": "frames that the model's processor enlarges",
    },
)
class LocalizeEvents:
    """Experimental, not for event times: a video-language model's list of the labeled events it finds in one clip.

    The item is one clip (a `Video`, or a `Video` with a span) and its source recording's audio (`multimodal.demux` of
    the source), of which the clip's span is taken as `signal.crop` takes it; without it, or with an `Absent` one (a
    video without sound), the video is sent alone. Audio is mono at the model's rate (`signal.channels`,
    `signal.resample`). Frames are taken at `fps` by their own times, its instants counted from the item's first frame.
    An instant no frame falls in, as in a gap, is sent the frame on screen then, so frames and audio keep one clock; how
    many and where (`held_frames`), where a frame may be one too late by the rounding of its time (`late_frames`) or
    because the one before it reads just too early (`passed_over`), the time of the first frame from the item's start
    (`first_frame_gap`), and how many frames the model's processor enlarges, their area being below its limit for video
    (`upscaled_frames`), are in the result's provenance. No frame is sent for the time before the first one, and no
    sound either when that is more than one period of `fps`. The last frame stays on screen to a clip's end, and no
    instant at or after the end is sent; a whole video, and a clip at a constant rate, ends with its last frame. The
    reply is constrained to the labels and validated; `segments` are the intervals of the other labels, `points` the
    instants of `point_labels`, both in ns from the item's start, at a time step that is the coarser of the model's
    temporal grid at `fps` and `reply_resolution_s`. A clip the model refuses as too long is halved at the instant
    nearest its middle, down to `min_window_s`, and the halves' items are put together as they are, so an event across
    the split is one item in each; a clip still refused is `Absent` (`too-long`). What was left out of a reply or
    changed in it is counted in `results.reply_notes`. The `localize_events` pipeline windows and crops a long video and
    joins the clips' segments and points. The clip enters the key by its span on its source's clock as well as by its
    frames (`span_keyed`), as the audio it is sent is the span's. The audio is cut by that span from the source's zero,
    so it must be the clip's source's: that is the caller's wiring (the pipeline demuxes the record's own video), not a
    clock the runtime checks.

    With the default model about one event in three is found within a second of its start; many are missed and some
    answers are made up. A result does not show it. The task's page has the measured limits, and when to reduce a video
    first.

    A rotation that the file states, as many phone videos do, is applied: frames are upright. A file that states a
    mirroring, an angle that is no multiple of 90 degrees or a rotation that changes is refused.
    """

    inputs = {"video": Video, "audio": Audio | None}
    outputs = {"segments": Intervals, "points": Events}
    Params = LocalizeEventsParams
