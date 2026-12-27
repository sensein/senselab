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
    runaway_items: int = Field(ge=2)
    whole_window_share: float = Field(gt=0, le=1)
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
    runaway_items: int = Field(
        default_factory=lambda: _defaults().runaway_items,
        ge=2,
        description="So many answers of one label in one window, or more, all of one length and one time apart, are "
        "noted as a runaway list. Nothing is dropped.",
        examples=[12],
    )
    whole_window_share: float = Field(
        default_factory=lambda: _defaults().whole_window_share,
        gt=0,
        le=1,
        description="An answer that covers at least this part of its window is noted as a whole-window answer. "
        "Nothing is dropped.",
        examples=[0.95],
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
    """List when the labeled events of a closed set occur in one clip, as a video-language model answers.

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
    is `Absent` (`too-long`). The counts of what validation dropped or repaired are in the result's provenance.
    So are two signs of a made-up reply, with where they are: `runaway_lists`, a window's answers of one label that all
    have one length and lie one time apart, `runaway_items` or more of them; and `whole_window_answers`, those that
    cover `whole_window_share` of the window. The answers stay in the output: an event may recur that evenly or fill a
    window, and a reply without either sign may be made up too. The `localize_events`
    pipeline windows and crops a long video and joins the clips' segments and points. The clip enters
    the key by its span on its source's clock as well as by its frames (`span_keyed`), as the audio it is sent is the
    span's. The audio is cut by that span from the source's zero, so it must be the clip's source's: that is the
    caller's wiring (the pipeline demuxes the record's own video), not a clock the runtime checks.

    **With the default model the answers are not fit for event times.** An answer can show that something of the kind
    occurs; the list is incomplete and its times are rough, so check both against the video. In 54 public landscape
    clips of one kind of event each, at 640x360, 31 % of 140 starts were within 1 s (12 to 14 % by chance), about two
    events in five were missed and one answer in eight was made up. Repeats of an event are often left out, or taken
    as one: 44 of the 54 clips got fewer answers than events. In 14 public upright clips, 23 of 42 starts were within
    1 s (10 to 12 by chance) and no answer was made up; in made-up upright clips most times were wrong by more than a
    second at every size measured. In two public videos of 300 s, 4 of 16 starts were within 1 s. The model may have
    been trained on the public clips.

    In made-up landscape clips of 7 and 14 s, far fewer starts were right at 960x540 than at 640x360; real clips showed
    no difference. Reducing a larger video first (`video.standardize` with `resolution=640`) avoids the former and
    sends fewer tokens. In windows of 58 s at 2 frames a second, what is seen late is often placed too early.

    A rotation that the file states, as many phone videos do, is applied: frames are upright. A file that states a
    mirroring, an angle that is no multiple of 90 degrees or a rotation that changes is refused.
    """

    inputs = {"video": Video, "audio": Audio}
    outputs = {"segments": Intervals, "points": Events}
    Params = LocalizeEventsParams
