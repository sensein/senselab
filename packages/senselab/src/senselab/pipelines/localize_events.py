"""`localize_events`: experimental, not for event times; a model's list of labeled events in a video, by window.

`build(config)` takes one `Video` (`video`) and gives `segments` (`Intervals`), `points` (`Events`) and `failed`, the
windows without a result, each labeled with the cause (`content:too-long`), on the video's clock: `video.standardize`
(`transient`), `multimodal.demux` of it mixed to mono (`signal.channels`) and resampled to the model's rate
(`signal.resample`), `signal.windows` of its frames, `signal.crop` of it by those windows, `video.localize_events` over
each clip beside the recording's audio, then `signal.merge_windows` of the clips' segments and, apart, of their points.
The run's execution profile places `signal.windows` and `signal.crop` on the `pyav` stack, which cuts a video. The run
config's `pipelines.localize_events` mapping gives `instruction` and `labels` (required) and may give `point_labels`,
`fps`, `length_s`, `hop_s`, `gap_s`, `min_duration_s` and `score`; the windows and the gap default to
`video/data/localize_events.yaml`'s. With `score: agreement` the segments have a value column `score`, and the points a
`value`: how far the windows agree, as `signal.merge_windows` says. Without it they have none.

With the default model about one event in three is found within a second of its start; many are missed and some answers
are made up. A window whose answer could not be read counts as one without events: a run warns with their number, and
`unread_windows` names them. The pipeline's page has the measured limits. The pipeline does not reduce the frames:
reduce a larger video first (`video.standardize` with `resolution=640`).
"""

from collections.abc import Mapping
from typing import Any, Final, Literal

from senselab_core.kernel.pipeline import NodeRef, Pipeline, PipelineError, Port

import senselab as sl
from senselab.pipelines import Config, run_config_section
from senselab.unread import UnreadWindow, unread_windows
from senselab.video.tasks.localize_events.api import packaged_settings

__all__ = ["UnreadWindow", "build", "settings", "unread_windows"]

NAME = "localize_events"
REQUIRED = ("instruction", "labels")
OPTIONAL = ("point_labels", "fps", "length_s", "hop_s", "gap_s", "min_duration_s", "score")
SETTINGS = (*REQUIRED, *OPTIONAL)
"""The keys of `pipelines.localize_events` that `build` reads."""
AGREEMENT: Final = "agreement"
"""The one `score` of `signal.merge_windows` that events without scores can have."""
EXAMPLE = {
    "pipelines": {
        NAME: {
            "instruction": "List every interval in which one of the labels below occurs.",
            "labels": {"red square": "a red square is on the screen"},
        }
    }
}
"""Run-config overrides `packaged_pipelines` builds the listing from: the settings have no default."""


def defaults() -> dict[str, Any]:
    """Return the packaged windows and gap, and no shortest duration."""
    packaged = packaged_settings()
    return {
        "length_s": packaged.window.length_s,
        "hop_s": packaged.window.hop_s,
        "gap_s": packaged.gap_s,
        "min_duration_s": 0.0,
    }


def settings(config: Config) -> dict[str, Any]:
    """Return `pipelines.localize_events` of the run config `config`, the packaged windows and gap filled in.

    Raises:
        PipelineError: `config` is no run config, the section is missing or no mapping, it lacks `instruction` or
            `labels`, or it has another key.
    """
    return {**defaults(), **run_config_section(config, NAME, REQUIRED, SETTINGS)}


def joined(pipeline: Pipeline, found: NodeRef, clips: NodeRef, given: Mapping[str, Any]) -> tuple[Port, Port, Port]:
    """Join the segments and the points `found` in `clips` as `given` says; return both, and the clips without any.

    Raises:
        PipelineError: `score` of `given` joins scores of the pieces, as the model gives none.
    """
    asked = given.get("score")
    if asked not in (None, AGREEMENT):
        raise PipelineError(f"score={asked!r}: the model gives its events no scores to join; give {AGREEMENT!r}")
    score: Literal["agreement"] | None = None if asked is None else AGREEMENT
    merged = pipeline.add(
        sl.signal.MergeWindows(gap_s=given["gap_s"], min_duration_s=given["min_duration_s"], score=score),
        id="segments",
        elements=pipeline.gather(found.out.segments),
        windows=clips.out.extents,
    )
    points = pipeline.add(
        sl.signal.MergeWindows(gap_s=given["gap_s"], score=score),
        id="points",
        elements=pipeline.gather(found.out.points),
        windows=clips.out.extents,
    )
    return merged.out.merged, points.out.merged, merged.out.absent


def build(config: Config = None) -> Pipeline:
    """Return the pipeline over `video`, its settings read from `config`, or from the session's run config (`settings`).

    Raises:
        PipelineError: as `settings` reads `config`, or as a node's params refuse its settings.
    """
    given = settings(config)
    task = {k: given[k] for k in ("instruction", "labels", "point_labels", "fps") if k in given}
    pipeline = Pipeline(NAME, settings=given, defaults=defaults())
    standard = pipeline.add(sl.video.Standardize(profile="transient"), video=pipeline.input("video", "Video"))
    sound = pipeline.add(sl.multimodal.Demux(), video=standard.out.video)
    mono = pipeline.add(sl.signal.Channels(op="mean"), id="mono", series=sound.out.audio)
    rate = pipeline.add(
        sl.signal.Resample(target_rate=packaged_settings().audio_rate), id="rate", series=mono.out.channels
    )
    windows = pipeline.add(
        sl.signal.Windows(length_s=given["length_s"], hop_s=given["hop_s"]), series=standard.out.video
    )
    clips = pipeline.add(sl.signal.Crop(), id="clips", series=standard.out.video, spans=windows.out.windows)
    found = pipeline.add(sl.video.LocalizeEvents(**task), video=pipeline.map(clips.out.clips), audio=rate.out.series)
    merged, points, failed = joined(pipeline, found, clips, given)
    pipeline.output(segments=merged, points=points, failed=failed)
    return pipeline
