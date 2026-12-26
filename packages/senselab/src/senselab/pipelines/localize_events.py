"""`localize_events`: when the labelled events of a closed set occur in a video, window by window.

`build(config)` takes one `Video` (`video`) and gives `segments` (`Intervals`) and `points` (`Events`) on the video's
clock: `video.standardize` (`transient`), `multimodal.demux` of it mixed to mono (`signal.channels`) and resampled to
the model's rate (`signal.resample`), `signal.windows` of its frames, `signal.crop` of it by those windows,
`video.localize_events` over each clip beside the recording's audio, then
`signal.merge_windows` of the clips' segments and, apart, of their points. The run's execution profile places
`signal.windows` and `signal.crop` on the `pyav` stack, which cuts a video. The run config's
`pipelines.localize_events` mapping gives `instruction` and `labels` (required) and may give `point_labels`, `fps`,
`length_s`, `hop_s`, `gap_s` and `min_duration_s`; the windows and the gap default to
`video/data/localize_events.yaml`'s.

The model's limits are in `video.localize_events`: its times are rough. They are mostly right only in made-up
landscape clips at 640x360; portrait video fails at every size measured, and on the one real video measured most
events had a start or an end wrong by more than 1 s. The pipeline does not reduce the frames: reduce a video larger
than 640x360 first (`video.standardize` with `resolution=640`). That does not make the times safe, so check those that
matter against the video.
"""

from typing import Any

from senselab_core.kernel.pipeline import Pipeline
from senselab_core.runtime.layers import LoadedProfile

import senselab as sl
from senselab.pipelines import run_config_section
from senselab.video.tasks.localize_events.api import packaged_settings

NAME = "localize_events"
REQUIRED = ("instruction", "labels")
OPTIONAL = ("point_labels", "fps", "length_s", "hop_s", "gap_s", "min_duration_s")
SETTINGS = (*REQUIRED, *OPTIONAL)
"""The keys of `pipelines.localize_events` that `build` reads."""
EXAMPLE = {
    "pipelines": {
        NAME: {
            "instruction": "List every interval in which one of the labels below occurs.",
            "labels": {"red square": "a red square is on the screen"},
        }
    }
}
"""Run-config overrides `packaged_pipelines` builds the listing from: the settings have no default."""


def settings(config: LoadedProfile | None) -> dict[str, Any]:
    """Return `pipelines.localize_events` of the run config `config`, the packaged windows and gap filled in.

    Raises:
        PipelineError: `config` is no run config, the section is missing or no mapping, it lacks `instruction` or
            `labels`, or it has another key.
    """
    found = run_config_section(config, NAME, REQUIRED, SETTINGS)
    packaged = packaged_settings()
    defaults = {
        "length_s": packaged.window.length_s,
        "hop_s": packaged.window.hop_s,
        "gap_s": packaged.gap_s,
        "min_duration_s": 0.0,
    }
    return {**defaults, **found}


def build(config: LoadedProfile | None = None) -> Pipeline:
    """Return the pipeline over `video`, its settings read from `config` (`settings`).

    Raises:
        PipelineError: as `settings` reads `config`, or as a node's params refuse its settings.
    """
    given = settings(config)
    task = {k: given[k] for k in ("instruction", "labels", "point_labels", "fps") if k in given}
    pipeline = Pipeline(NAME)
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
    merged = pipeline.add(
        sl.signal.MergeWindows(gap_s=given["gap_s"], min_duration_s=given["min_duration_s"]),
        id="segments",
        elements=pipeline.gather(found.out.segments),
        windows=clips.out.extents,
    )
    points = pipeline.add(
        sl.signal.MergeWindows(gap_s=given["gap_s"]),
        id="points",
        elements=pipeline.gather(found.out.points),
        windows=clips.out.extents,
    )
    pipeline.output(segments=merged.out.merged, points=points.out.merged)
    return pipeline
