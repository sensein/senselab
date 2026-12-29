"""The `sweep_events` pipeline: Muse Glimmer 1.5 asked for the events of a video, window by window. Experimental.

`build` gives the graph over `video` (`Video`): `signal.windows` tiles it, `signal.crop` cuts the clips,
`video.localize_events` asks backend `glimmer` about each, and `signal.merge_windows` joins the answers of each label.
It gives `segments` (`Intervals`) and `points` (`Events`) on the video's clock. Beside them are `unjoined`, the
windows' segments before joining (`signal.place`), and `failed`, the windows without a valid answer, each labeled with
the cause (`content:invalid-reply`, `content:too-long`). A failed window adds nothing to `segments` and `points`: look
at `failed` before taking an empty result as "no events". The sound is taken from the video only because the task has
a port for it; the model does not get it.

The run config's `pipelines.sweep_events` must hold `instruction` and `labels`, and may give `point_labels`,
`length_s`, `hop_s`, `fps`, `gap_s` and `min_duration_s`, which default to
`video/data/localize_events_glimmer.yaml`'s, `score`, as `localize_events` takes it (it says little unless
`hop_s` is below `length_s`), and `backend_params`, such as `{glimmer: {request: {seed: 1}}}`. The
run's execution profile places `signal.windows` and `signal.crop` on the `pyav` stack, which cuts a video.
"""

from typing import Any

from senselab_core.kernel.pipeline import Pipeline

import senselab as sl
from senselab._api.packaged import CATALOGUE
from senselab.pipelines import Config, run_config_section
from senselab.pipelines.localize_events import EXAMPLE as BASELINE_EXAMPLE
from senselab.pipelines.localize_events import NAME as BASELINE
from senselab.pipelines.localize_events import OPTIONAL, REQUIRED, joined
from senselab.video.tasks.localize_events.glimmer import MUSE_GLIMMER
from senselab.video.tasks.localize_events.glimmer_backend import glimmer_settings

NAME = "sweep_events"
SETTINGS = (*REQUIRED, *OPTIONAL, "backend_params")
"""The keys of `pipelines.sweep_events` that `build` reads."""
EXAMPLE = {"pipelines": {NAME: BASELINE_EXAMPLE["pipelines"][BASELINE]}}
"""Run-config overrides `packaged_pipelines` builds the listing from: the settings have no default."""


def defaults() -> dict[str, Any]:
    """Return the packaged sweep, and no shortest duration."""
    return {**glimmer_settings().sweep.model_dump(), "min_duration_s": 0.0}


def settings(config: Config) -> dict[str, Any]:
    """Return `pipelines.sweep_events` of the run config `config`, the packaged sweep filled in.

    Raises:
        PipelineError: as `run_config_section`.
    """
    return {**defaults(), **run_config_section(config, NAME, REQUIRED, SETTINGS)}


def build(config: Config = None) -> Pipeline:
    """Return the pipeline over `video`, its settings read from `config`, or from the session's run config (`settings`).

    Raises:
        PipelineError: as `settings` reads `config`, or as a node's params refuse its settings.
    """
    given = settings(config)
    task = {k: given[k] for k in ("instruction", "labels", "point_labels", "fps", "backend_params") if k in given}
    model = f"{MUSE_GLIMMER}@{CATALOGUE.entry(MUSE_GLIMMER).revision}"
    pipeline = Pipeline(NAME, settings=given, defaults=defaults())
    video = pipeline.input("video", "Video")
    sound = pipeline.add(sl.multimodal.Demux(), video=video)
    windows = pipeline.add(sl.signal.Windows(length_s=given["length_s"], hop_s=given["hop_s"]), series=video)
    clips = pipeline.add(sl.signal.Crop(), id="clips", series=video, spans=windows.out.windows)
    found = pipeline.add(
        sl.video.LocalizeEvents(model, **task), video=pipeline.map(clips.out.clips), audio=sound.out.audio
    )
    merged, points, failed = joined(pipeline, found, clips, given)
    placed = pipeline.add(sl.signal.Place(), elements=pipeline.gather(found.out.segments), spans=clips.out.extents)
    pipeline.output(segments=merged, points=points, unjoined=placed.out.placed, failed=failed)
    return pipeline
