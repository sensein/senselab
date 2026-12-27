"""`localize_events`: experimental, not for event times; a model's list of labeled events in a video, by window.

`build(config)` takes one `Video` (`video`) and gives `segments` (`Intervals`), `points` (`Events`) and `failed`, the
windows without a result, each labeled with the cause (`content:too-long`), on the video's clock: `video.standardize`
(`transient`), `multimodal.demux` of it mixed to mono (`signal.channels`) and resampled to the model's rate
(`signal.resample`), `signal.windows` of its frames, `signal.crop` of it by those windows, `video.localize_events` over
each clip beside the recording's audio, then `signal.merge_windows` of the clips' segments and, apart, of their points.
The run's execution profile places `signal.windows` and `signal.crop` on the `pyav` stack, which cuts a video. The run
config's `pipelines.localize_events` mapping gives `instruction` and `labels` (required) and may give `point_labels`,
`fps`, `length_s`, `hop_s`, `gap_s` and `min_duration_s`; the windows and the gap default to
`video/data/localize_events.yaml`'s.

With the default model about one event in three is found within a second of its start; many are missed and some answers
are made up. A window whose answer could not be read counts as one without events: a run warns with their number, and
`unread_windows` names them. The pipeline's page has the measured limits. The pipeline does not reduce the frames:
reduce a larger video first (`video.standardize` with `resolution=640`).
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from senselab_core.kernel.graph import LeafGraph, split
from senselab_core.kernel.pipeline import NodeRef, Pipeline, Port
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.wire import from_wire_form
from senselab_core.runtime.execution.executor import FaultRecord
from senselab_core.runtime.execution.results import JobReader, ResultSet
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


def joined(pipeline: Pipeline, found: NodeRef, clips: NodeRef, given: Mapping[str, Any]) -> tuple[Port, Port, Port]:
    """Join the segments and the points `found` in `clips` as `given` says; return both, and the clips without any."""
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
    return merged.out.merged, points.out.merged, merged.out.absent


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
    merged, points, failed = joined(pipeline, found, clips, given)
    pipeline.output(segments=merged, points=points, failed=failed)
    return pipeline


@dataclass(frozen=True)
class UnreadWindow:
    """A window with an answer of the model that could not be read: its record and its times on the video's clock.

    `answers` is how many of its answers could not be read: a window too long for one answer is asked in parts.
    `record` is None for a task that ran once for the run; the times are None for one that was given no windows.
    """

    record: str | None
    start_ns: int | None
    end_ns: int | None
    answers: int


def unread_windows(results: ResultSet) -> list[UnreadWindow]:
    """Return the windows of each `video.localize_events` step of a run with an answer that could not be read.

    With the default model such a window counts as one without events, so its events are missing from `segments` and
    `points`; with Muse Glimmer it is also in `failed`. The answers were counted when they were made, and the stored
    results keep the counts: an earlier run is read by `senselab.resume`, which asks the model nothing again. Only the
    number is kept, not the text of an answer. A window with some items that were dropped from an answer that could be
    read is not listed.

    Raises:
        ValueError: `results` is not a run's.
        FileNotFoundError: a result of the step is no longer in the run's store.
    """
    if results.run is None:
        raise ValueError("these results are not of a run: give what senselab.run or senselab.resume returned")
    graph = results.run.plan.graph
    steps = [n.id for n in graph.nodes if n.task == "video.localize_events"]
    if not steps:
        return []
    from senselab_core.runtime.execution.portable import read_context, recorded_validations  # noqa: PLC0415 - pydra

    jobs, rows, found = results.run.jobs(), results.run.plan.manifest.rows, []
    for step in steps:
        for element, event in jobs.by_node.get(step, {}).items():
            if event.entry is None:
                continue
            notes = recorded_validations(read_context(results.run.store(), event.entry))
            if answers := sum(note["counts"].get("unparsed", 0) for note in notes):
                of = jobs.records(step, element)
                record = rows[of[0]].id if of is not None and len(of) == 1 else None
                start_ns, end_ns = _times(graph, jobs, step, element)
                found.append(UnreadWindow(record, start_ns, end_ns, answers))
    return found


def _times(graph: LeafGraph, jobs: JobReader, step: str, element: tuple[int, ...]) -> tuple[int | None, int | None]:
    """Return the start and end of the window that job `element` of `step` was asked about, None for no windows."""
    clips = next((split(e.source)[0] for e in graph.edges if e.target == f"{step}.video" and e.kind == "map"), None)
    if clips is None or not any(n.id == clips and n.task == "signal.crop" for n in graph.nodes):
        return None, None
    [[cut]] = [jobs.matching(node, at) for node, at in jobs.reads(step, element) if node == clips]
    found = jobs.value("extents", cut)
    if isinstance(found, FaultRecord):
        return None, None
    extents = from_wire_form(found[2]) if isinstance(found[2], Mapping) else found[2]
    assert isinstance(extents, Intervals)
    return int(extents.start_ns[element[-1]]), int(extents.end_ns[element[-1]])
