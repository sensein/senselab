"""`signal.crop` over a `Video`: clips of the frames in each span, identified by them, on a clock of their own."""

from pathlib import Path
from typing import Any

import numpy
import pytest
from senselab.multimodal.frames import FrameDigest, StubFrames, Timeline, timeline_of
from senselab.signal.tasks import crop as cr
from senselab.signal.tasks import crop_pyav_backend, crop_video, place, windows_video
from senselab_core.kernel.content import input_identity
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.media import Video
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime import video_io
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.synth_video import AVI_FPS, scratch_directory, synth_video, write_avi
from senselab_worker.fake import FAULT_KEY
from senselab_worker.faults import ContentFault, UnsupportedInput
from senselab_worker.files import OUTPUT_DIR_KEY

NS = 1_000_000_000
STEP = NS // AVI_FPS
FRAMES = 10
LOCK_RECORDS = packaged_lock_records("senselab")
SEED_SHIFT = 14
"""The gradient of a frame is `7 * index + seed` (`synth_video`), so frame `i` of seed 14 is frame `i + 2` of seed 0."""


def _video(frames: int = FRAMES, seed: int = 0, tag: str = "c") -> Video:
    return synth_video(scratch_directory() / f"{tag}-{frames}-{seed}.avi", frames=frames, seed=seed)


def _spans(*pairs: tuple[int, int], clock: str | None = None, video: Video | None = None) -> dict[str, Any]:
    """The wire form of spans of `(first frame, stop frame)` pairs on `clock` (the video's by default)."""
    on = clock or (video.anchor.clock_id if video else "x")
    return wire_form(
        Intervals(
            start_ns=numpy.array([a * STEP for a, _ in pairs], dtype=numpy.int64),
            end_ns=numpy.array([b * STEP for _, b in pairs], dtype=numpy.int64),
            label=numpy.arange(len(pairs)),
            clock_id=on,
            time_step_ns=STEP,
        )
    )


def _params(out: Path, **more: Any) -> dict[str, Any]:  # noqa: ANN401 - a param
    out.mkdir(parents=True, exist_ok=True)
    settings = crop_pyav_backend.packaged_settings().model_dump()
    return {"pad_s": 0.0, "backend_params": {"settings": settings}, OUTPUT_DIR_KEY: str(out), **more}


def _cut(
    video: Video,
    spans: dict[str, Any],
    out: Path,
    engine: Any = None,  # noqa: ANN401 - an injected engine
    **more: Any,  # noqa: ANN401
) -> list[dict[str, Any]]:
    state = crop_video.load({"stub": True}) if engine is None else engine
    return crop_video.handle(
        state, [{"id": "a", "inputs": {"series": wire_form(video), "spans": spans}}], _params(out, **more)
    )


def _done(video: Video, pairs: list[tuple[int, int]], out: Path, **more: Any) -> tuple[list[Video], Intervals]:  # noqa: ANN401
    [result] = _cut(video, _spans(*pairs, video=video), out, **more)
    assert "outputs" in result, result.get("error")
    clips = [from_wire_form(c) for c in result["outputs"]["clips"]]
    extents = from_wire_form(result["outputs"]["extents"])
    assert all(isinstance(c, Video) for c in clips) and isinstance(extents, Intervals)
    return [c for c in clips if isinstance(c, Video)], extents


def _root(video: Video, first: int, stop: int) -> str:
    """The root of frames `[first, stop)` of the AVI `video`, digested here and not by the worker."""
    frames = StubFrames.read(Path(video.source).read_bytes())[1][first:stop]
    digest = FrameDigest("bgr24", (frames[0].shape[1], frames[0].shape[0]))
    for i, pixels in enumerate(frames):
        digest.update(i * STEP, pixels)
    return digest.finish()


@pytest.mark.logic
def test_video_crop_keeps_class(tmp_path: Path) -> None:
    """One clip per span, in span order, each a `Video`; the extents are one interval per span."""
    clips, extents = _done(_video(), [(0, 3), (3, 7), (7, 10)], tmp_path)
    assert [type(c) for c in clips] == [Video] * 3 and len(extents.start_ns) == 3
    assert all(Path(c.source).parent == tmp_path and c.source.endswith(".mp4") for c in clips)


@pytest.mark.logic
def test_video_crop_identity_is_its_frames(tmp_path: Path) -> None:
    """A clip's root and identity are those of the frames of its span, digested apart from the worker."""
    video = _video()
    clips, _ = _done(video, [(2, 6), (6, 9)], tmp_path)
    for clip, (first, stop) in zip(clips, [(2, 6), (6, 9)], strict=True):
        root = _root(video, first, stop)
        assert clip.frames_root == root and clip.identity == Video.identity_of("", root)
        assert clip.identity != Video.identity_of(clip.stamp.content)


@pytest.mark.logic
def test_equal_frames_from_two_containers_share_one_job(tmp_path: Path) -> None:
    """Clips of equal frames cut from two files are one value: one identity, so the one key of one job."""
    one, other = _video(seed=0, tag="one"), _video(seed=SEED_SHIFT, tag="two")
    assert one.identity != other.identity
    [a], _ = _done(one, [(2, 6)], tmp_path / "a")
    [b], _ = _done(other, [(0, 4)], tmp_path / "b")
    assert a.source != b.source
    assert a.identity == b.identity and a.frames_root == b.frames_root
    assert input_identity(a) == input_identity(b)
    [c], _ = _done(other, [(1, 5)], tmp_path / "c")
    assert c.identity != a.identity and input_identity(c) != input_identity(a)


@pytest.mark.logic
def test_a_clip_is_on_its_own_clock_and_its_start_follows_the_parents(tmp_path: Path) -> None:
    """The clip's clock is its identity; its absolute start is the parent's plus its first frame's instant."""
    video = _video()
    on = Video.model_validate(video.model_dump() | {"anchor": {"clock_id": "mine", "absolute_start_ns": 1_000}})
    for parent, absolute in ((video, None), (on, 1_000)):
        [clip], extents = _done(parent, [(2, 6)], tmp_path / str(absolute))
        assert clip.anchor.clock_id == clip.identity
        assert clip.anchor.absolute_start_ns == (None if absolute is None else absolute + int(extents.start_ns[0]))


@pytest.mark.logic
def test_extents_run_from_the_first_frame_to_the_frame_after_the_last(tmp_path: Path) -> None:
    """The last clip's extent ends at the video's end, and a span between frames takes the frames at or after it."""
    video = _video()
    [result] = _cut(video, _spans((2, 6), (6, 10), video=video), tmp_path)
    extents = from_wire_form(result["outputs"]["extents"])
    assert isinstance(extents, Intervals)
    assert extents.start_ns.tolist() == [2 * STEP, 6 * STEP] and extents.end_ns.tolist() == [6 * STEP, 10 * STEP]
    assert extents.clock_id == video.anchor.clock_id and extents.time_step_ns == STEP
    off = wire_form(
        Intervals(
            start_ns=[STEP // 2], end_ns=[3 * STEP + 1], label=numpy.array([7]), clock_id=video.anchor.clock_id,
            time_step_ns=STEP,
        )
    )  # fmt: skip
    [shifted] = _cut(video, off, tmp_path / "off")
    shifted_extents = from_wire_form(shifted["outputs"]["extents"])
    assert isinstance(shifted_extents, Intervals)
    assert shifted_extents.start_ns.tolist() == [STEP] and shifted_extents.end_ns.tolist() == [4 * STEP]
    assert shifted_extents.label.tolist() == [7]


@pytest.mark.logic
def test_pad_widens_each_span_and_stops_at_the_video(tmp_path: Path) -> None:
    """A pad of two frames widens both sides, and the first and last clips stop at the video's ends."""
    video = _video()
    pad = 2 * STEP / NS
    clips, extents = _done(video, [(0, 3), (4, 8), (8, 10)], tmp_path, pad_s=pad)
    assert extents.start_ns.tolist() == [0, 2 * STEP, 6 * STEP]
    assert extents.end_ns.tolist() == [5 * STEP, FRAMES * STEP - 0, FRAMES * STEP]
    assert clips[1].frames_root == _root(video, 2, 10)


@pytest.mark.logic
def test_crop_then_place_round_trips_video_times(tmp_path: Path) -> None:
    """Results timed on each clip's own clock, placed by the extents, are on the video's clock at the frames' times."""
    video = _video()
    clips, extents = _done(video, [(1, 4), (6, 10)], tmp_path)
    per_clip = [(3, STEP), (4, STEP)]
    elements = [
        Intervals(
            start_ns=numpy.arange(n) * step, end_ns=numpy.arange(1, n + 1) * step, label=numpy.arange(n),
            clock_id=clip.anchor.clock_id, time_step_ns=step,
        )
        for clip, (n, step) in zip(clips, per_clip, strict=True)
    ]  # fmt: skip
    placed = place.place(elements, extents)
    assert placed.clock_id == video.anchor.clock_id
    assert placed.start_ns.tolist() == [i * STEP for i in (1, 2, 3, 6, 7, 8, 9)]


@pytest.mark.logic
def test_no_span_gives_no_clip_and_no_file(tmp_path: Path) -> None:
    """Zero spans are zero clips and zero extents, and nothing is encoded or noted."""
    video = _video()
    [result] = _cut(video, _spans(video=video), tmp_path)
    assert result["outputs"]["clips"] == [] and not list(tmp_path.iterdir()) and "notes" not in result


@pytest.mark.logic
@pytest.mark.parametrize(
    ("pair", "message"),
    [((-1, 3), "before the video"), ((5, 11), "after the video")],
)
def test_a_span_outside_the_video_is_a_content_fault(tmp_path: Path, pair: tuple[int, int], message: str) -> None:
    """A span that starts before the video or ends after it is refused, as for a series."""
    video = _video()
    [result] = _cut(video, _spans(pair, video=video), tmp_path)
    assert isinstance(result["error"], ContentFault) and message in str(result["error"])


ABSENT = {"format": "absent@1.0", "cause_class": "content", "cause": "no-frames", "source": None}


class _Gap:
    """An injected engine whose frames have a two-second gap; it writes empty files and names each clip by its range."""

    line = timeline_of([i * STEP for i in range(10)] + [60 * STEP + i * STEP for i in range(10)], None)

    def timeline(self, video: Any) -> Timeline:  # noqa: ANN401, ARG002 - the engine's interface
        return self.line

    def cut(self, video: Any, ranges: Any, paths: Any, settings: Any, line: Any) -> list[str]:  # noqa: ANN401, ARG002
        for path in paths:
            path.write_bytes(b"clip")
        return [f"{first:064x}" for first, _ in ranges]


@pytest.mark.logic
def test_a_span_with_no_frame_is_an_absent_clip_and_the_item_goes_on(tmp_path: Path) -> None:
    """Spans in a gap, between frames or empty give an `Absent("no-frames")` clip; the others are cut."""
    video = _video(frames=20)
    spans = _spans((12, 40), (2, 5), (3, 3), (60, 63), video=video)
    [result] = _cut(video, spans, tmp_path, engine=_Gap())
    assert "outputs" in result, result.get("error")
    clips = result["outputs"]["clips"]
    assert clips[0] == ABSENT and clips[2] == ABSENT
    assert clips[1]["format"] == clips[3]["format"] == "video@2.0"
    extents = from_wire_form(result["outputs"]["extents"])
    assert isinstance(extents, Intervals) and len(extents.start_ns) == 4


@pytest.mark.logic
def test_a_clip_whose_root_is_not_its_frames_is_a_content_fault_where_it_is_read(tmp_path: Path) -> None:
    """A video that states a root other than its frames' is refused by the worker that reads it, a true one is read."""
    video = _video()
    [made], _ = _done(video, [(2, 6)], tmp_path / "cut")
    stamp = video_io.stamp(made.source)
    clip = Video(source=made.source, stamp=stamp, anchor=made.anchor, frames_root=made.frames_root)
    state = windows_video.load({"stub": True})
    windows: dict[str, Any] = {
        "length_s": 0.1,
        "hop_s": None,
        "tail": "pin",
        "min_tail_s": 0.0,
        "align": "time",
        "backend_params": {},
    }

    def read(clip: Video) -> dict[str, Any]:
        [result] = windows_video.handle(state, [{"id": "a", "inputs": {"series": wire_form(clip)}}], windows)
        return result

    assert "outputs" in read(clip)
    lying = Video(source=clip.source, stamp=stamp, anchor=clip.anchor, frames_root="cd" * 32)
    assert isinstance(read(lying)["error"], ContentFault) and "frames" in str(read(lying)["error"])


@pytest.mark.logic
def test_spans_on_another_clock_are_a_content_fault(tmp_path: Path) -> None:
    """Spans on a clock that is neither the video's anchor nor its identity are refused."""
    video = _video()
    [result] = _cut(video, _spans((0, 3), clock="elsewhere"), tmp_path)
    assert isinstance(result["error"], ContentFault) and "elsewhere" in str(result["error"])
    [on_identity] = _cut(video, _spans((0, 3), clock=video.identity), tmp_path / "i")
    assert "outputs" in on_identity


@pytest.mark.logic
def test_a_rewritten_video_is_refused_before_it_is_read(tmp_path: Path) -> None:
    """A file that differs from its stamp is a content fault, and nothing is written."""
    (tmp_path / "in").mkdir()
    video = synth_video(tmp_path / "in" / "a.avi", frames=FRAMES)
    write_avi(Path(video.source), frames=FRAMES + 1)
    [result] = _cut(video, _spans((0, 3), video=video), tmp_path / "out")
    assert isinstance(result["error"], ContentFault) and "changed" in str(result["error"])


@pytest.mark.logic
def test_the_encode_is_a_note_of_the_result_and_its_settings_shape_the_clip(tmp_path: Path) -> None:
    """The result names the encoder and mode, and a different setting makes a different file for the same frames."""
    video = _video()
    [result] = _cut(video, _spans((2, 6), video=video), tmp_path / "a")
    assert result["notes"] == [{"mode": "encode", "encoder": "libx264"}]
    settings = crop_pyav_backend.packaged_settings().model_dump()
    settings["encode"]["crf"] += 1
    state = crop_video.load({"stub": True})
    params = _params(tmp_path / "b")
    params["backend_params"] = {"settings": settings}
    [other] = crop_video.handle(
        state, [{"id": "a", "inputs": {"series": wire_form(video), "spans": _spans((2, 6), video=video)}}], params
    )
    [first] = result["outputs"]["clips"]
    [second] = other["outputs"]["clips"]
    assert first["stamp"]["content"] != second["stamp"]["content"] and first["frames_root"] == second["frames_root"]


@pytest.mark.logic
def test_the_clips_of_an_item_are_named_by_it_and_a_fault_leaves_the_others_alone(tmp_path: Path) -> None:
    """Each item's files are its own, and a failed item does not change its batch-mates' clips."""
    video = _video()
    items = [
        {"id": name, "inputs": {"series": wire_form(video), "spans": _spans((0, 3), (3, 6), video=video)}}
        for name in "abc"
    ]
    state = crop_video.load({"stub": True})
    clean = crop_video.handle(state, items, _params(tmp_path / "clean"))
    faulted = crop_video.handle(state, items, {**_params(tmp_path / "fault"), FAULT_KEY: {"fail_items": ["b"]}})
    assert isinstance(faulted[1]["error"], ContentFault)
    names = {Path(c["source"]).name for r in clean for c in r["outputs"]["clips"]}
    assert len(names) == 6
    for mine, theirs in ((clean[0], faulted[0]), (clean[2], faulted[2])):
        assert [c["frames_root"] for c in mine["outputs"]["clips"]] == [
            c["frames_root"] for c in theirs["outputs"]["clips"]
        ]


@pytest.mark.logic
def test_batch_invariant_pyav_crop(tmp_path: Path) -> None:
    """Each item's clips are the same alone as in a batch of videos of other lengths."""
    videos = [_video(frames=n, seed=n, tag="b") for n in (6, 9, 12, 25)]
    items = [
        {"id": str(v.stamp.size), "inputs": {"series": wire_form(v), "spans": _spans((1, 4), (4, 6), video=v)}}
        for v in videos
    ]
    state = crop_video.load({"stub": True})
    alone = [crop_video.handle(state, [item], _params(tmp_path / "alone"))[0] for item in items]
    batched = crop_video.handle(state, items, _params(tmp_path / "batch"))
    for one, many in zip(alone, batched, strict=True):
        assert [c["frames_root"] for c in one["outputs"]["clips"]] == [
            c["frames_root"] for c in many["outputs"]["clips"]
        ]
        assert one["outputs"]["extents"]["end_ns"].tolist() == many["outputs"]["extents"]["end_ns"].tolist()


@pytest.mark.logic
def test_the_numpy_backend_refuses_a_video_and_names_the_backend_that_takes_it() -> None:
    """A video reaching the host backend is an unsupported input whose message names `pyav`."""
    video = _video()
    item = {"id": "a", "inputs": {"series": wire_form(video), "spans": _spans((0, 3), video=video)}}
    [result] = cr.handle(None, [item], {"pad_s": 0.0, "backend_params": {}})
    assert isinstance(result["error"], UnsupportedInput) and "pyav" in str(result["error"])


@pytest.mark.logic
def test_the_declaration_cuts_a_series_or_a_video_and_the_clips_are_like_the_input() -> None:
    """`series` takes either; the clips are `like` it; only the `pyav` backend reads a video, with its settings."""
    task = REGISTRY.spec("signal.crop")
    assert (task.inputs["series"], task.outputs["clips"], dict(task.like)) == (
        "Sequenced",
        "list[Sequenced]",
        {"clips": "series"},
    )
    backends = {b.name: b for b in REGISTRY.backends("signal.crop")}
    assert dict(backends["pyav"].input_types) == {"series": "Video"} and not backends["numpy"].input_types
    params = backends["pyav"].params()
    assert isinstance(params, crop_pyav_backend.CropVideoParams)
    assert params.settings == crop_pyav_backend.packaged_settings()
    assert isinstance(Audio.from_array(numpy.zeros((1, 4), dtype=numpy.float32), 8000.0), Audio)


@pytest.mark.logic
def test_the_settings_are_a_validated_document() -> None:
    """The packaged settings validate, and a document that is another format or lacks a setting is refused."""
    with pytest.raises(ValueError, match="crf"):
        crop_pyav_backend.CropVideoSettings.model_validate(
            {"encode": {"preset": "x", "threads": 1, "ticks_per_second": 1}}
        )
    assert crop_pyav_backend.packaged_settings().encode.ticks_per_second == 90_000


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith("signal.crop/pyav::")
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The backend satisfies the generated contract."""
    case()


@pytest.mark.logic
def test_a_video_whose_frames_fall_in_one_grid_cell_is_refused_with_the_grid_and_the_rate(tmp_path: Path) -> None:
    """Frames under a millisecond apart (2000 fps) cannot be timed on the grid clips use: a typed refusal names both."""

    class _Fast:
        line = timeline_of([i * 500_000 for i in range(40)], None)

        def timeline(self, video: Any) -> Timeline:  # noqa: ANN401, ARG002 - the engine's interface
            return self.line

    video = _video()
    [result] = _cut(video, _spans((0, 1), video=video), tmp_path, engine=_Fast())
    error = result["error"]
    assert isinstance(error, UnsupportedInput) and "1000000 ns" in str(error) and "2000 fps" in str(error)
