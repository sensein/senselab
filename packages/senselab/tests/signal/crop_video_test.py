"""`signal.crop` over a `Video`: clips that are a span of their source, identified by its frames, on their own clock."""

from pathlib import Path
from typing import Any

import numpy
import pytest
from senselab.multimodal.frames import FrameDigest, StubFrames, Timeline, timeline_of
from senselab.multimodal.tasks.demux import pyav as demux
from senselab.signal.tasks import crop as cr
from senselab.signal.tasks import (
    crop_pyav_backend,  # noqa: F401 - declares the backend
    crop_video,
    place,
    windows_video,
)
from senselab_core.kernel.content import input_identity
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.media import Video
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime import video_io
from senselab_core.runtime.execution.outputs import presented
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.clock_samples import stored_clocks
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.synth_video import AVI_FPS, scratch_directory, synth_video, write_avi
from senselab_worker.fake import FAULT_KEY
from senselab_worker.faults import ContentFault, UnsupportedInput
from senselab_worker.units import frame_at

NS = 1_000_000_000
STEP = NS // AVI_FPS
FRAMES = 10
LOCK_RECORDS = packaged_lock_records("senselab")
SEED_SHIFT = 14
"""The gradient of a frame is `7 * index + seed` (`synth_video`), so frame `i` of seed 14 is frame `i + 2` of seed 0."""
WINDOWS: dict[str, Any] = {
    "length_s": 0.1,
    "hop_s": None,
    "tail": "pin",
    "min_tail_s": 0.0,
    "align": "time",
    "backend_params": {},
}
ABSENT = {"format": "absent@1.0", "cause_class": "content", "cause": "no-frames", "source": None}


def _video(frames: int = FRAMES, seed: int = 0, tag: str = "c") -> Video:
    return synth_video(scratch_directory() / f"{tag}-{frames}-{seed}.avi", frames=frames, seed=seed)


def _anchored(video: Video, absolute: int) -> Video:
    return Video.model_validate(video.model_dump() | {"anchor": {"clock_id": "mine", "absolute_start_ns": absolute}})


def _spans(*pairs: tuple[int, int], video: Video | None = None) -> dict[str, Any]:
    """The wire form of spans of `(first frame, stop frame)` pairs on the video's clock (`x` with no video)."""
    on = video.anchor.clock_id if video else "x"
    return wire_form(
        Intervals(
            start_ns=numpy.array([a * STEP for a, _ in pairs], dtype=numpy.int64),
            end_ns=numpy.array([b * STEP for _, b in pairs], dtype=numpy.int64),
            label=numpy.arange(len(pairs)),
            clock_id=on,
            time_step_ns=STEP,
        )
    )


def _params(**more: Any) -> dict[str, Any]:  # noqa: ANN401 - a param
    return {"pad_s": 0.0, "backend_params": {}, **more}


def _cut(
    video: Video,
    spans: dict[str, Any],
    engine: Any = None,  # noqa: ANN401 - an injected engine
    **more: Any,  # noqa: ANN401
) -> list[dict[str, Any]]:
    state = crop_video.load({"stub": True}) if engine is None else engine
    item = {"id": "a", "inputs": {"series": wire_form(video), "spans": spans}}
    return crop_video.handle(state, [item], _params(**more))


def _done(video: Video, pairs: list[tuple[int, int]], **more: Any) -> tuple[list[Video], Intervals]:  # noqa: ANN401
    """The clips, stamped over their source as the host binds them, and the extents."""
    [result] = _cut(video, _spans(*pairs, video=video), **more)
    assert "outputs" in result, result.get("error")
    clips = [from_wire_form(c) for c in result["outputs"]["clips"]]
    extents = from_wire_form(result["outputs"]["extents"])
    assert all(isinstance(c, Video) and c.stamp.mtime_ns == 0 for c in clips) and isinstance(extents, Intervals)
    held = [c.model_copy(update={"stamp": video_io.stamp(c.source)}) for c in clips if isinstance(c, Video)]
    return held, extents


def _root(video: Video, first: int, stop: int) -> str:
    """The root of frames `[first, stop)` of the AVI `video`, its span ending at frame `stop`, digested here."""
    frames = StubFrames.read(Path(video.source).read_bytes())[1][first:stop]
    digest = FrameDigest(first * STEP)
    for i, pixels in enumerate(frames):
        digest.frame("bgr24", (pixels.shape[1], pixels.shape[0]), (first + i) * STEP, pixels)
    return digest.finish(stop * STEP)


def _windows(clip: Video, state: Any = None) -> dict[str, Any]:  # noqa: ANN401 - an injected engine
    engine = windows_video.load({"stub": True}) if state is None else state
    [result] = windows_video.handle(engine, [{"id": "a", "inputs": {"series": wire_form(clip)}}], WINDOWS)
    return result


@pytest.mark.logic
def test_video_crop_keeps_class() -> None:
    """One clip per span, in span order, each a `Video` over the source file with its span on the source's clock."""
    video = _video()
    clips, extents = _done(video, [(0, 3), (3, 7), (7, 10)])
    assert [type(c) for c in clips] == [Video] * 3 and len(extents.start_ns) == 3
    assert all(c.source == video.source and c.stamp == video.stamp for c in clips)
    spans = [(c.span.start_ns, c.span.end_ns) for c in clips if c.span is not None]
    assert spans == [(0, 3 * STEP), (3 * STEP, 7 * STEP), (7 * STEP, 10 * STEP)]


@pytest.mark.logic
def test_a_clips_root_is_the_digest_of_the_sources_frames_over_the_span() -> None:
    """A clip's root and identity are those of the source's frames in its span, digested apart from the worker."""
    video = _video()
    clips, _ = _done(video, [(2, 6), (6, 9)])
    for clip, (first, stop) in zip(clips, [(2, 6), (6, 9)], strict=True):
        root = _root(video, first, stop)
        assert clip.frames_root == root and clip.identity == Video.identity_of("", root)
        assert clip.identity != Video.identity_of(clip.stamp.content)


@pytest.mark.logic
def test_crop_writes_no_file(tmp_path: Path) -> None:
    """A crop is sent no output directory and writes nothing: a clip is its source and a span."""
    (tmp_path / "in").mkdir()
    video = synth_video(tmp_path / "in" / "a.avi", frames=FRAMES)
    before = sorted(tmp_path.rglob("*"))
    [result] = _cut(video, _spans((0, 3), (3, 6), video=video))
    assert "outputs" in result, result.get("error")
    assert sorted(tmp_path.rglob("*")) == before and "notes" not in result


@pytest.mark.logic
def test_equal_frames_from_two_containers_share_one_job() -> None:
    """Clips of equal frames cut from two files are one value: one identity, so the one key of one job."""
    one, other = _video(seed=0, tag="one"), _video(seed=SEED_SHIFT, tag="two")
    assert one.identity != other.identity
    [a], _ = _done(one, [(2, 6)])
    [b], _ = _done(other, [(0, 4)])
    assert a.source != b.source
    assert a.identity == b.identity and a.frames_root == b.frames_root
    assert input_identity(a) == input_identity(b)
    [c], _ = _done(other, [(1, 5)])
    assert c.identity != a.identity and input_identity(c) != input_identity(a)


@pytest.mark.logic
def test_crop_of_a_clip_equals_a_direct_crop() -> None:
    """Spans on a clip's clock cut the same span of the source, so the same clip, as the matching direct spans."""
    video = _anchored(_video(frames=20), 1_000)
    [clip], _ = _done(video, [(4, 16)])
    nested, nested_extents = _done(clip, [(2, 5), (9, 12)])
    direct, _ = _done(video, [(6, 9), (13, 16)])
    for a, b in zip(nested, direct, strict=True):
        assert (a.source, a.span, a.frames_root, a.identity) == (b.source, b.span, b.frames_root, b.identity)
        assert a.anchor == b.anchor
    assert nested_extents.clock_id == clip.anchor.clock_id
    assert nested_extents.start_ns.tolist() == [2 * STEP, 9 * STEP]


@pytest.mark.logic
def test_windows_over_a_clip_are_on_its_clock_over_its_length() -> None:
    """A clip's windows plan over its own frames, from zero to its length, on its clock."""
    [clip], _ = _done(_video(frames=20), [(4, 9)])
    result = _windows(clip)
    assert "outputs" in result, result.get("error")
    windows = from_wire_form(result["outputs"]["windows"])
    assert isinstance(windows, Intervals) and windows.clock_id == clip.identity
    assert windows.start_ns[0] == 0 and windows.end_ns[-1] == 5 * STEP and windows.time_step_ns == STEP


@pytest.mark.logic
def test_windows_over_a_clip_read_only_the_span() -> None:
    """The engine is asked for the frames of the clip's span alone, never for the whole source."""
    [clip], _ = _done(_video(frames=20), [(4, 9)])
    asked: list[tuple[int, int]] = []

    class _Counting(StubFrames):
        def frames(self, data: bytes, start_ns: int, end_ns: int) -> Any:  # noqa: ANN401 - the frames
            asked.append((start_ns, end_ns))
            return super().frames(data, start_ns, end_ns)

    assert "outputs" in _windows(clip, _Counting())
    assert asked == [(4 * STEP, 9 * STEP)]


@pytest.mark.logic
def test_a_clip_whose_root_is_not_its_frames_is_a_content_fault_where_it_is_read() -> None:
    """A clip that states a root other than its span's frames' is refused by the worker that reads it."""
    [clip], _ = _done(_video(), [(2, 6)])
    assert "outputs" in _windows(clip)
    lying = Video.model_validate(clip.model_dump() | {"frames_root": "cd" * 32, "identity": None})
    moved = Video.model_validate(clip.model_dump() | {"span": {"start_ns": 3 * STEP, "end_ns": 6 * STEP}})
    for forged in (lying, moved):
        error = _windows(forged)["error"]
        assert isinstance(error, ContentFault) and "frames root" in str(error)


@pytest.mark.logic
def test_a_clip_is_on_its_own_clock_and_its_start_follows_the_parents() -> None:
    """The clip's clock is its identity; its absolute start is the parent's plus its first frame's instant."""
    video = _video()
    for parent, absolute in ((video, None), (_anchored(video, 1_000), 1_000)):
        [clip], extents = _done(parent, [(2, 6)])
        assert clip.anchor.clock_id == clip.identity
        assert clip.anchor.absolute_start_ns == (None if absolute is None else absolute + int(extents.start_ns[0]))


@pytest.mark.logic
def test_extents_run_from_the_first_frame_to_the_frame_after_the_last() -> None:
    """The last clip's extent ends at the video's end, and a span between frames takes the frames at or after it."""
    video = _video()
    [result] = _cut(video, _spans((2, 6), (6, 10), video=video))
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
    [shifted] = _cut(video, off)
    shifted_extents = from_wire_form(shifted["outputs"]["extents"])
    assert isinstance(shifted_extents, Intervals)
    assert shifted_extents.start_ns.tolist() == [STEP] and shifted_extents.end_ns.tolist() == [4 * STEP]
    assert shifted_extents.label.tolist() == [7]


@pytest.mark.logic
def test_pad_widens_each_span_and_stops_at_the_video() -> None:
    """A pad of two frames widens both sides, and the first and last clips stop at the video's ends."""
    video = _video()
    clips, extents = _done(video, [(0, 3), (4, 8), (8, 10)], pad_s=2 * STEP / NS)
    assert extents.start_ns.tolist() == [0, 2 * STEP, 6 * STEP]
    assert extents.end_ns.tolist() == [5 * STEP, FRAMES * STEP, FRAMES * STEP]
    assert clips[1].frames_root == _root(video, 2, 10)


@pytest.mark.logic
def test_crop_then_place_round_trips_video_times() -> None:
    """Results timed on each clip's own clock, placed by the extents, are on the video's clock at the frames' times."""
    video = _video()
    clips, extents = _done(video, [(1, 4), (6, 10)])
    elements = [
        Intervals(
            start_ns=numpy.arange(n) * STEP, end_ns=numpy.arange(1, n + 1) * STEP, label=numpy.arange(n),
            clock_id=clip.anchor.clock_id, time_step_ns=STEP,
        )
        for clip, n in zip(clips, (3, 4), strict=True)
    ]  # fmt: skip
    placed = place.place(elements, extents)
    assert placed.clock_id == video.anchor.clock_id
    assert placed.start_ns.tolist() == [i * STEP for i in (1, 2, 3, 6, 7, 8, 9)]


@pytest.mark.logic
def test_no_span_gives_no_clip() -> None:
    """Zero spans are zero clips and zero extents."""
    video = _video()
    [result] = _cut(video, _spans(video=video))
    assert result["outputs"]["clips"] == [] and "notes" not in result


@pytest.mark.logic
@pytest.mark.parametrize(
    ("pair", "message"),
    [((-1, 3), "before the video"), ((5, 11), "after the video")],
)
def test_a_span_outside_the_video_is_a_content_fault(pair: tuple[int, int], message: str) -> None:
    """A span that starts before the video or ends after it is refused, as for a series."""
    video = _video()
    [result] = _cut(video, _spans(pair, video=video))
    assert isinstance(result["error"], ContentFault) and message in str(result["error"])


class _Gap(StubFrames):
    """The stub with a two-second gap after frame 10 of its 20 frames."""

    def read(self, data: bytes) -> tuple[Timeline, list[numpy.ndarray]]:  # type: ignore[override]
        found = StubFrames.read(data)[1]
        return timeline_of([i * STEP for i in range(10)] + [60 * STEP + i * STEP for i in range(10)], None), found


@pytest.mark.logic
def test_a_span_with_no_frame_is_an_absent_clip_and_the_item_goes_on() -> None:
    """Spans in a gap, between frames or empty give an `Absent("no-frames")` clip; the others are cut."""
    video = _video(frames=20)
    [result] = _cut(video, _spans((12, 40), (2, 5), (3, 3), (60, 63), video=video), engine=_Gap())
    assert "outputs" in result, result.get("error")
    clips = result["outputs"]["clips"]
    assert clips[0] == ABSENT and clips[2] == ABSENT
    assert clips[1]["format"] == clips[3]["format"] == "video@3.0"
    extents = from_wire_form(result["outputs"]["extents"])
    assert isinstance(extents, Intervals) and len(extents.start_ns) == 4


@pytest.mark.logic
def test_a_rewritten_video_is_refused_before_it_is_read(tmp_path: Path) -> None:
    """A file that differs from its stamp is a content fault."""
    video = synth_video(tmp_path / "a.avi", frames=FRAMES)
    write_avi(Path(video.source), frames=FRAMES + 1)
    [result] = _cut(video, _spans((0, 3), video=video))
    assert isinstance(result["error"], ContentFault) and "changed" in str(result["error"])


@pytest.mark.logic
def test_a_fault_leaves_the_other_items_clips_alone() -> None:
    """A failed item does not change its batch-mates' clips."""
    video = _video()
    items = [
        {"id": name, "inputs": {"series": wire_form(video), "spans": _spans((0, 3), (3, 6), video=video)}}
        for name in "abc"
    ]
    state = crop_video.load({"stub": True})
    clean = crop_video.handle(state, items, _params())
    faulted = crop_video.handle(state, items, _params(**{FAULT_KEY: {"fail_items": ["b"]}}))
    assert isinstance(faulted[1]["error"], ContentFault)
    for mine, theirs in ((clean[0], faulted[0]), (clean[2], faulted[2])):
        assert mine["outputs"]["clips"] == theirs["outputs"]["clips"]


@pytest.mark.logic
def test_batch_invariant_pyav_crop() -> None:
    """Each item's clips are the same alone as in a batch of videos of other lengths, whole or clips."""
    videos = [_video(frames=n, seed=n, tag="b") for n in (6, 9, 12, 25)]
    [clip], _ = _done(videos[-1], [(3, 20)])
    items = [
        {"id": str(i), "inputs": {"series": wire_form(v), "spans": _spans((1, 4), (4, 6), video=v)}}
        for i, v in enumerate([*videos, clip])
    ]
    state = crop_video.load({"stub": True})
    alone = [crop_video.handle(state, [item], _params())[0] for item in items]
    batched = crop_video.handle(state, items, _params())
    for one, many in zip(alone, batched, strict=True):
        assert one["outputs"]["clips"] == many["outputs"]["clips"]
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
    """`series` takes either; the clips are `like` it; only the `pyav` backend reads a video, and it takes no param."""
    task = REGISTRY.spec("signal.crop")
    assert (task.inputs["series"], task.outputs["clips"], dict(task.like)) == (
        "Sequenced",
        "list[Sequenced]",
        {"clips": "series"},
    )
    backends = {b.name: b for b in REGISTRY.backends("signal.crop")}
    assert dict(backends["pyav"].input_types) == {"series": "Video"} and not backends["numpy"].input_types
    assert backends["pyav"].params().model_dump() == {} and not backends["pyav"].data_sources


@pytest.mark.logic
def test_windows_then_whole_demux_then_crop_of_the_audio_gives_each_window_its_slice() -> None:
    """A clip's audio is the crop of the whole video's audio by the clip's window: one slice each, from the start."""
    video = _video(frames=20)
    [windowed] = windows_video.handle(
        windows_video.load({"stub": True}), [{"id": "a", "inputs": {"series": wire_form(video)}}], WINDOWS
    )
    windows = from_wire_form(windowed["outputs"]["windows"])
    assert isinstance(windows, Intervals) and windows.start_ns[0] == 0
    [demuxed] = demux.handle(
        demux.load({"stub": True}),
        [{"id": "a", "inputs": {"video": wire_form(video)}}],
        {"stream": None, "backend_params": {}},
    )
    audio = from_wire_form(demuxed["outputs"]["audio"])
    assert isinstance(audio, Audio) and audio.anchor == video.anchor
    inside = [i for i, e in enumerate(windows.end_ns.tolist()) if e * audio.sampling_rate <= audio.frames * NS]
    spans = windows.model_copy(update={k: getattr(windows, k)[inside] for k in ("start_ns", "end_ns", "label")})
    item = {"id": "a", "inputs": {"series": demuxed["outputs"]["audio"], "spans": wire_form(spans)}}
    [cropped] = cr.handle(None, [item], {"pad_s": 0.0, "backend_params": {}})
    assert "outputs" in cropped, cropped.get("error")
    whole = audio.read()
    for clip, start, end in zip(
        cropped["outputs"]["clips"], spans.start_ns.tolist(), spans.end_ns.tolist(), strict=True
    ):
        part = from_wire_form(clip)
        assert isinstance(part, Audio)
        first, stop = frame_at(start, audio.sampling_rate), frame_at(end, audio.sampling_rate)
        assert numpy.array_equal(part.read(), whole[:, first:stop])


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


class _Fast(StubFrames):
    """The stub with frames half a millisecond apart (2000 fps)."""

    def read(self, data: bytes) -> tuple[Timeline, list[numpy.ndarray]]:  # type: ignore[override]
        found = StubFrames.read(data)[1]
        return timeline_of([i * 500_000 for i in range(len(found))], None), found


@pytest.mark.logic
def test_a_video_whose_frames_fall_in_one_grid_cell_is_refused_with_the_grid_and_the_rate() -> None:
    """Frames under a millisecond apart (2000 fps) cannot be timed on the grid clips use: a typed refusal names both."""
    video = _video()
    spans = Intervals(
        start_ns=[0], end_ns=[1_000_000], label=numpy.array([0]), clock_id=video.anchor.clock_id, time_step_ns=500_000
    )
    [result] = _cut(video, wire_form(spans), engine=_Fast())
    error = result["error"]
    assert isinstance(error, UnsupportedInput) and "1000000 ns" in str(error) and "2000 fps" in str(error)


@pytest.mark.logic
def test_a_stored_video_clip_holds_no_absolute_start_and_records_its_offset() -> None:
    """A video's clip is stored with no start; its offset from the video's zero is recorded as a fact."""
    video = _anchored(_video(), 10**15)
    seen = presented(video, {})
    assert isinstance(seen, Video)
    [result] = _cut(seen, _spans((2, 5), video=seen))
    starts, clocks = stored_clocks(REGISTRY.spec("signal.crop"), result["outputs"], video.identity)
    assert starts == [] and [c.origin for c in clocks["clips"]] == [(video.identity, 2 * STEP)]
