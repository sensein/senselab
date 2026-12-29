"""`multimodal.demux` and its `pyav` backend: the audio of a video on the video's clock."""

import os
from fractions import Fraction
from pathlib import Path
from typing import Any, BinaryIO

import numpy
import pytest
from senselab.multimodal.tasks.demux import pyav as worker
from senselab.multimodal.tasks.demux import pyav_backend  # noqa: F401 - declares the backend
from senselab.multimodal.tasks.demux.declaration import DemuxParams
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.media import Video
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.time import TimeAnchor
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.call import RunConfig
from senselab_core.runtime.licenses import LicensePolicy, LicenseRefused, packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.synth_video import AVI_AUDIO_RATE, scratch_directory, synth_video
from senselab_worker import container
from senselab_worker.fake import FAULT_KEY
from senselab_worker.fake_av import Container, Frame, Stream, install
from senselab_worker.faults import ContentFault
from senselab_worker.units import frame_at

LOCK_RECORDS = packaged_lock_records("senselab")
RATE = float(AVI_AUDIO_RATE)
NS = 1_000_000_000
FRAMES = 5
PARAMS: dict[str, Any] = {"stream": None, "backend_params": {}}


def _video(name: str = "a", frames: int = FRAMES, *, seed: int = 0) -> Video:
    """Return a video of `frames` frames, its file kept for the process."""
    return synth_video(scratch_directory() / f"{name}-{frames}-{seed}.avi", frames=frames, seed=seed)


def _item(name: str, video: Video) -> dict[str, Any]:
    return {"id": name, "inputs": {"video": wire_form(video)}}


def _run(items: list[dict[str, Any]], *, faults: dict[str, Any] | None = None, **params: Any) -> Any:  # noqa: ANN401
    state = worker.load({"stub": True})
    return worker.handle(state, items, {**PARAMS, **params, **({FAULT_KEY: faults} if faults else {})})


def _audio(result: dict[str, Any]) -> Audio:
    out = from_wire_form(result["outputs"]["audio"])
    assert isinstance(out, Audio)
    return out


@pytest.mark.logic
def test_demux_audio_shares_video_clock() -> None:
    """The audio is on the video's clock: its anchor is the video's, whatever clock the video is on."""
    on_identity = _video()
    mine = TimeAnchor(clock_id="mine", absolute_start_ns=1_700_000_000_000_000_000)
    elsewhere = Video.model_validate(on_identity.model_dump() | {"anchor": mine})
    for video in (on_identity, elsewhere):
        audio = _audio(_run([_item("a", video)])[0])
        assert audio.anchor == video.anchor


@pytest.mark.logic
def test_the_stub_audio_is_float32_full_scale() -> None:
    """The audio is float32 full scale in its channels, and the stub gives mono."""
    audio = _audio(_run([_item("a", _video())])[0])
    assert audio.group.data is not None and audio.group.data.dtype == numpy.float32 and audio.group.data.shape[0] == 1
    assert [c.type for c in audio.channels] == ["audio"] and audio.channels[0].units == "FS"


@pytest.mark.logic
@pytest.mark.parametrize(("offset_ns", "samples"), [(62_500, 0), (187_500, 2), (312_500, 2), (437_500, 4)])
def test_the_offset_in_samples_rounds_half_to_even(offset_ns: int, samples: int) -> None:
    """An offset between two samples rounds to the nearer; half a sample rounds to the even count."""
    assert worker.leading_samples(offset_ns, RATE) == samples


@pytest.mark.logic
def test_batch_invariant_pyav() -> None:
    """Each item's audio is the same alone as in a batch of videos of mixed lengths."""
    items = [_item(f"i{n}", _video("b", frames=2 + n, seed=n)) for n in range(4)]
    batched = _run(items)
    assert len({_audio(r).frames for r in batched}) > 1
    for item, many in zip(items, batched, strict=True):
        assert _audio(_run([item])[0]) == _audio(many)


@pytest.mark.logic
def test_a_fault_on_one_item_leaves_the_others() -> None:
    """An injected content fault is that item's typed error and nothing else's."""
    items = [_item(n, _video("c", frames=2 + i)) for i, n in enumerate("abc")]
    results = _run(items, faults={"fail_items": ["b"]})
    assert [("error" in r) for r in results] == [False, True, False]
    assert isinstance(results[1]["error"], ContentFault)


@pytest.mark.logic
def test_a_backend_param_or_a_model_is_refused() -> None:
    """The backend has no params and loads no model."""
    with pytest.raises(ValueError, match="backend params"):
        _run([_item("a", _video())], backend_params={"x": 1})
    with pytest.raises(ValueError, match="loads no model"):
        worker.load({"stub": True, "model": {"id": "m"}})
    with pytest.raises(ValueError, match="init takes only"):
        worker.load({"stub": True, "x": 1})


@pytest.mark.logic
def test_the_stub_audio_depends_on_the_file_not_the_path(tmp_path: Path) -> None:
    """One file's bytes at two paths give one audio; other bytes give other audio."""
    one = _video("x", frames=3)
    other_path = tmp_path / "copy.avi"
    other_path.write_bytes(Path(one.source).read_bytes())
    copy = Video.model_validate(one.model_dump() | {"source": str(other_path)})
    other = _video("y", frames=3, seed=1)
    a, b, c = (_audio(_run([_item("i", v)])[0]).read() for v in (one, copy, other))
    assert numpy.array_equal(a, b) and not numpy.array_equal(a, c)


class _Fake:
    """Stands in for the container reader: what the file holds, and what the decoder was handed."""

    def __init__(
        self, streams: list[dict[str, Any]], samples: numpy.ndarray, first_ns: int | None = None, rate: float = RATE
    ) -> None:
        self.streams, self.samples, self.first_ns, self.rate = streams, samples, first_ns, rate
        self.decoded: list[int] = []
        self.read_bytes: list[bytes] = []
        self.windows: list[tuple[int, int]] = []

    def probe(self, source: BinaryIO) -> list[dict[str, Any]]:
        return self.streams

    def decode_audio(self, source: BinaryIO, index: int, window: container.Window) -> container.Decoded:
        self.decoded.append(index)
        self.read_bytes.append(source.read())
        self.windows.append(window(self.first_ns))
        low, high = self.windows[-1]
        return container.Decoded(self.samples[:, low:high], self.rate, self.first_ns)


def _plain(video_start: int = 0, audio_start: int = 0, audio_index: int = 1) -> list[dict[str, Any]]:
    video = {
        "kind": "video", "index": 0, "codec": "c", "start_ns": video_start, "duration_ns": None,
        "width": 16, "height": 16, "frame_rate": 25.0, "frames": None,
    }  # fmt: skip
    audio = {
        "kind": "audio", "index": audio_index, "codec": "c", "start_ns": audio_start, "duration_ns": None,
        "sampling_rate": RATE, "channels": 1,
    }  # fmt: skip
    return [video, audio]


def _real(fake: _Fake) -> Any:  # noqa: ANN401 - the loaded state
    return worker.State(worker.PyAvEngine(fake.probe, fake.decode_audio, lambda _source: []))


def _handle(state: Any, video: Video, **params: Any) -> list[dict[str, Any]]:  # noqa: ANN401 - the loaded state
    results: list[dict[str, Any]] = worker.handle(state, [_item("a", video)], {**PARAMS, **params})
    return results


def _samples(n: int = 40) -> numpy.ndarray:
    return numpy.arange(1, n + 1, dtype=numpy.float32).reshape(1, n)


@pytest.mark.logic
def test_the_real_engine_decodes_the_first_audio_stream_through_the_checked_file() -> None:
    """The decoder is handed a file that serves the stamped bytes and the stream's index.

    The first audio stream's samples are the audio, padded for its offset from the container's start.
    """
    video = _video()
    fake = _Fake(_plain(audio_start=NS // 4), _samples())
    audio = _audio(_handle(_real(fake), video)[0])
    pad = round(RATE / 4)
    assert fake.decoded == [1] and fake.read_bytes == [Path(video.source).read_bytes()]
    assert audio.frames == pad + 40 and not numpy.any(audio.read()[:, :pad])
    assert numpy.array_equal(audio.read()[:, pad:], _samples())


@pytest.mark.logic
def test_the_container_starts_at_its_earliest_stream() -> None:
    """The offset is the audio's start less the earliest stream's start, on a container that does not start at zero."""
    fake = _Fake(_plain(video_start=NS, audio_start=NS + NS // 5), _samples())
    assert _audio(_handle(_real(fake), _video())[0]).frames == 40 + round(RATE / 5)


@pytest.mark.logic
def test_audio_that_starts_before_the_video_is_not_padded() -> None:
    """When the video starts later than the audio the container starts at the audio: nothing is added."""
    fake = _Fake(_plain(video_start=NS // 2, audio_start=0), _samples())
    assert _audio(_handle(_real(fake), _video())[0]).frames == 40


@pytest.mark.logic
def test_the_pad_is_anchored_on_the_first_decoded_timestamp() -> None:
    """A stream whose first decoded frame is later than its start is padded to where the samples are."""
    fake = _Fake(_plain(), _samples(), first_ns=NS // 8)
    assert _audio(_handle(_real(fake), _video())[0]).frames == 40 + round(RATE / 8)


@pytest.mark.logic
def test_audio_whose_first_pcm_follows_its_declared_start_is_placed_at_the_first_pcm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Vorbis in WebM declares start 0 and decodes from 3 ms: the audio sits 3 ms in, where the video starts."""
    streams = [Stream(0, "video"), Stream(1, "audio", sample_rate=int(RATE))]
    frame = Frame(3, samples=40, time_base=Fraction(1, 1000), rate=int(RATE))
    install(monkeypatch, Container(streams, [frame]))
    fake = _Fake(_plain(video_start=NS // 1000 * 3, audio_start=0), _samples())
    audio = _audio(worker.handle(worker.State(worker.PyAvEngine(fake.probe)), [_item("a", _video())], PARAMS)[0])
    pad = round(RATE * 3 / 1000)
    assert audio.frames == pad + 40 and not numpy.any(audio.read()[:, :pad])
    assert numpy.all(audio.read()[:, pad:] == frame.value)


@pytest.mark.logic
def test_no_video_frame_is_decoded(monkeypatch: pytest.MonkeyPatch) -> None:
    """The streams are told from the container's header, so the video costs no decode."""

    class Sealed(Container):
        def decode(self, stream: Stream) -> Any:  # noqa: ANN401 - the frames
            assert stream.type == "audio"
            return super().decode(stream)

    streams = [Stream(0, "video", width=16, height=16), Stream(1, "audio", sample_rate=int(RATE))]
    install(monkeypatch, Sealed(streams, [Frame(0, samples=40, rate=int(RATE), time_base=Fraction(1, int(RATE)))]))
    result = worker.handle(worker.State(worker.PyAvEngine()), [_item("a", _video())], PARAMS)[0]
    assert _audio(result).frames == 40


@pytest.mark.logic
def test_samples_before_the_containers_start_are_dropped() -> None:
    """A first frame earlier than the container's start (an encoder's priming) loses the samples before it."""
    fake = _Fake(_plain(), _samples(), first_ns=-1_000_000)
    audio = _audio(_handle(_real(fake), _video())[0])
    assert audio.frames == 32 and numpy.array_equal(audio.read(), _samples()[:, 8:])


@pytest.mark.logic
def test_the_stream_param_chooses_the_audio_stream() -> None:
    """`stream` names an audio stream by its index in the container; one that is not audio is a content fault."""
    video = _video()
    streams = [*_plain(), {**_plain()[1], "index": 2}]
    fake = _Fake(streams, numpy.zeros((1, 8), dtype=numpy.float32))
    state = _real(fake)
    assert "outputs" in _handle(state, video, stream=2)[0] and fake.decoded == [2]
    for wrong in (0, 7):
        error = _handle(state, video, stream=wrong)[0]["error"]
        assert isinstance(error, ContentFault) and "audio stream" in str(error)


@pytest.mark.logic
@pytest.mark.parametrize("cover", [False, True])
def test_the_result_says_which_stream_was_read_and_by_what(cover: bool) -> None:  # noqa: FBT001 - a case
    """The note has the stream's index in the file, whether there is a picture other than a cover, and the decoder."""
    video, audio = _plain()
    fake = _Fake([{**video, "cover": cover}, audio, {**audio, "index": 2}], _samples())
    engine = worker.PyAvEngine(fake.probe, fake.decode_audio, version="1.2")
    items = [_item("a", _video()), _item("b", _video("b"))]
    for stream, read in ((None, 1), (2, 2)):
        results = worker.handle(worker.State(engine), items, {**PARAMS, "stream": stream})
        note = {"stream": read, "picture": not cover, "decoder": "PyAV", "version": "1.2"}
        assert [r["notes"] for r in results] == [[note], [note]]


@pytest.mark.logic
def test_a_video_with_no_audio_has_an_absent_audio() -> None:
    """A container with no audio stream gives an `Absent` audio (`no-audio`), decoding nothing and making up nothing."""
    fake = _Fake(_plain()[:1], numpy.zeros((1, 8), dtype=numpy.float32))
    [result] = _handle(_real(fake), _video())
    assert result == {"outputs": {"audio": worker.NO_AUDIO}} and fake.decoded == []


@pytest.mark.logic
def test_a_stream_named_in_a_video_with_no_audio_is_a_content_fault() -> None:
    """Naming a stream of a video with no audio stream is still a fault: the stream asked for does not exist."""
    fake = _Fake(_plain()[:1], numpy.zeros((1, 8), dtype=numpy.float32))
    error = _handle(_real(fake), _video(), stream=1)[0]["error"]
    assert isinstance(error, ContentFault) and "not an audio stream" in str(error)


@pytest.mark.logic
def test_a_rewritten_file_is_a_content_fault_and_none_of_it_is_served() -> None:
    """A file that differs from its stamp is a content fault.

    A rewritten chunk is never served to the decoder, and a file of another size is never opened by it.
    """
    fake = _Fake(_plain(), numpy.zeros((1, 8), dtype=numpy.float32))
    state = _real(fake)
    video = _video("w", frames=4)
    path = Path(video.source)
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0xFF
    stamped = path.stat()
    path.write_bytes(bytes(data))
    os.utime(path, ns=(stamped.st_atime_ns, stamped.st_mtime_ns))
    error = _handle(state, video)[0]["error"]
    assert isinstance(error, ContentFault) and "changed since it was opened" in str(error)
    path.write_bytes(bytes(data) + b"x")
    error = _handle(state, video)[0]["error"]
    assert isinstance(error, ContentFault) and "changed since it was opened" in str(error)
    assert fake.read_bytes == [b""]


@pytest.mark.logic
def test_a_missing_file_is_a_content_fault() -> None:
    """A path that is gone is the item's content fault, as a stale file is."""
    fake = _Fake(_plain(), numpy.zeros((1, 8), dtype=numpy.float32))
    video = _video("m", frames=3)
    Path(video.source).unlink()
    error = _handle(_real(fake), video)[0]["error"]
    assert isinstance(error, ContentFault) and "cannot be read" in str(error)


@pytest.mark.logic
def test_the_declaration() -> None:
    """`multimodal.demux` takes a video and gives audio; `pyav` runs in its own env, on the CPU, batch invariant."""
    task = {t.name: t for t in REGISTRY.tasks()}["multimodal.demux"]
    assert dict(task.inputs) == {"video": "Video"} and dict(task.outputs) == {"audio": "Audio"}
    assert DemuxParams().stream is None and task.kind == "transform"
    [backend] = REGISTRY.backends("multimodal.demux")
    assert (backend.name, backend.env.kind, backend.env.name) == ("pyav", "isolated", "av")
    assert backend.batch_invariant and backend.devices == ("cpu",) and backend.models == ()
    assert backend.worker == worker.WORKER_MODULE


@pytest.mark.logic
def test_the_run_time_license_carries_the_bundled_gpl() -> None:
    """The backend's env license is the lock's packages and the libraries its wheel bundles, so it is copyleft."""
    [backend] = REGISTRY.backends("multimodal.demux")
    from senselab_core.runtime.licenses import backend_license  # noqa: PLC0415 - one use

    record = backend_license(backend, LOCK_RECORDS(backend))
    assert (
        record.copyleft == "strong" and "GPL-2.0-only" in record.expression and "GPL-2.0-or-later" in record.expression
    )


@pytest.mark.logic
def test_a_policy_without_the_gpl_refuses_the_backend_before_it_runs(tmp_path: Path) -> None:
    """A run that refuses the GPL ids is refused `multimodal.demux/pyav` before anything runs."""
    import senselab as sl  # noqa: PLC0415 - one use

    video = _video("p", frames=3)
    refusing = RunConfig(licenses=LicensePolicy(refuse=frozenset({"GPL-2.0-only", "GPL-2.0-or-later"})))
    assert (
        sl.plan(
            sl.multimodal.Demux(),
            sl.Dataset.from_records([{"id": "v", "inputs": {"video": Path(video.source)}}]),
            config=RunConfig(),
        )
        is not None
    )
    with pytest.warns(UserWarning, match="GPL-2.0"):
        planned = sl.plan(
            sl.multimodal.Demux(),
            sl.Dataset.from_records([{"id": "v", "inputs": {"video": Path(video.source)}}]),
            config=refusing,
        )
    with pytest.raises(LicenseRefused, match="GPL-2.0"):
        planned.refuse_unlicensed()


def _clip(video: Video, root: str, span: tuple[int, int]) -> Video:
    return Video.model_validate(
        video.model_dump() | {"span": {"start_ns": span[0], "end_ns": span[1]}, "frames_root": root, "identity": None}
    )


SPANS = [(0, NS // 100), (NS // 8 - 1, NS // 8 + 1), (NS // 500, NS // 250 + 77), (3_000_001, 5 * NS)]
"""Spans of the clips of 40 samples at 8 kHz: from the start, around an eighth of a second, inside, past the end."""


@pytest.mark.logic
@pytest.mark.parametrize("first_ns", [0, NS // 8, -1_000_000])
@pytest.mark.parametrize("span", SPANS)
def test_the_audio_of_a_clip_is_the_slice_of_its_sources(first_ns: int, span: tuple[int, int]) -> None:
    """It has the samples in the span, silence before a late stream among them, on the clip's own clock."""
    video = _video()
    clip = _clip(video, "ab" * 32, span)
    fake = _Fake(_plain(), _samples(), first_ns=first_ns)
    whole = _audio(_handle(_real(fake), video)[0]).read()
    low, high = (frame_at(t, RATE) for t in span)
    [result] = _handle(_real(fake), clip)
    if low >= whole.shape[1]:
        assert result["outputs"]["audio"] == worker.NO_AUDIO
        return
    audio = _audio(result)
    assert numpy.array_equal(audio.read(), whole[:, low:high]) and audio.anchor == clip.anchor


@pytest.mark.logic
def test_the_decoder_is_asked_for_the_samples_of_the_clip_alone() -> None:
    """The window is the clip's span on the stream: the source's sound before and after it is not held."""
    fake = _Fake(_plain(), _samples(400), first_ns=NS // 100)
    _handle(_real(fake), _clip(_video(), "ab" * 32, (NS // 50, NS // 25)))
    assert fake.windows == [(80, 240)]


@pytest.mark.logic
def test_the_stub_audio_of_a_clip_is_the_slice_of_its_sources() -> None:
    """Graphs planned on the stub see what the real engine gives."""
    video = _video("s", frames=9)
    whole = _audio(_run([_item("a", video)])[0]).read()
    clip = _clip(video, "ab" * 32, (0, NS // 1000))
    assert numpy.array_equal(_audio(_run([_item("a", clip)])[0]).read(), whole[:, :8])


@pytest.mark.logic
def test_a_clip_of_a_video_with_no_audio_has_an_absent_audio() -> None:
    """The clip's source has no audio stream."""
    [result] = _handle(_real(_Fake(_plain()[:1], _samples())), _clip(_video(), "ab" * 32, (0, NS)))
    assert result["outputs"]["audio"] == worker.NO_AUDIO


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("pyav::", "multimodal.demux::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract, the worker running on its load stub."""
    case()
