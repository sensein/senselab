"""`multimodal.demux` and its `pyav` backend: the audio of a video on the video's clock."""

import os
from pathlib import Path
from typing import Any

import numpy
import pytest
from senselab.multimodal.tasks.demux import pyav as worker
from senselab.multimodal.tasks.demux import pyav_backend  # noqa: F401 - declares the backend
from senselab.multimodal.tasks.demux.declaration import DemuxParams
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.media import AudioStream, Video, VideoStream, streams_header
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.time import TimeAnchor
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.synth_video import AVI_AUDIO_RATE, avi_streams, scratch_directory, synth_video
from senselab_worker import container
from senselab_worker.fake import FAULT_KEY
from senselab_worker.faults import ContentFault

LOCK_RECORDS = packaged_lock_records("senselab")
RATE = float(AVI_AUDIO_RATE)
NS = 1_000_000_000
FRAMES = 5
PARAMS: dict[str, Any] = {"stream": None, "backend_params": {}}


def _video(
    name: str = "a", frames: int = FRAMES, *, video_start: int = 0, audio_start: int = 0, seed: int = 0
) -> Video:
    """Return a video of `frames` frames whose video and audio streams start at the given times (ns)."""
    base = synth_video(scratch_directory() / f"{name}-{frames}-{seed}.avi", frames=frames, seed=seed)
    video, audio = avi_streams(frames)
    assert isinstance(video, VideoStream) and isinstance(audio, AudioStream)
    streams = (video.model_copy(update={"start_ns": video_start}), audio.model_copy(update={"start_ns": audio_start}))
    stamp = base.stamp.model_copy(update={"header": streams_header(streams)})
    return Video.from_stamp(base.source, stamp, streams)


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
def test_the_audio_is_the_audio_stream_in_its_rate_and_channels() -> None:
    """The audio is float32 full scale in the stream's rate and channels.

    It carries no leading silence when the audio starts with the container.
    """
    audio = _audio(_run([_item("a", _video())])[0])
    assert audio.sampling_rate == RATE and audio.group.data is not None
    assert audio.group.data.dtype == numpy.float32 and audio.group.data.shape[0] == 1
    assert [c.type for c in audio.channels] == ["audio"] and audio.channels[0].units == "FS"


@pytest.mark.logic
def test_audio_that_starts_after_the_container_is_preceded_by_silence() -> None:
    """Audio starting 250 ms after the container's start has 250 ms of zeros first.

    So its sample 0 is the container's start and every later sample is at its place on the video's clock.
    """
    aligned = _audio(_run([_item("a", _video())])[0])
    late = _audio(_run([_item("b", _video(audio_start=NS // 4))])[0])
    pad = round(RATE / 4)
    assert late.frames == aligned.frames + pad
    assert not numpy.any(late.read()[:, :pad]) and numpy.array_equal(late.read()[:, pad:], aligned.read())


@pytest.mark.logic
def test_the_container_starts_at_its_earliest_stream() -> None:
    """The offset is the audio's start less the earliest stream's start, on a container that does not start at zero."""
    shifted = _video(video_start=NS, audio_start=NS + NS // 5)
    audio = _audio(_run([_item("a", shifted)])[0])
    aligned = _audio(_run([_item("b", _video())])[0])
    assert audio.frames == aligned.frames + round(RATE / 5)


@pytest.mark.logic
def test_audio_that_starts_before_the_video_is_not_padded() -> None:
    """When the video starts later than the audio the container starts at the audio: nothing is added."""
    audio = _audio(_run([_item("a", _video(video_start=NS // 2, audio_start=0))])[0])
    assert audio.frames == _audio(_run([_item("b", _video())])[0]).frames


@pytest.mark.logic
@pytest.mark.parametrize(("offset_ns", "samples"), [(62_500, 0), (187_500, 2), (312_500, 2), (437_500, 4)])
def test_the_offset_in_samples_rounds_half_to_even(offset_ns: int, samples: int) -> None:
    """An offset between two samples rounds to the nearer; half a sample rounds to the even count."""
    assert worker.leading_samples(offset_ns, RATE) == samples


@pytest.mark.logic
def test_batch_invariant_pyav() -> None:
    """Each item's audio is the same alone as in a batch of videos of mixed lengths and offsets."""
    videos = [_video("b", frames=2 + n, audio_start=n * NS // 8) for n in range(4)]
    items = [_item(f"i{n}", v) for n, v in enumerate(videos)]
    batched = _run(items)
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
    """Stands in for `senselab_worker.container`: what a container holds, and the file object it was handed."""

    def __init__(self, streams: list[dict[str, Any]], samples: numpy.ndarray, rate: float = RATE) -> None:
        self.streams, self.samples, self.rate = streams, samples, rate
        self.decoded: list[int] = []
        self.read_bytes: list[bytes] = []

    def probe(self, source: Any) -> list[dict[str, Any]]:  # noqa: ANN401 - a file
        return self.streams

    def decode_audio(self, source: Any, index: int) -> container.Decoded:  # noqa: ANN401 - a file
        self.decoded.append(index)
        self.read_bytes.append(source.read())
        return container.Decoded(self.samples, self.rate)


def _plain(video_start: int = 0, audio_start: int = 0, audio_index: int = 1) -> list[dict[str, Any]]:
    video, audio = (s.model_dump() for s in avi_streams(FRAMES))
    return [video | {"start_ns": video_start}, audio | {"start_ns": audio_start, "index": audio_index}]


def _real(monkeypatch: pytest.MonkeyPatch, fake: _Fake) -> Any:  # noqa: ANN401 - the loaded state
    monkeypatch.setattr(container, "probe", fake.probe)
    monkeypatch.setattr(container, "decode_audio", fake.decode_audio)
    return worker.load({})


def _handle(state: Any, video: Video, **params: Any) -> list[dict[str, Any]]:  # noqa: ANN401 - the loaded state
    return worker.handle(state, [_item("a", video)], {**PARAMS, **params})


@pytest.mark.logic
def test_the_real_engine_decodes_the_first_audio_stream_through_the_checked_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The decoder is handed a file that serves the stamped bytes.

    The first audio stream's samples are the audio, padded for its offset from the container's start.
    """
    video = _video()
    samples = numpy.arange(40, dtype=numpy.float32).reshape(1, 40)
    fake = _Fake(_plain(audio_start=NS // 4), samples)
    [result] = _handle(_real(monkeypatch, fake), video)
    audio = _audio(result)
    pad = round(RATE / 4)
    assert fake.decoded == [1] and fake.read_bytes == [Path(video.source).read_bytes()]
    assert audio.frames == pad + 40 and numpy.array_equal(audio.read()[:, pad:], samples)


@pytest.mark.logic
def test_the_stream_param_chooses_the_audio_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    """`stream` names an audio stream by its index in the container; one that is not audio is a content fault."""
    video = _video()
    streams = [*_plain(), {**_plain()[1], "index": 2}]
    fake = _Fake(streams, numpy.zeros((1, 8), dtype=numpy.float32))
    state = _real(monkeypatch, fake)
    assert "outputs" in _handle(state, video, stream=2)[0] and fake.decoded == [2]
    for wrong in (0, 7):
        error = _handle(state, video, stream=wrong)[0]["error"]
        assert isinstance(error, ContentFault) and "audio stream" in str(error)


@pytest.mark.logic
def test_a_video_with_no_audio_is_a_content_fault(monkeypatch: pytest.MonkeyPatch) -> None:
    """A container with no audio stream has no audio to put on the video's clock."""
    fake = _Fake(_plain()[:1], numpy.zeros((1, 8), dtype=numpy.float32))
    error = _handle(_real(monkeypatch, fake), _video())[0]["error"]
    assert isinstance(error, ContentFault) and "no audio stream" in str(error)


@pytest.mark.logic
def test_a_rewritten_file_is_a_content_fault_and_none_of_it_is_served(monkeypatch: pytest.MonkeyPatch) -> None:
    """A file that differs from its stamp is a content fault.

    A rewritten chunk is never served to the decoder, and a file of another size is never opened by it.
    """
    fake = _Fake(_plain(), numpy.zeros((1, 8), dtype=numpy.float32))
    state = _real(monkeypatch, fake)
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
def test_a_missing_file_is_a_content_fault(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A path that is gone is the item's content fault, as a stale file is."""
    fake = _Fake(_plain(), numpy.zeros((1, 8), dtype=numpy.float32))
    video = _video("m", frames=3)
    Path(video.source).unlink()
    error = _handle(_real(monkeypatch, fake), video)[0]["error"]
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
