"""`multimodal.demux` in its locked `av` env: PyAV on a synthetic AVI and on containers written by real encoders."""

import json
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy
import pytest
from senselab_core.kernel.declare import REGISTRY, backend_label
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime import video_io
from senselab_core.runtime.call import packaged
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.contracts import batch_invariance_cases, probe_request, probed_sizes, started_by
from senselab_core.testing.synth_video import AVI_AUDIO_RATE, avi_audio, synth_video, write_avi
from senselab_core.testing.workers import RealWorkers
from senselab_worker.faults import FaultClass

import senselab as sl

pytestmark = [pytest.mark.env, pytest.mark.model]

PARAMS: dict[str, Any] = {"stream": None, "backend_params": {}}
FRAMES = 6
RATE = float(AVI_AUDIO_RATE)
OFFSET_SAMPLES = 2000
"""The audio of the offset container starts this many samples, a quarter of a second, after its video."""
MAKE = """
import fractions, sys
import av
import numpy

path, vcodec, acodec, rate, offset = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
samples, fps, frames = rate, 25, 10
out = av.open(path, "w")
video = out.add_stream(vcodec, rate=fps)
video.cctx.width, video.cctx.height, video.cctx.pix_fmt = 64, 64, "yuv420p"
audio = out.add_stream(acodec, rate=rate)
audio.cctx.layout = "mono"
for i in range(frames):
    frame = av.VideoFrame.from_ndarray(numpy.full((64, 64, 3), 20 * i, dtype=numpy.uint8), format="rgb24")
    frame.pts, frame.time_base = i, fractions.Fraction(1, fps)
    for packet in video.encode(frame):
        out.mux(packet)
for packet in video.encode():
    out.mux(packet)
tone = (numpy.sin(2 * numpy.pi * 440 * numpy.arange(samples) / rate) * 0.5).astype(numpy.float32)
size = audio.cctx.frame_size or (1920 if video else 1024)
for k in range(0, samples - size + 1, size):
    frame = av.AudioFrame.from_ndarray(tone[None, k : k + size], format="fltp", layout="mono")
    frame.sample_rate, frame.pts, frame.time_base = rate, offset + k, fractions.Fraction(1, rate)
    for packet in audio.encode(frame):
        out.mux(packet)
for packet in audio.encode():
    out.mux(packet)
out.close()
"""
DECODE = """
import json, sys
from senselab_worker import container

streams = container.probe(open(sys.argv[1], "rb"))
audio = [s for s in streams if s["kind"] == "audio"][0]
decoded = container.decode_audio(open(sys.argv[1], "rb"), audio["index"])
print(json.dumps({"start_ns": audio["start_ns"], "shape": decoded.samples.shape, "first_ns": decoded.first_ns}))
"""

MEMO = """
import sys
from fractions import Fraction
import av
import numpy

out, rate = av.open(sys.argv[1], "w"), 16000
made = [(out.add_stream("aac", rate=rate), pitch) for pitch in (440, 880)]
for stream, _ in made:
    stream.cctx.layout = "mono"
for stream, pitch in made:
    tone = (numpy.sin(2 * numpy.pi * pitch * numpy.arange(rate) / rate) * 0.5).astype(numpy.float32)
    for at in range(0, rate - 1023, 1024):
        frame = av.AudioFrame.from_ndarray(tone[None, at : at + 1024], format="fltp", layout="mono")
        frame.sample_rate, frame.pts, frame.time_base = rate, at, Fraction(1, rate)
        out.mux(stream.encode(frame))
    out.mux(stream.encode())
out.close()
print(av.__version__, end="")
"""
"""Make a file with two sound tracks, of 440 and of 880 Hz."""
FASTSTART = """
import sys
from fractions import Fraction
import av
import numpy

path, codec, rate = sys.argv[1], sys.argv[2], 16000
out = av.open(path, "w", options={"movflags": "faststart"} if path.endswith("m4a") else {})
stream = out.add_stream(codec, rate=rate)
stream.cctx.bit_rate, stream.cctx.layout = 48000, "mono"
tone = (numpy.random.default_rng(0).standard_normal(4 * rate) * 0.1).astype(numpy.float32)
for at in range(0, tone.size - 1023, 1024):
    frame = av.AudioFrame.from_ndarray(tone[None, at : at + 1024], format="fltp", layout="mono")
    frame.sample_rate, frame.pts, frame.time_base = rate, at, Fraction(1, rate)
    out.mux(stream.encode(frame))
out.mux(stream.encode())
out.close()
packets = [p for p in av.open(path).demux() if p.size]
middle = packets[len(packets) // 2]
print(middle.pos, middle.size, end="")
"""
"""Make a sound file whose index comes first, and say where a packet in its middle is and how long it is."""
RANGES = """
import io, json, re, sys
import av
import numpy
from fractions import Fraction
from senselab_worker import container

path, codec, rate, start, keep = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
out = av.open(path, "w", options={} if path.endswith(".webm") else {"movflags": "faststart"})
video = out.add_stream("mpeg2video", rate=25) if path.endswith(".mxf") else None
if video:
    video.width, video.height, video.pix_fmt = 64, 48, "yuv420p"
audio = out.add_stream(codec, rate=rate)
streams = list(out.streams)
audio.cctx.layout = "mono"
audio.cctx.open()
size = audio.cctx.frame_size or 1024
k = numpy.arange(4 * rate)
tone = 0.4 * numpy.sin(2 * numpy.pi * (200 + 900 * k / k.size) * k / rate)
sound = (tone + 0.05 * numpy.random.default_rng(0).standard_normal(k.size)).astype(numpy.float32)
to_format = av.AudioResampler(format=audio.cctx.format.name, layout="mono", rate=rate)
for at in range(0, k.size - size + 1, size):
    if video:
        out.mux(video.encode(av.VideoFrame(64, 48, "yuv420p")))
    frame = av.AudioFrame.from_ndarray(sound[None, at : at + size], format="fltp", layout="mono")
    frame.sample_rate, frame.pts, frame.time_base = rate, start + at, Fraction(1, rate)
    for made in to_format.resample(frame):
        out.mux(audio.encode(made))
out.mux(audio.encode())
out.close()
data = open(path, "rb").read()
data = data[: int(len(data) * keep)]


def read(low, high):
    try:
        return container.decode_audio(io.BytesIO(data), len(streams) - 1, lambda first_ns: (low, high)).samples
    except Exception as error:
        return type(error).__name__


whole = read(0, sys.maxsize)
ends = [(0, 1), (size - 3, size + 3), (rate + 7, 2 * rate), (4 * rate - 5000, 4 * rate + 9), (9 * rate, 10 * rate)]


def same(low, high):
    got = read(low, high)
    if isinstance(got, str) or isinstance(whole, str):
        return isinstance(got, str) and isinstance(whole, str) and got == whole
    return numpy.array_equal(got, whole[:, low:high])


equal = [same(low, high) for low, high in ends]
ends += [(low, low + 64) for low in range(rate // 3, 4 * rate, 4999)]
swept = all(same(low, high) for low, high in ends)
container.SEEKABLE, container.SEEKABLE_FORMATS = re.compile(""), {out.format.name, "mov,mp4,m4a,3gp,3g2,mj2"}
sought = all(same(low, high) for low, high in ends)
fault = whole if isinstance(whole, str) else None
print(json.dumps({"fault": fault, "equal": equal, "swept": swept, "equal_if_sought": sought}))
"""
"""Make a sound file, keep a part of its bytes, and compare ranges of it with the whole decode, then with a seek."""


def _python(real_worker: RealWorkers) -> str:
    [backend] = REGISTRY.backends("multimodal.demux")
    return str(packaged().open_env(backend, real_worker.profile, real_worker.device).python)


def _in_env(python: str, code: str, *args: str) -> str:
    done = subprocess.run([python, "-I", "-c", code, *args], capture_output=True, text=True, check=True, timeout=300)
    return done.stdout


def _container(python: str, path: Path, codecs: tuple[str, str], rate: int, offset: int = 0) -> Path:
    """Write a video and an audio stream (`codecs`) with the env's PyAV, the audio `offset` samples late."""
    _in_env(python, MAKE, str(path), *codecs, str(rate), str(offset))
    return path


def _audio(result: dict[str, Any]) -> Audio:
    assert "outputs" in result, result.get("error")
    out = from_wire_form(result["outputs"]["audio"])
    assert isinstance(out, Audio)
    return out


def _demux(real_worker: RealWorkers, path: Path) -> tuple[Audio, Any]:
    video = video_io.open_video(path)
    [result] = real_worker("multimodal.demux", "pyav").run([{"id": "a", "inputs": {"video": wire_form(video)}}], PARAMS)
    return _audio(result), video


def test_the_demuxed_audio_is_the_written_tone(real_worker: RealWorkers, tmp_path: Path) -> None:
    """The audio of the AVI is the samples the writer put in it, exactly, in its rate, on the video's clock."""
    path = Path(synth_video(tmp_path / "a.avi", frames=FRAMES).source)
    audio, video = _demux(real_worker, path)
    assert audio.sampling_rate == RATE and audio.anchor == video.anchor
    assert numpy.array_equal(audio.read(), avi_audio(FRAMES))


def test_audio_that_starts_late_in_a_real_container_is_preceded_by_silence(
    real_worker: RealWorkers, tmp_path: Path
) -> None:
    """A container whose audio starts a quarter second after its video gives that quarter second of zeros first."""
    python = _python(real_worker)
    path = _container(python, tmp_path / "late.mkv", ("mpeg4", "pcm_s16le"), AVI_AUDIO_RATE, OFFSET_SAMPLES)
    decoded = json.loads(_in_env(python, DECODE, str(path)))
    audio, video = _demux(real_worker, path)
    samples = audio.read()
    assert samples.shape[1] == OFFSET_SAMPLES + decoded["shape"][1] and audio.anchor == video.anchor
    assert not numpy.any(samples[:, :OFFSET_SAMPLES]) and numpy.any(samples[:, OFFSET_SAMPLES:])


def test_of_two_sound_tracks_the_first_is_taken_and_the_note_says_so(real_worker: RealWorkers, tmp_path: Path) -> None:
    """The sound is the tone of the first track, and the note has its index, no picture and PyAV's version."""
    path = tmp_path / "two.m4a"
    version = _in_env(_python(real_worker), MEMO, str(path))
    item = {"id": "a", "inputs": {"video": wire_form(video_io.open_video(path))}}
    [result] = real_worker("multimodal.demux", "pyav").run([item], PARAMS)
    samples = _audio(result).read()[0]
    pitch = numpy.argmax(numpy.abs(numpy.fft.rfft(samples))) * 16000 / samples.size
    assert abs(pitch - 440) < 5
    assert result["notes"] == [{"stream": 0, "picture": False, "decoder": "PyAV", "version": version}]


@pytest.mark.parametrize(
    ("name", "codecs", "rate"),
    [("aac44.mkv", ("mpeg4", "aac"), 44_100), ("opus48.webm", ("libvpx", "libopus"), 48_000)],
)
def test_a_millisecond_time_base_is_decoded_whole(
    real_worker: RealWorkers, tmp_path: Path, name: str, codecs: tuple[str, str], rate: int
) -> None:
    """Matroska and WebM store timestamps in milliseconds; their audio demuxes without a jump fault."""
    python = _python(real_worker)
    path = _container(python, tmp_path / name, codecs, rate)
    decoded = json.loads(_in_env(python, DECODE, str(path)))
    audio, _ = _demux(real_worker, path)
    assert audio.sampling_rate == rate and audio.frames >= decoded["shape"][1]


REAL = [
    ("pcm.mov", "pcm_s16le", 48_000, True),
    ("pcm.avi", "pcm_s16le", 48_000, True),
    ("flac.mp4", "flac", 48_000, True),
    ("alac.m4a", "alac", 48_000, True),
    ("aac.mp4", "aac", 48_000, False),
    ("mp3.mp4", "libmp3lame", 48_000, False),
    ("opus.webm", "libopus", 48_000, True),
]
"""Files, the codec and rate of their sound, and whether a seek gives the samples of the whole decode."""


@pytest.mark.parametrize(
    ("name", "codec", "rate", "sought", "start"),
    [("flac.ogg", "flac", 44_100, False, 0), *((*case, start) for case in REAL for start in (0, 12_347))],
)
def test_a_range_of_a_real_file_is_that_of_the_whole_decode(  # noqa: PLR0913 - a case and the fixtures
    real_worker: RealWorkers,
    tmp_path: Path,
    name: str,
    codec: str,
    rate: int,
    sought: bool,
    start: int,  # noqa: FBT001
) -> None:
    """Bit for bit, at the start, across packets, at and past the end, also in a stream that starts late.

    A seek does not give them for AAC with noise substitution, FFmpeg's default, for MP3
    and for any codec in Ogg, so these are not sought. The timestamps of WebM say too little for a seek.
    """
    found = json.loads(_in_env(_python(real_worker), RANGES, str(tmp_path / name), codec, str(rate), str(start), "1"))
    assert (found["fault"], found["swept"], found["equal_if_sought"]) == (None, True, sought)


@pytest.mark.parametrize(
    ("name", "codec", "faults"),
    [
        ("pcm.mov", "pcm_s16le", False),
        ("cut.mxf", "pcm_s16le", False),
        ("flac.mp4", "flac", True),
        ("aac.mp4", "aac", True),
    ],
)
def test_a_range_of_a_cut_file_is_that_of_the_whole_decode(
    real_worker: RealWorkers,
    tmp_path: Path,
    name: str,
    codec: str,
    faults: bool,  # noqa: FBT001
) -> None:
    """Before the cut it is read; across it and behind it, it is what the whole gives there: its fault, or its end."""
    found = json.loads(_in_env(_python(real_worker), RANGES, str(tmp_path / name), codec, "48000", "0", "0.6"))
    assert (found["fault"] is not None, found["swept"]) == (faults, not faults)
    assert found["equal"] == ([False, False, False, True, True] if faults else [True] * 5)


def test_a_rewritten_video_is_a_content_fault_in_the_env(real_worker: RealWorkers, tmp_path: Path) -> None:
    """A file that differs from its stamp is refused by the worker, without being decoded."""
    video = synth_video(tmp_path / "a.avi", frames=FRAMES)
    write_avi(Path(video.source), frames=FRAMES + 1)
    [result] = real_worker("multimodal.demux", "pyav").run([{"id": "a", "inputs": {"video": wire_form(video)}}], PARAMS)
    assert (
        result["error"]["fault"] is FaultClass.CONTENT and "changed since it was opened" in result["error"]["message"]
    )


def test_a_sound_without_a_decoder_faults_its_own_video_alone(real_worker: RealWorkers, tmp_path: Path) -> None:
    """Apple's spatial sound is listed without a decoder: a content fault, beside which the batch goes on.

    A task on the pictures reads the same file.
    """
    whole = _container(_python(real_worker), tmp_path / "aac.mp4", ("mpeg4", "aac"), 44_100)
    spatial = tmp_path / "apac.mp4"
    before, sound, after = whole.read_bytes().rpartition(b"mp4a")
    assert sound
    spatial.write_bytes(before + b"apac" + after.replace(b"esds", b"dapa", 1))
    items = [
        {"id": str(i), "inputs": {"video": wire_form(video_io.open_video(path))}}
        for i, path in enumerate((whole, spatial, whole))
    ]
    first, fault, last = real_worker("multimodal.demux", "pyav").run(items, PARAMS)
    assert numpy.array_equal(_audio(first).read(), _audio(last).read())
    assert fault["error"]["fault"] is FaultClass.CONTENT and "of kind audio" in fault["error"]["message"]
    [backend] = REGISTRY.backends("video.frame_metrics")
    request = probe_request(REGISTRY.spec("video.frame_metrics"), backend)
    [seen] = real_worker("video.frame_metrics", backend.name).run([items[1]], request)
    assert "outputs" in seen, seen["error"]


def test_batch_invariant_pyav(real_worker: RealWorkers, site_profile: Callable[..., ExecutionProfile]) -> None:
    """The generated batch-invariance case on the real env: each item's audio batched equals its audio alone."""
    sizes = probed_sizes(site_profile())
    cases = batch_invariance_cases(REGISTRY, sizes=sizes, start=started_by(real_worker))
    [backend] = REGISTRY.backends("multimodal.demux")
    dict(cases)[f"test_batch_invariant_{backend_label(REGISTRY, backend)}"]()


def test_the_library_license_the_env_reports(
    real_worker: RealWorkers, record_property: Callable[[str, Any], None]
) -> None:
    """The FFmpeg libraries of the env's wheel state their license; recorded with the PyAV and library versions."""
    done = subprocess.run(
        [_python(real_worker), "-I", "-m", "av", "--version"], capture_output=True, text=True, check=False, timeout=120
    )
    assert done.returncode == 0 and "library license:" in done.stdout, done.stderr
    record_property("av_version", done.stdout.strip().replace("\n", " | "))


def test_a_damaged_file_is_left_out_and_one_cut_between_packets_is_named(
    real_worker: RealWorkers, tmp_path: Path
) -> None:
    """A folder goes on without a file that does not decode, and the main run names one that ends too early."""
    python, folder = _python(real_worker), tmp_path / "folder"
    folder.mkdir()
    for name, codec in (("good.m4a", "aac"), ("good.wma", "wmav2")):
        at, size = map(int, _in_env(python, FASTSTART, str(folder / name), codec).split())
        held = (folder / name).read_bytes()
        if name == "good.m4a":
            (folder / "within.m4a").write_bytes(held[: at + size // 2])
            (folder / "between.m4a").write_bytes(held[:at])
        (folder / f"garbled{Path(name).suffix}").write_bytes(held[:at] + b"\xff" * size + held[at + size :])
    with sl.use(execution=real_worker.profile, store=tmp_path / "store"):
        data = sl.Dataset.files(folder, demux=True)
        results = sl.run(sl.signal.Resample(target_rate=8000), data, allow_ignored=True)
    assert [c.record for c in results.cut_inputs] == ["between.m4a"] and not results.failures
    assert {"garbled.m4a", "garbled.wma", "within.m4a"} == set(data.ignored["unreadable"])
