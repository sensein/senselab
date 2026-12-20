"""`multimodal.demux` in its locked `av` env: PyAV on a synthetic AVI and on a container whose audio starts late."""

import json
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any, BinaryIO

import numpy
import pytest
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.media import AudioStream, Video, VideoStream
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime import video_io
from senselab_core.runtime.call import packaged
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.contracts import batch_invariance_cases, probed_sizes, started_by
from senselab_core.testing.synth_video import AVI_AUDIO_RATE, avi_audio, avi_streams, synth_video, write_avi
from senselab_core.testing.workers import RealWorkers
from senselab_worker.faults import FaultClass

pytestmark = [pytest.mark.env, pytest.mark.model]

PARAMS: dict[str, Any] = {"stream": None, "backend_params": {}}
FRAMES = 6
RATE = float(AVI_AUDIO_RATE)
OFFSET_SAMPLES = 2000
"""The audio of the offset container starts this many samples, a quarter of a second, after its video."""
PROBE = (
    "import json, sys; from senselab_worker import container; "
    "print(json.dumps(container.probe(open(sys.argv[1], 'rb'))))"
)
CONTAINER = """
import fractions, sys
import av
import numpy

path, offset = sys.argv[1], int(sys.argv[2])
rate, samples, fps, frames = 8000, 4000, 25, 10
out = av.open(path, "w")
video = out.add_stream("mpeg4", rate=fps)
video.cctx.width, video.cctx.height, video.cctx.pix_fmt = 64, 64, "yuv420p"
audio = out.add_stream("pcm_s16le", rate=rate)
audio.cctx.layout = "mono"
tone = (numpy.sin(2 * numpy.pi * 440 * numpy.arange(samples) / rate) * 0.5 * 32767).astype(numpy.int16)
for i in range(frames):
    frame = av.VideoFrame.from_ndarray(numpy.full((64, 64, 3), 20 * i, dtype=numpy.uint8), format="rgb24")
    frame.pts, frame.time_base = i, fractions.Fraction(1, fps)
    for packet in video.encode(frame):
        out.mux(packet)
for packet in video.encode():
    out.mux(packet)
for k in range(0, samples, 1000):
    frame = av.AudioFrame.from_ndarray(tone[None, k : k + 1000], format="s16", layout="mono")
    frame.sample_rate, frame.pts, frame.time_base = rate, offset + k, fractions.Fraction(1, rate)
    for packet in audio.encode(frame):
        out.mux(packet)
for packet in audio.encode():
    out.mux(packet)
out.close()
"""


def _python(real_worker: RealWorkers) -> str:
    [backend] = [
        b for t in packaged().registry.tasks() for b in packaged().registry.backends(t.name) if b.name == "pyav"
    ]
    return str(packaged().open_env(backend, real_worker.profile, real_worker.device).python)


def _prober(python: str) -> Any:  # noqa: ANN401 - a `ContainerProber`
    def probe(file: BinaryIO) -> tuple[VideoStream | AudioStream, ...]:
        done = subprocess.run(
            [python, "-I", "-c", PROBE, file.name], capture_output=True, text=True, check=True, timeout=120
        )
        found = json.loads(done.stdout)
        return tuple(VideoStream(**s) if s["kind"] == "video" else AudioStream(**s) for s in found)

    return probe


def _audio(result: dict[str, Any]) -> Audio:
    assert "outputs" in result, result.get("error")
    out = from_wire_form(result["outputs"]["audio"])
    assert isinstance(out, Audio)
    return out


def test_the_probe_in_the_env_is_what_the_writer_declares(real_worker: RealWorkers, tmp_path: Path) -> None:
    """PyAV reads the synthetic AVI's streams as the writer declares them, the test contract's streams."""
    path = write_avi(tmp_path / "a.avi", frames=FRAMES)
    taken, streams = video_io.stamp(path, _prober(_python(real_worker)))
    assert streams == avi_streams(FRAMES) and taken.header == Video.from_stamp(str(path), taken, streams).stamp.header


def test_the_demuxed_audio_is_the_written_tone(real_worker: RealWorkers, tmp_path: Path) -> None:
    """The audio of the AVI is the samples the writer put in it, exactly, in its rate, on the video's clock."""
    video = synth_video(tmp_path / "a.avi", frames=FRAMES)
    [result] = real_worker("multimodal.demux", "pyav").run([{"id": "a", "inputs": {"video": wire_form(video)}}], PARAMS)
    audio = _audio(result)
    assert audio.sampling_rate == RATE and audio.anchor == video.anchor
    assert numpy.array_equal(audio.read(), avi_audio(FRAMES))


def test_audio_that_starts_late_in_a_real_container_is_preceded_by_silence(
    real_worker: RealWorkers, tmp_path: Path
) -> None:
    """A container whose audio starts a quarter second after its video gives that quarter second of zeros first."""
    python = _python(real_worker)
    path = tmp_path / "late.mkv"
    subprocess.run([python, "-I", "-c", CONTAINER, str(path), str(OFFSET_SAMPLES)], check=True, timeout=120)
    video = video_io.open_video(path, _prober(python))
    [audio_stream] = video.audio_streams
    assert video.start_ns == 0 and audio_stream.start_ns == OFFSET_SAMPLES * 10**9 // AVI_AUDIO_RATE
    [result] = real_worker("multimodal.demux", "pyav").run([{"id": "a", "inputs": {"video": wire_form(video)}}], PARAMS)
    audio = _audio(result)
    samples = audio.read()
    assert samples.shape == (1, OFFSET_SAMPLES + 4000) and audio.anchor == video.anchor
    assert not numpy.any(samples[:, :OFFSET_SAMPLES]) and numpy.any(samples[:, OFFSET_SAMPLES:])


def test_a_rewritten_video_is_a_content_fault_in_the_env(real_worker: RealWorkers, tmp_path: Path) -> None:
    """A file that differs from its stamp is refused by the worker, without being decoded."""
    video = synth_video(tmp_path / "a.avi", frames=FRAMES)
    write_avi(Path(video.source), frames=FRAMES + 1)
    [result] = real_worker("multimodal.demux", "pyav").run([{"id": "a", "inputs": {"video": wire_form(video)}}], PARAMS)
    assert (
        result["error"]["fault"] is FaultClass.CONTENT and "changed since it was opened" in result["error"]["message"]
    )


def test_batch_invariant_pyav(real_worker: RealWorkers, site_profile: Callable[..., ExecutionProfile]) -> None:
    """The generated batch-invariance case on the real env: each item's audio batched equals its audio alone."""
    sizes = probed_sizes(site_profile())
    cases = batch_invariance_cases(REGISTRY, sizes=sizes, start=started_by(real_worker))
    dict(cases)["test_batch_invariant_pyav"]()


def test_the_library_license_the_env_reports(
    real_worker: RealWorkers, record_property: Callable[[str, Any], None]
) -> None:
    """The FFmpeg libraries of the env's wheel state their license; recorded with the PyAV and library versions."""
    done = subprocess.run(
        [_python(real_worker), "-I", "-m", "av", "--version"], capture_output=True, text=True, check=False, timeout=120
    )
    assert done.returncode == 0 and "library license:" in done.stdout, done.stderr
    record_property("av_version", done.stdout.strip().replace("\n", " | "))
