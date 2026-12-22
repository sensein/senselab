"""`video.embeddings` (`transformers`) against 1.x `extract_ssl_embeddings_from_video` (#646) over a public clip."""

import json
import subprocess
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy
import pytest
import senselab.video.tasks.embeddings.transformers_backend  # noqa: F401 - declares the backend
from senselab._api.packaged import CATALOGUE
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.media import Video
from senselab_core.kernel.results import Embedding, Intervals
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime import video_io
from senselab_core.runtime.call import packaged
from senselab_core.runtime.compare import RunConfigFile
from senselab_core.runtime.fetch import DataManifest, default_cache_root, fetch
from senselab_core.testing.consolidation import load_inventory
from senselab_core.testing.golden import check_resolved, reference_python, run_golden
from senselab_core.testing.workers import RealWorkers

pytestmark = [pytest.mark.usecase, pytest.mark.model]

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
MEMBERS = HERE.parent / "consolidation" / "members.yaml"
MANIFEST = ROOT / "benchmarks" / "manifests" / "big-buck-bunny-360p-10s.yaml"
GENERATOR = ROOT / "benchmarks" / "video_ssl_embeddings_golden_1x.py"
CLIP_FILE = "Big_Buck_Bunny_360_10s_1MB.mp4"
RATE_DENOMINATOR_MAX = 1001  # invariant: the denominator of the broadcast rates
MARK_1X = "5807154f8cb21f676d2a61e23038b3128a61e492"
VARIABLE = "VIDEO_SSL_EMBEDDINGS_1X_PYTHON"
ONE_X_MODULE = "senselab.video.tasks.ssl_embeddings"
CLIPS = 3
"""How many consecutive clips the parity run compares."""
PER_CLIP = 16
"""The frames of each compared clip: a quarter of the default model's, so a CPU run takes minutes."""
DECODE = """
import json
import sys

import av
import numpy

path, out, count = sys.argv[1], sys.argv[2], int(sys.argv[3])
opened = av.open(path)
stream = opened.streams.video[0]
streams = [s for s in opened.streams if s.type in ("video", "audio")]
origin = min(round((s.start_time or 0) * s.time_base * 1_000_000_000) for s in streams)
times, frames = [], []
for frame in opened.decode(stream):
    times.append(round(frame.pts * frame.time_base * 1_000_000_000) - origin)
    if len(frames) < count:
        frames.append(frame.to_ndarray(format="rgb24"))
numpy.save(out, numpy.stack(frames))
print(json.dumps({"times": times, "rate": float(stream.average_rate)}))
"""


def _python(real_worker: RealWorkers) -> str:
    [backend] = [b for b in REGISTRY.backends("video.embeddings") if b.name == "transformers"]
    return str(packaged().open_env(backend, real_worker.profile, real_worker.device).python)


@pytest.mark.parametrize("step", [1, 3])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_member_extract_ssl_embeddings_from_video_parity(
    device: str, step: int, real_worker: RealWorkers, tmp_path: Path, record_property: Callable[[str, object], None]
) -> None:
    """Windows, crop and `video.embeddings` give the rows of 1.x's clip loop over the same frames, on each device.

    At the native rate and at a third of it. The frames are decoded apart from both, in the 2.x env; 1.x embeds them,
    in consecutive clips; 2.x crops the clip file to the same frames by their times and embeds each clip.
    """
    if device != real_worker.device:
        pytest.skip(f"the run's workers are on {real_worker.device}, not {device}")
    (member,) = [m for g in load_inventory(MEMBERS).groups for m in g.members if m.name.endswith("_from_video")]
    assert (member.task, member.backend, member.mark) == ("video.embeddings", "transformers", MARK_1X)
    path = str(fetch(DataManifest.load(MANIFEST), cache_root=default_cache_root())[CLIP_FILE])
    entry = CATALOGUE.default("video.embeddings")
    frames_file = tmp_path / "frames.npy"
    needed = CLIPS * PER_CLIP * step + 1
    decoded = subprocess.run(  # noqa: S603 - the 2.x env's interpreter, our script and its arguments
        [_python(real_worker), "-I", "-c", DECODE, path, str(frames_file), str(needed)],
        capture_output=True,
        text=True,
        check=True,
        timeout=1800,
    )
    info = json.loads(decoded.stdout)
    golden = run_golden(
        reference_python(VARIABLE, MARK_1X, ONE_X_MODULE),
        GENERATOR,
        frames_file,
        CLIPS,
        tmp_path / "reference.json",
        entry.id,
        entry.revision,
        device,
        str(info["rate"]),
        str(PER_CLIP),
        repr(info["rate"] / step),
        device=device,
    )
    check_resolved(golden, {entry.id: entry.revision})
    assert golden["dtype"] == "torch.float32" and golden["device"] == device
    assert golden["tf32"] == {"cudnn": False, "matmul": False}

    times: list[int] = info["times"]
    video = video_io.open_video(Path(path))
    spans = wire_form(
        Intervals(
            start_ns=numpy.array([times[k * PER_CLIP * step] for k in range(CLIPS)], dtype=numpy.int64),
            end_ns=numpy.array([times[(k + 1) * PER_CLIP * step] for k in range(CLIPS)], dtype=numpy.int64),
            label=numpy.arange(CLIPS),
            clock_id=video.anchor.clock_id,
            time_step_ns=times[1] - times[0],
        )
    )
    [cut] = real_worker("signal.crop", "pyav").run(
        [{"id": "a", "inputs": {"series": wire_form(video), "spans": spans}}], {"pad_s": 0.0, "backend_params": {}}
    )
    clips = [from_wire_form(c) for c in cut["outputs"]["clips"]]
    held = [c.model_copy(update={"stamp": video_io.stamp(c.source)}) for c in clips if isinstance(c, Video)]
    items = [{"id": f"clip{k}", "inputs": {"video": wire_form(c)}} for k, c in enumerate(held)]
    params: dict[str, Any] = {
        "fps": str(Fraction(info["rate"]).limit_denominator(RATE_DENOMINATOR_MAX) / step),
        "frames_per_clip": PER_CLIP,
        "layers": "output",
        "pool": "mean",
        "backend_params": {},
    }
    results = real_worker("video.embeddings", "transformers").run(items, params)
    bound = RunConfigFile.load().thresholds.by_name["embedding"]
    worst_abs = worst_rel = 0.0
    for result, row in zip(results, golden["items"], strict=True):
        got = from_wire_form(result["outputs"]["embedding"])
        assert isinstance(got, Embedding)
        expected = numpy.frombuffer(bytes.fromhex(row["vector"]), dtype="<f8")
        worst_abs = max(worst_abs, float(numpy.abs(got.vector - expected).max()))
        worst_rel = max(worst_rel, float((numpy.abs(got.vector - expected) / numpy.abs(expected)).max()))
        assert numpy.isclose(got.vector, expected, rtol=bound.rtol, atol=bound.atol).all(), row["id"]
    record_property("max_abs_difference", worst_abs)
    record_property("max_rel_difference", worst_rel)
    print(f"parity {entry.id} {device} step {step}: max abs {worst_abs:.3e}, max rel {worst_rel:.3e}")
