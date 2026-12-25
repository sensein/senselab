"""`video.localize_events`' engine request through the pinned Qwen3-Omni processor alone, in its `vllm-video` env.

On the CPU and with no weights: the processor files of the pinned commit read one small window's frames and audio as the
backend's request names them, so a request shape the processor cannot take fails here before any GPU job.
"""

import json
import subprocess

import pytest
import senselab.video.tasks.localize_events.vllm_backend  # noqa: F401 - declares the backend
from senselab._api.packaged import CATALOGUE
from senselab.video.tasks.localize_events import vllm as worker
from senselab.video.tasks.localize_events.api import packaged_settings
from senselab_core.kernel.declare import REGISTRY
from senselab_core.runtime.call import packaged
from senselab_core.testing.workers import RealWorkers

pytestmark = [pytest.mark.env, pytest.mark.model]

PROCESS = """
import json
import sys

import numpy
from transformers import AutoConfig, AutoProcessor

from senselab.video.tasks.localize_events import vllm as worker

name, revision, fps, frames, side, seconds = sys.argv[1], sys.argv[2], sys.argv[3], *map(int, sys.argv[4:7])
processor = AutoProcessor.from_pretrained(name, revision=revision)
config = AutoConfig.from_pretrained(name, revision=revision)
rate = int(processor.feature_extractor.sampling_rate)
pixels = numpy.random.default_rng(0).integers(0, 256, (frames, side, side, 3), dtype=numpy.uint8)
audio = numpy.zeros(seconds * rate, dtype=numpy.float32)
window = worker.Window("List them.", {}, pixels, worker.Fraction(fps), audio, 8, frozenset())
request = worker.engine_request(processor, window, rate)
data, kwargs = request["multi_modal_data"], request["mm_processor_kwargs"]
out = processor(
    text=[request["prompt"]], videos=[data["video"]], audio=[data["audio"][0]], return_tensors="np", **kwargs
)
print(json.dumps({
    "rate": rate,
    "temporal_patch": int(config.thinker_config.vision_config.temporal_patch_size),
    "fps": kwargs["fps"],
    "tokens": int(out["input_ids"].shape[1]),
    "keys": sorted(out.keys()),
}))
"""


@pytest.mark.timeout(1800)
def test_the_processor_takes_the_engine_request_of_one_window(real_worker: RealWorkers) -> None:
    """The pinned processor reads one window's frames at a scalar `fps` and its audio; its rate is the packaged one."""
    [backend] = REGISTRY.backends("video.localize_events")
    env = packaged().open_env(backend, real_worker.profile, real_worker.device)
    entry = CATALOGUE.entry(worker.QWEN3_OMNI)
    done = subprocess.run(
        [str(env.python), "-I", "-c", PROCESS, entry.id, entry.revision, "2", "8", "112", "4"],
        capture_output=True,
        text=True,
        check=False,
        timeout=1800,
    )
    assert done.returncode == 0, done.stderr[-4000:]
    found = json.loads(done.stdout.strip().splitlines()[-1])
    print(found)
    assert found["rate"] == packaged_settings().audio_rate
    assert found["fps"] == 2.0 and found["temporal_patch"] == worker.STUB_TEMPORAL_PATCH
    assert "pixel_values_videos" in found["keys"] and "input_features" in found["keys"]
