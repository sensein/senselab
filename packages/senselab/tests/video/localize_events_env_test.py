"""`video.localize_events`' engine request through the pinned Qwen3-Omni processor alone, in its `vllm-video` env.

On the CPU and with no weights: the processor files of the pinned commit read one small window's frames and audio as the
backend's request names them, so a request shape the processor cannot take fails here before any GPU job.
"""

import json
import subprocess
from typing import Any

import localize_split_fixture as split
import pytest
from senselab._api.packaged import CATALOGUE
from senselab.video.tasks.localize_events import vllm as worker
from senselab.video.tasks.localize_events.api import packaged_settings
from senselab.video.tasks.localize_events.vllm_backend import VllmParams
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

name, revision, fps, frames, height, width = sys.argv[1], sys.argv[2], sys.argv[3], *map(int, sys.argv[4:7])
processor = AutoProcessor.from_pretrained(name, revision=revision)
config = AutoConfig.from_pretrained(name, revision=revision)
rate = int(processor.feature_extractor.sampling_rate)
pixels = numpy.random.default_rng(0).integers(0, 256, (frames, height, width, 3), dtype=numpy.uint8)
audio = numpy.zeros(round(float(sys.argv[7]) * rate), dtype=numpy.float32)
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
    "video_tokens": int((out["input_ids"] == processor.tokenizer.convert_tokens_to_ids(processor.video_token)).sum()),
    "keys": sorted(out.keys()),
}))
"""

LARGEST_VIDEO = """
import json
import sys

from vllm.config import ModelConfig
from vllm.multimodal import MULTIMODAL_REGISTRY

name, revision, length, limits = json.loads(sys.argv[1])
config = ModelConfig(
    model=name, revision=revision, tokenizer_revision=revision, max_model_len=length, limit_mm_per_prompt=limits
)
items = {kind: 1 for kind, limit in limits.items() if limit}
info = MULTIMODAL_REGISTRY.get_processing_info(config)
print(info.get_mm_max_tokens_per_item(seq_len=length, mm_counts=items)["video"])
"""
"""Prints the tokens of the largest video the engine makes room for, by the rule it sizes its encoder cache with."""


def _processed(  # noqa: PLR0913 - the worker, and the window
    real_worker: RealWorkers, frames: int, height: int, width: int, seconds: float, fps: str = "2"
) -> dict[str, Any]:
    """Return what the pinned processor makes of a window of `frames` at `fps` and `seconds` of audio."""
    [backend] = REGISTRY.backends("video.localize_events")
    env = packaged().open_env(backend, real_worker.profile, real_worker.device)
    entry = CATALOGUE.entry(worker.QWEN3_OMNI)
    done = subprocess.run(
        [str(env.python), "-I", "-c", PROCESS, entry.id, entry.revision, fps]
        + [str(v) for v in (frames, height, width, seconds)],
        capture_output=True,
        text=True,
        check=False,
        timeout=1800,
    )
    assert done.returncode == 0, done.stderr[-4000:]
    found: dict[str, Any] = json.loads(done.stdout.strip().splitlines()[-1])
    print(found)
    return found


@pytest.mark.timeout(1800)
def test_the_processor_takes_the_engine_request_of_one_window(real_worker: RealWorkers) -> None:
    """The pinned processor reads one window's frames at a scalar `fps` and its audio; its rate is the packaged one."""
    found = _processed(real_worker, 8, 112, 112, 4)
    assert found["rate"] == packaged_settings().audio_rate
    assert found["fps"] == 2.0 and found["temporal_patch"] == worker.STUB_TEMPORAL_PATCH
    assert "pixel_values_videos" in found["keys"] and "input_features" in found["keys"]


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("case", [split.MIDDLE, split.LARGE], ids=["640x360", "1280x720"])
def test_a_video_of_the_split_test_is_too_long_for_one_request_and_its_halves_are_not(
    real_worker: RealWorkers, case: split.Case
) -> None:
    """The whole has more video tokens than the engine's encoder cache holds of one video; each half has fewer."""
    settings = VllmParams().settings
    limits = settings.limit_mm_per_prompt.model_dump(mode="json")
    [backend] = REGISTRY.backends("video.localize_events")
    env = packaged().open_env(backend, real_worker.profile, real_worker.device)
    entry = CATALOGUE.entry(worker.QWEN3_OMNI)
    given = json.dumps([entry.id, entry.revision, settings.max_model_len, limits])
    done = subprocess.run(
        [str(env.python), "-I", "-c", LARGEST_VIDEO, given], capture_output=True, text=True, check=False, timeout=1800
    )
    assert done.returncode == 0, done.stderr[-4000:]
    largest = int(done.stdout.strip().splitlines()[-1])
    width, height = case.size
    lengths = [case.end_s, case.cut_s, case.end_s - case.cut_s]
    whole, *halves = (
        _processed(real_worker, frames, height, width, float(length), case.fps)
        for frames, length in zip(case.sent, lengths, strict=True)
    )
    assert whole["video_tokens"] > largest
    for half in halves:
        assert half["video_tokens"] <= largest
        assert half["tokens"] + packaged_settings().max_new_tokens < settings.max_model_len
