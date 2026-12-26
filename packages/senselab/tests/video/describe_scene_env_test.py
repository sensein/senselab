"""`video.describe_scene` on the pinned Qwen3-VL in its two locked envs, over synthetic frames."""

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy
import pytest
from senselab._api.packaged import CATALOGUE
from senselab.video.tasks.describe_scene import reply, vllm_backend
from senselab.video.tasks.describe_scene.api import DescribeSceneParams, packaged_settings
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import PlainText
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.call import packaged
from senselab_core.testing.synth_video import synth_video
from senselab_core.testing.workers import RealWorkers

pytestmark = [pytest.mark.env, pytest.mark.model]

PROCESS = """
import json
import sys

import numpy
from PIL import Image
from transformers import AutoProcessor

from senselab.video.tasks.describe_scene.describe import messages

name, revision, width, height, prompt = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
processor = AutoProcessor.from_pretrained(name, revision=revision)
image = Image.fromarray(numpy.zeros((height, width, 3), dtype=numpy.uint8))
chat = processor.apply_chat_template(messages(prompt, True), add_generation_prompt=True, tokenize=False)
seen = processor(text=[chat], images=[image], return_tensors="pt")
alone = processor.apply_chat_template(messages(prompt, False), add_generation_prompt=True, tokenize=False)
text = processor(text=[alone], return_tensors="pt")
print(json.dumps({
    "tokens": int(seen["input_ids"].shape[1]),
    "text_tokens": int(text["input_ids"].shape[1]),
    "image": "pixel_values" in seen and "pixel_values" not in text,
}))
"""
WIDTH, HEIGHT = 896, 504


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("name", ["transformers", "vllm"])
def test_the_processor_takes_both_questions_within_the_engine_context(real_worker: RealWorkers, name: str) -> None:
    """The pinned processor reads the frame's question and the text-only one; each fits the engine with its reply."""
    [backend] = [b for b in REGISTRY.backends("video.describe_scene") if b.name == name]
    env = packaged().open_env(backend, real_worker.profile, real_worker.device)
    entry = CATALOGUE.default("video.describe_scene")
    settings = packaged_settings()
    prompt = reply.describe_prompt(settings.prompt.model_dump())
    argv = [entry.id, entry.revision, str(WIDTH), str(HEIGHT), prompt]
    done = subprocess.run(
        [str(env.python), "-I", "-c", PROCESS, *argv], capture_output=True, text=True, check=False, timeout=1800
    )
    assert done.returncode == 0, done.stderr[-4000:]
    found = json.loads(done.stdout.strip().splitlines()[-1])
    print(found)
    assert found["image"] and found["tokens"] > found["text_tokens"]
    limit = vllm_backend.VllmParams().settings.max_model_len
    assert found["tokens"] + settings.max_new_tokens <= limit


@pytest.mark.gpu
@pytest.mark.timeout(3600)
@pytest.mark.parametrize("name", ["transformers", "vllm"])
def test_the_model_describes_a_frame_or_says_it_did_not(real_worker: RealWorkers, tmp_path: Path, name: str) -> None:
    """A frame of colour gradients has a description of the declared columns, or an absence with a cause."""
    video = synth_video(tmp_path / "gradient.avi", frames=2, side=256)
    params: dict[str, Any] = DescribeSceneParams().model_dump(mode="json")
    params["backend_params"] = (
        {"settings": vllm_backend.VllmParams().settings.model_dump(mode="json")} if name == "vllm" else {}
    )
    [result] = real_worker("video.describe_scene", name).run(
        [{"id": "a", "inputs": {"video": wire_form(video)}}], params
    )
    assert "outputs" in result, result.get("error")
    print(result["notes"], result["outputs"]["notes"])
    scene, tiles, notes = (from_wire_form(result["outputs"][port]) for port in ("scene", "tiles", "notes"))
    [note] = result["notes"]
    if note["counts"]["invalid_replies"] == 2:
        assert all(isinstance(v, Absent) and v.cause == "invalid-reply" for v in (scene, tiles, notes))
        assert name != "vllm", "a reply held to the schema and within its tokens is valid"
        return
    assert isinstance(scene, Intervals) and scene.values is not None and scene.value_names == reply.SCENE_COLUMNS
    layouts = [scene.values[0, i] for i, c in enumerate(scene.value_names) if c.startswith("layout.")]
    assert numpy.sum(layouts) == 1.0
    assert isinstance(tiles, Intervals) and isinstance(notes, PlainText)
