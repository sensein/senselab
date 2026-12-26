"""`video.describe_scene` on the pinned Qwen3-VL in its two locked envs, over synthetic frames."""

import hashlib
import json
import platform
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
from senselab_core.runtime.hardware import probe_hardware, visible_gpus
from senselab_core.testing.contracts import contract_items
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
    assert found["image"] and found["tokens"] > found["text_tokens"]
    limit = vllm_backend.VllmParams().settings.max_model_len
    assert found["tokens"] + settings.max_new_tokens <= limit


@pytest.mark.gpu
@pytest.mark.timeout(3600)
@pytest.mark.parametrize("name", ["transformers", "vllm"])
def test_the_model_describes_a_frame(real_worker: RealWorkers, tmp_path: Path, name: str) -> None:
    """A frame of colour gradients has a description of the declared columns, valid at the first or second reply."""
    video = synth_video(tmp_path / "gradient.avi", frames=2, side=256)
    params: dict[str, Any] = DescribeSceneParams().model_dump(mode="json")
    params["backend_params"] = (
        {"settings": vllm_backend.VllmParams().settings.model_dump(mode="json")}
        if name == "vllm"
        else {"deterministic": True}
    )
    [result] = real_worker("video.describe_scene", name).run(
        [{"id": "a", "inputs": {"video": wire_form(video)}}], params
    )
    assert "outputs" in result, result.get("error")
    scene, tiles, notes = (from_wire_form(result["outputs"][port]) for port in ("scene", "tiles", "notes"))
    [note] = result["notes"]
    assert note["counts"]["invalid_replies"] < 2, note
    assert isinstance(scene, Intervals) and scene.values is not None and scene.value_names == reply.SCENE_COLUMNS
    layouts = [scene.values[0, i] for i, c in enumerate(scene.value_names) if c.startswith("layout.")]
    assert numpy.sum(layouts) == 1.0
    assert isinstance(tiles, Intervals)
    assert isinstance(notes, PlainText) or (isinstance(notes, Absent) and notes.cause == "not-stated")


NEAR_TIES = ("i5", "i6", "i7", "i16", "i61", "i62")
"""Contract items whose replies changed between runs before the arithmetic was deterministic."""


def _asked(worker: Any, items: list[dict[str, Any]], *, deterministic: bool = True, **given: Any) -> dict[str, str]:  # noqa: ANN401
    """Return a digest of each item's outputs, by id, from one request; `absent` for one without a valid reply."""
    params = DescribeSceneParams.model_validate(given).model_dump(mode="json")
    results = worker.run(items, {**params, "backend_params": {"deterministic": deterministic}})
    found = {}
    for item, result in zip(items, results, strict=True):
        assert "outputs" in result, result.get("error")
        text = json.dumps(result["outputs"], sort_keys=True, default=lambda array: array.tolist())
        absent = isinstance(from_wire_form(result["outputs"]["scene"]), Absent)
        found[str(item["id"])] = "absent" if absent else hashlib.sha256(text.encode()).hexdigest()
    return found


def _host_and(digests: dict[str, str]) -> str:
    """Return a line that names the node, the card and its driver, and the replies, to compare between jobs."""
    cards = [f"{g.name}, driver {g.driver}" for g in visible_gpus(probe_hardware())]
    return f"one-reply {json.dumps({'node': platform.node(), 'cards': cards, 'digests': digests}, sort_keys=True)}"


@pytest.mark.gpu
@pytest.mark.timeout(3600)
def test_transformers_gives_one_reply_to_one_frame_alone_and_in_a_batch(real_worker: RealWorkers) -> None:
    """Each frame has the same outputs over two processes, alone, first and second of two, and after another mode."""
    [backend] = [b for b in REGISTRY.backends("video.describe_scene") if b.name == "transformers"]
    [task] = [t for t in REGISTRY.tasks() if t.name == "video.describe_scene"]
    items = contract_items(task, NEAR_TIES, backend=backend)
    pairs = [items[i : i + 2] for i in range(0, len(items), 2)]
    first: dict[str, str] = {}
    changed: list[tuple[str, Any, str]] = []
    for turn in ("one process", "another"):
        worker = real_worker("video.describe_scene", "transformers")
        requests = [[i] for i in items] + pairs + [pair[::-1] for pair in pairs]
        for request in requests:
            for name, digest in _asked(worker, request).items():
                if first.setdefault(name, digest) != digest:
                    changed.append((turn, [i["id"] for i in request], name))
        for item in items:
            _asked(worker, [item], deterministic=False)
            if _asked(worker, [item])[item["id"]] != first[item["id"]]:
                changed.append((turn, "after a request in the other mode", item["id"]))
    print(_host_and(first))
    assert not changed and set(first.values()) != {"absent"}


@pytest.mark.gpu
@pytest.mark.timeout(3600)
def test_transformers_gives_one_reply_to_a_large_frame(real_worker: RealWorkers, tmp_path: Path) -> None:
    """A frame of 1920x1080 sent whole, three times over two processes, once beside a small frame."""
    large = wire_form(synth_video(tmp_path / "large.avi", frames=2, side=1920, height=1080))
    small = wire_form(synth_video(tmp_path / "small.avi", frames=2, side=256))
    items = [{"id": "large", "inputs": {"video": large}}, {"id": "small", "inputs": {"video": small}}]
    found = []
    for requests in ((items[:1], items), (items[:1],)):
        worker = real_worker("video.describe_scene", "transformers")
        found += [_asked(worker, request, long_side_px=1920)["large"] for request in requests]
    print(_host_and({"large": found[0]}))
    assert len(set(found)) == 1 and found[0] != "absent"
