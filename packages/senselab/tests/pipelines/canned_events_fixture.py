"""One host worker for the video steps of an events pipeline, over the stub frames."""

import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import stub_crop_fixture
from senselab.multimodal.frames import StubFrames
from senselab.signal.tasks import windows_video
from senselab.video.tasks.localize_events import vllm
from senselab.video.tasks.localize_events.vllm_backend import VllmParams
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.wire import wire_form
from senselab_worker.files import output_dir, video_wire

NO_AUDIO = wire_form(Absent(cause_class="content", cause="no-audio"))
CUTS: dict[str, Any] = {"input_types": {"series": "Video"}, "reads_clips": True}
STEPS: dict[str, dict[str, Any]] = {"multimodal.demux": {}, "signal.windows": CUTS, "signal.crop": CUTS}
"""The steps `handle` does for every events pipeline, with what their backends declare."""


def load(init: Mapping[str, Any]) -> StubFrames:  # noqa: ARG001 - the stub needs nothing
    """Return the frame reader."""
    return StubFrames()


def _copied(item: dict[str, Any], params: Mapping[str, Any]) -> dict[str, Any]:
    video = item["inputs"]["video"]
    source = Path(video["source"])
    return video_wire(Path(shutil.copy(source, output_dir(params) / source.name)), video["anchor"])


def step(state: StubFrames, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]] | None:
    """Do a step of `STEPS`, or standardize, which copies the video; None for the model's step."""
    ports = items[0]["inputs"].keys()
    if ports == {"series", "spans"}:
        return stub_crop_fixture.handle(state, items, params)
    if ports == {"series"}:
        return windows_video.handle(state, stub_crop_fixture.wired(items), params)
    if ports == {"video"} and "profile" in params:
        return [{"outputs": {"video": _copied(item, params)}} for item in stub_crop_fixture.wired(items)]
    return [{"outputs": {"audio": NO_AUDIO}} for _ in items] if ports == {"video"} else None


def handle(state: StubFrames, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Do the step whose inputs the items have, the model's with the default backend's stub engine."""
    done = step(state, items, params)
    if done is not None:
        return done
    own = VllmParams.model_validate(params["backend_params"]).model_dump(mode="json")
    worker = vllm.load({"stub": True, "device": "cpu"})
    return vllm.handle(worker, stub_crop_fixture.wired(items), {**params, "backend_params": own})


def state_bytes(state: StubFrames) -> int:  # noqa: ARG001 - the stub holds nothing
    """Return 0."""
    return 0
