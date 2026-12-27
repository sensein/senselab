"""One worker for the steps of `sweep_events` over the stub frames, whose model says nothing of the first window."""

from collections.abc import Mapping
from typing import Any

import stub_crop_fixture
from senselab.multimodal.frames import StubFrames
from senselab.multimodal.vllm_engine import Generated
from senselab.signal.tasks import windows_video
from senselab.video.tasks.localize_events import glimmer
from senselab.video.tasks.localize_events.glimmer_backend import GlimmerParams
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.wire import wire_form

NO_AUDIO = wire_form(Absent(cause_class="content", cause="no-audio"))


class FirstFails(glimmer.StubGlimmer):
    """The stub engine, but for the window at the recording's start, whose reply holds no answer."""

    def ask(self, question: glimmer.Question, given: Mapping[str, Any]) -> str:
        """Queue `question` and return its name."""
        name = super().ask(question, given)
        if question.window_ns[0] == 0:
            self.held[name] = Generated("I cannot say.", "stop")
        return name


def load(init: Mapping[str, Any]) -> StubFrames:  # noqa: ARG001 - the stub needs nothing
    """Return the frame reader."""
    return StubFrames()


def handle(state: StubFrames, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Do the step whose inputs the items have."""
    ports = items[0]["inputs"].keys()
    if ports == {"series", "spans"}:
        return stub_crop_fixture.handle(state, items, params)
    if ports == {"series"}:
        return windows_video.handle(state, stub_crop_fixture.wired(items), params)
    if ports == {"video"}:
        return [{"outputs": {"audio": NO_AUDIO}} for _ in items]
    worker = glimmer.load({"stub": True, "device": "cpu"})
    own = GlimmerParams.model_validate(params["backend_params"]).model_dump(mode="json")
    worker.engine, worker.settings = FirstFails(), own["settings"]
    return glimmer.handle(worker, stub_crop_fixture.wired(items), {**params, "backend_params": own})


def state_bytes(state: StubFrames) -> int:  # noqa: ARG001 - the stub holds nothing
    """Return 0."""
    return 0
