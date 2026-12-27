"""One worker for the steps of `sweep_events` over the stub frames, whose model says nothing of the first window."""

from collections.abc import Mapping
from typing import Any

import stub_crop_fixture
from canned_events_fixture import load, state_bytes, step
from senselab.multimodal.frames import StubFrames
from senselab.multimodal.vllm_engine import Generated
from senselab.video.tasks.localize_events import glimmer
from senselab.video.tasks.localize_events.glimmer_backend import GlimmerParams

__all__ = ["handle", "load", "state_bytes"]


class FirstFails(glimmer.StubGlimmer):
    """The stub engine, but for the window at the recording's start, whose reply holds no answer."""

    def ask(self, question: glimmer.Question, given: Mapping[str, Any]) -> str:
        """Queue `question` and return its name."""
        name = super().ask(question, given)
        if question.window_ns[0] == 0:
            self.held[name] = Generated("I cannot say.", "stop")
        return name


def handle(state: StubFrames, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Do the step whose inputs the items have, the model's with `FirstFails`."""
    done = step(state, items, params)
    if done is not None:
        return done
    worker = glimmer.load({"stub": True, "device": "cpu"})
    own = GlimmerParams.model_validate(params["backend_params"]).model_dump(mode="json")
    worker.engine, worker.settings = FirstFails(), own["settings"]
    return glimmer.handle(worker, stub_crop_fixture.wired(items), {**params, "backend_params": own})
