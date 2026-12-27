"""`canned_events_fixture` whose model gives an answer that cannot be read for the clip that starts at `UNREAD_NS`."""

from typing import Any

import stub_crop_fixture
from canned_events_fixture import load, state_bytes, step
from senselab.multimodal.frames import StubFrames
from senselab.video.tasks.localize_events import vllm
from senselab.video.tasks.localize_events.vllm_backend import VllmParams
from senselab_worker.units import NS_PER_S

__all__ = ["handle", "load", "state_bytes"]
UNREAD_NS = NS_PER_S


class Rambling(vllm.StubEngine):
    """An engine whose every answer is no list."""

    def answer(self, window: vllm.Window) -> str:  # noqa: ARG002 - the same for every window
        """Return a sentence."""
        return "There may be a red square."


def handle(state: StubFrames, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Do the step whose inputs the items have, the model's one item at a time."""
    done = step(state, items, params)
    if done is not None:
        return done
    own = {**params, "backend_params": VllmParams.model_validate(params["backend_params"]).model_dump(mode="json")}
    answered = []
    for item in stub_crop_fixture.wired(items):
        worker = vllm.load({"stub": True, "device": "cpu"})
        if item["inputs"]["video"]["span"]["start_ns"] == UNREAD_NS:
            worker.engine, worker.settings = Rambling(), own["backend_params"]["settings"]
        answered += vllm.handle(worker, [item], own)
    return answered
