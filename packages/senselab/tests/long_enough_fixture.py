"""A tool that returns a `bool`, `test.long_enough`, and the host worker that runs it: is a recording over 2.5 s?"""

from collections.abc import Mapping
from typing import Any

from senselab._api.call import ConfiguredTask
from senselab_core.kernel.declare import BackendSpec, Env, Registry, TaskParams, TaskSpec

LONG_ENOUGH = TaskSpec(
    name="test.long_enough",
    version="1",
    kind="transform",
    inputs={"audio": "Audio"},
    outputs={"ok": "bool"},
    params=TaskParams,
)
BACKEND = BackendSpec(
    task=LONG_ENOUGH.name,
    name="long_enough",
    version="1",
    stack="dsp",
    env=Env.host(),
    devices=("cpu",),
    batch_invariant=True,
    worker=__name__,
    load_stub={},
)
REGISTRY = Registry()
REGISTRY.add_task(LONG_ENOUGH)
REGISTRY.add_backend(BACKEND)


class LongEnough(ConfiguredTask):
    """The configured `test.long_enough`, as the generated classes are."""

    name = LONG_ENOUGH.name
    registry = REGISTRY

    def __init__(self) -> None:
        """Configure it; it has no model and no params."""
        super().__init__(None, {}, None)

    def __call__(self, audio: Any) -> Any:  # noqa: ANN401 - as the generated classes
        """Run this task on the input."""
        return self._run({"audio": audio})


def load(init: Mapping[str, Any]) -> object:  # noqa: ARG001 - nothing is loaded
    """Return no state."""
    return None


def state_bytes(state: object) -> int:  # noqa: ARG001 - there is none
    """Return the size of the state."""
    return 0


def handle(state: object, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:  # noqa: ARG001
    """Return whether each item's recording is over 2.5 s."""
    heard = [item["inputs"]["audio"] for item in items]
    return [{"outputs": {"ok": audio.frames / audio.sampling_rate > 2.5}} for audio in heard]
