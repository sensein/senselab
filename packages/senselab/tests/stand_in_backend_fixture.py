"""A model-free host backend of every task: each output is a sample of its declared type, and what it read is kept.

A backend's `StandIn` params name the task it stands in for, so one module serves every task of the registry the
runtime reads. A `like` output is the input it is like. Outputs of the same rows (`TaskSpec.same_rows`) have as many.
"""

from pathlib import Path
from typing import Any

import numpy
from senselab_core.kernel._base import Frozen
from senselab_core.kernel.declare import BackendParams, TaskSpec, kernel_types, list_item
from senselab_core.kernel.results import EmbeddingRows, Intervals
from senselab_core.kernel.wire import from_wire_form
from senselab_core.runtime.call import packaged
from senselab_core.testing.values import samples_of
from senselab_core.testing.wire_inputs import WIRE_INPUTS
from senselab_worker.files import OUTPUT_DIR_KEY, video_wire

READ: list[tuple[str, dict[str, Any]]] = []
"""The task and inputs of every item run in this process, in order."""


class StandIn(BackendParams):
    """The task a stand-in backend is declared for."""

    task: str


def load(init: dict[str, Any]) -> object:
    """Return `init` as the state."""
    return init


def _sample(kind: str, port: str, params: dict[str, Any]) -> object:
    """Return a value of port type `kind`, a video's file written where `params` says."""
    item = list_item(kind)
    if item is not None:
        return [_sample(item, port, params)]
    if kind == "Video":
        path = Path(params[OUTPUT_DIR_KEY]) / f"{port}.avi"
        path.write_bytes(b"a video")
        return video_wire(path, {"absolute_start_ns": None, "clock_id": "stand-in"})
    if kind in WIRE_INPUTS:
        return WIRE_INPUTS[kind]("sample", port)
    if kind not in kernel_types():
        return True if kind == "bool" else "sample"
    cls = {"Timed": Intervals}.get(kind, kernel_types()[kind])
    assert issubclass(cls, Frozen)
    return samples_of(cls)[-1]


def _length(value: Any) -> int:  # noqa: ANN401 - the wire form of an `Intervals`
    held = from_wire_form(value)
    assert isinstance(held, Intervals)
    return len(held.start_ns)


def outputs_of(spec: TaskSpec, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, object]:
    """Return a value of each declared output port of `spec`."""
    like = {o: inputs[p] for o, p in spec.like.items() if spec.outputs[o] == spec.inputs[p] != "Video"}
    made = {p: like[p] if p in like else _sample(kind, p, params) for p, kind in spec.outputs.items()}
    counts = [_length(made[p]) for p in spec.same_rows or () if spec.outputs[p] == "Intervals"]
    for port in spec.same_rows or ():
        value = made[port]
        if counts and isinstance(value, EmbeddingRows):
            vectors = numpy.repeat(value.vectors[:1], counts[0], axis=0)
            made[port] = EmbeddingRows(vectors=vectors, missing=value.missing[:1] * counts[0], space=value.space)
    return made


def handle(state: object, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:  # noqa: ARG001 - a worker handle
    """Return, per item, a value of each output port of the task `backend_params` names."""
    name = params["backend_params"]["task"]
    READ.extend((name, dict(item["inputs"])) for item in items)
    return [{"outputs": outputs_of(packaged().registry.spec(name), item["inputs"], params)} for item in items]
