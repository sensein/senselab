"""Fixtures of the `signal.*` task tests: run a worker module on kernel values and read its outputs back."""

from types import ModuleType
from typing import Any

import pytest
from senselab_core.kernel._base import Frozen
from senselab_core.kernel.declare import TaskSpec
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.audio_io import READER
from senselab_core.testing.signal_samples import Refused, Run


def _items(module: ModuleType, inputs: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the one item of `inputs`, with None for each input of the module's task that is left out."""
    specs = [spec for o in vars(module).values() if isinstance(spec := getattr(o, "spec", None), TaskSpec)]
    left_out = dict.fromkeys(p for spec in specs for p in spec.optional)
    wired = left_out | {p: wire_form(v, READER) if isinstance(v, Frozen) else v for p, v in inputs.items()}
    return [{"id": "a", "inputs": wired}]


def _read(form: object) -> object:
    if isinstance(form, list):
        return [_read(f) for f in form]
    return from_wire_form(form) if isinstance(form, dict) else form


@pytest.fixture
def run() -> Run:
    """Return `run(module, params, **inputs)`: the module's worker on one item, its outputs as kernel values."""

    def call(module: ModuleType, params: dict[str, Any], **inputs: Any) -> dict[str, Any]:  # noqa: ANN401
        [result] = module.handle(None, _items(module, inputs), {**params, "backend_params": {}})
        assert "error" not in result, result["error"]
        return {port: _read(form) for port, form in result["outputs"].items()}

    return call


@pytest.fixture
def refused() -> Refused:
    """Return `refused(module, params, **inputs)`: the error the module's worker reports for one item."""

    def call(module: ModuleType, params: dict[str, Any], **inputs: Any) -> BaseException:  # noqa: ANN401
        [result] = module.handle(None, _items(module, inputs), {**params, "backend_params": {}})
        assert "outputs" not in result, result["outputs"]
        error = result["error"]
        assert isinstance(error, BaseException)
        return error

    return call
