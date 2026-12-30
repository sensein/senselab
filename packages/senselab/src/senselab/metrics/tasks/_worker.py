"""The worker every metric backend shares: `load` and the per-item loop of `handle`.

A metric module's `handle` calls `serve` with its params model and its scorer; the scorer takes the item's input
values by port name, as kernel values, and returns a `Metric`.
"""

from collections.abc import Callable, Mapping
from typing import Any

from pydantic import BaseModel
from senselab_core.kernel._base import Frozen
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import Env
from senselab_core.kernel.results import Metric
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_worker.fake import injected, without_fault
from senselab_worker.faults import ContentFault

from senselab.item_faults import raise_injected

_INIT_KEYS = frozenset({"array_dir", "device", "model"})

HOST_BACKEND: dict[str, Any] = {
    "version": "1",
    "stack": "metric",
    "load_stub": {},
    "batch_invariant": True,
    "devices": ("cpu",),
    "env": Env.host(),
    "requirements": ("numpy",),
}
"""The declaration fields every metric backend shares; each adds `task`, `name` and `worker`."""

Scorer = Callable[[Mapping[str, Any], Any], Metric | Absent]
"""A metric: the item's inputs by port and the validated params, to the `Metric`, or why there is none."""

Notes = Callable[[Mapping[str, Any], Any], list[dict[str, Any]]]
"""The item's inputs and the params, to the notes that stand beside its metric; it may refuse the item."""


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; a metric backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    unknown = sorted(init.keys() - _INIT_KEYS)
    if unknown:
        raise ValueError(f"a metric backend's init takes only {sorted(_INIT_KEYS)}, got {unknown}")


def serve(  # noqa: PLR0913 - the request, the metric's params model, its scorer and its notes
    state: None,
    items: list[dict[str, Any]],
    params: dict[str, Any],
    model: type[BaseModel],
    score: Scorer,
    notes: Notes = lambda _inputs, _params: [],
) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"metric": <metric@2.0 wire form>}}` per item, with its `notes` if any, or its fault."""
    faults = injected(params)
    validated = model.model_validate({k: v for k, v in without_fault(params).items() if k != "backend_params"})
    results: list[dict[str, Any]] = []
    for item in items:
        try:
            raise_injected(item["id"], faults)
            inputs = {port: _kernel(value) for port, value in item["inputs"].items()}
            said = notes(inputs, validated)
            outputs = {"metric": wire_form(score(inputs, validated))}
            results.append({"outputs": outputs, **({"notes": said} if said else {})})
        except Exception as exc:  # noqa: BLE001 - every per-item failure is reported as that item's typed fault
            results.append({"error": exc})
    return results


def _kernel(value: object) -> Any:  # noqa: ANN401 - a kernel value, or a list of them
    if isinstance(value, list):
        return [_kernel(v) for v in value]
    return value if isinstance(value, Frozen) else from_wire_form(value)  # type: ignore[arg-type]


def require_same(what: str, first: object, second: object) -> None:
    """Raise a content fault unless `first == second`; `what` names the compared property."""
    if first != second:
        raise ContentFault(f"the two inputs differ in {what}: {first!r} and {second!r}")
