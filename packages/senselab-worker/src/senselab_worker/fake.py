"""A backend whose outputs are hashes of their inputs, with a declared fault model.

Run as `python -m senselab_worker.launch senselab_worker.fake`. Faults come from the request's `params["_fault"]`, an
object of the fields of `FakeFaults`; a worker's `load` binds none.
"""

import json
import os
import subprocess
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Final

import numpy

from senselab_worker.canonical import MAX_SAFE_INT
from senselab_worker.codec import MAX_LINE_BYTES
from senselab_worker.digest import identity_digest, npy_digest
from senselab_worker.faults import ContentFault, InfrastructureFault, ResourceFault

FAULT_KEY = "_fault"
"""The request param that carries the faults to inject; reserved, never a task or backend param."""
EXIT_CRASH = 70
_NONCE_BYTES: Final = 16  # invariant: a 128-bit random nonce


@dataclass(frozen=True)
class FakeFaults:
    """Faults the fake injects; the default injects none.

    Attributes:
        fail_items: item ids that fail with a `ContentFault`.
        oom_items: item ids that fail with `OutOfMemoryError`, a `ResourceFault`.
        crash_after: the process exits abruptly before its next item once it has handled this many.
        batch_coupled: each value also depends on its batch-mates' inputs.
        nondeterministic: each value also depends on fresh random bytes.
        latency_s: seconds spent per item.
        oversize_items: item ids whose value is a string longer than the wire line budget.
        unprintable_items: item ids that fail with `UnprintableFault`, a `ContentFault` that cannot be printed.
        infrastructure_items: item ids that fail with `InfrastructureFault` after a child process writes a line to its
            inherited stdout and one to its stderr, as an engine that did not start does.
        crash_noise_bytes: bytes written to stderr before a `crash_after` exit, then its last line.
        engine_log_lines: lines the child of an `infrastructure_items` item writes to stdout before its last two.
    """

    fail_items: frozenset[str] = frozenset()
    oom_items: frozenset[str] = frozenset()
    crash_after: int | None = None
    batch_coupled: bool = False
    nondeterministic: bool = False
    latency_s: float = 0.0
    oversize_items: frozenset[str] = frozenset()
    unprintable_items: frozenset[str] = frozenset()
    infrastructure_items: frozenset[str] = frozenset()
    crash_noise_bytes: int = 0
    engine_log_lines: int = 0

    @classmethod
    def from_json(cls, value: object) -> "FakeFaults":
        """Build from a JSON object with any of the fields; item id lists become frozensets.

        Raises:
            TypeError: if `value` is not an object or names an unknown field.
        """
        if not isinstance(value, dict):
            raise TypeError(f"faults must be an object, got {type(value).__name__}")
        fields: dict[str, Any] = {k: frozenset(v) if k in _ID_SETS else v for k, v in value.items()}
        return cls(**fields)


_ID_SETS = ("fail_items", "oom_items", "oversize_items", "unprintable_items", "infrastructure_items")


class OutOfMemoryError(ResourceFault):
    """Out of memory, named as model frameworks name it."""


class UnprintableFault(ContentFault):
    """A content fault whose `__str__` and `__repr__` raise."""

    def __str__(self) -> str:
        """Raise: this fault cannot be printed."""
        raise RuntimeError("this fault cannot be printed")

    def __repr__(self) -> str:
        """Raise: this fault cannot be printed."""
        raise RuntimeError("this fault cannot be represented")


def injected(params: Mapping[str, Any]) -> FakeFaults:
    """Return the faults `params[FAULT_KEY]` names; none when it is absent.

    Raises:
        TypeError: if it is not an object of the fields of `FakeFaults`.
    """
    return FakeFaults.from_json(params.get(FAULT_KEY, {}))


def without_fault(params: Mapping[str, Any]) -> dict[str, Any]:
    """Return `params` without the reserved fault key."""
    return {k: v for k, v in params.items() if k != FAULT_KEY}


@dataclass
class _State:
    handled: int = field(default=0)


def load(init: dict[str, Any]) -> object:
    """Return the fake's state; `init` may hold only `array_dir`, and the `device`, `dtype` and `model` it ignores.

    Raises:
        ValueError: on any other key.
    """
    unknown = sorted(init.keys() - {"array_dir", "device", "dtype", "model"})
    if unknown:
        raise ValueError(f"fake init takes only array_dir, device, dtype and model, got {unknown}")
    return _State()


def state_bytes(state: object) -> int:
    """Return 0: the fake loads no weights."""
    return 0


def handle(state: object, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return `{"outputs": {"value": identity_digest("fake-output@1", {"inputs", "params"})}}` per item.

    `params["_fault"]` is excluded from the digest; a batch adds `"batch"` and `nondeterministic` a random `"nonce"`.
    Arrays enter it as `npy_digest("npy@1", array)`, integers outside the I-JSON range as their decimal text. A
    non-empty `params["outputs_json"]` is instead returned, parsed, as every item's outputs, and a non-empty
    `params["environ"]` names a variable whose value in this process is every item's `value`.
    """
    if not isinstance(state, _State):
        raise TypeError("state must come from load")
    if params.get("outputs_json"):
        return [{"outputs": json.loads(params["outputs_json"])} for _ in items]
    if params.get("environ"):
        return [{"outputs": {"value": os.environ.get(params["environ"], "")}} for _ in items]
    faults = injected(params)
    rest = _identity_view(without_fault(params))
    batch = [_identity_view(item["inputs"]) for item in items] if faults.batch_coupled else None
    results = []
    for item in items:
        if faults.crash_after is not None and state.handled >= faults.crash_after:
            os.write(2, b"n" * faults.crash_noise_bytes + b"\n")
            print(f"fake crash after {state.handled} items", file=sys.stderr, flush=True)
            os._exit(EXIT_CRASH)
        state.handled += 1
        time.sleep(faults.latency_s)
        try:
            results.append(_one(item, rest, faults, batch))
        except Exception as exc:
            results.append({"error": exc})
    return results


def _one(item: dict[str, Any], params: object, faults: FakeFaults, batch: list[object] | None) -> dict[str, Any]:
    item_id = item["id"]
    if item_id in faults.fail_items:
        return {"error": ContentFault(f"fake failure for item {item_id}")}
    if item_id in faults.oom_items:
        return {"error": OutOfMemoryError(f"fake out of memory for item {item_id}")}
    if item_id in faults.unprintable_items:
        return {"error": UnprintableFault()}
    if item_id in faults.infrastructure_items:
        engine = (
            "import sys; [print('fake engine noise', i) for i in range(int(sys.argv[1]))]; "
            "print('fake engine log on stdout', flush=True); print('fake engine error on stderr', file=sys.stderr)"
        )
        subprocess.run([sys.executable, "-c", engine, str(faults.engine_log_lines)], check=True)
        return {"error": InfrastructureFault(f"fake engine of item {item_id} did not start")}
    if item_id in faults.oversize_items:
        return {"outputs": {"value": "x" * (MAX_LINE_BYTES + 1)}}
    payload = {"inputs": _identity_view(item["inputs"]), "params": params}
    if batch is not None:
        payload["batch"] = batch
    if faults.nondeterministic:
        payload["nonce"] = os.urandom(_NONCE_BYTES).hex()
    return {"outputs": {"value": identity_digest("fake-output@1", payload)}}


def _identity_view(value: object) -> object:
    if type(value) is int and abs(value) > MAX_SAFE_INT:
        return str(value)
    if isinstance(value, numpy.ndarray):
        return npy_digest("npy@1", value)
    if isinstance(value, dict):
        return {k: _identity_view(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_identity_view(v) for v in value]
    return value
