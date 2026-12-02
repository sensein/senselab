"""The worker of backend `hold`: a request holds `held_mib` MiB on its device, marks this process's pid, then waits.

Each item's output `value` is the digest of its inputs and the params, after `hold_s` seconds; the three are the
request's `backend_params`.
"""

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from senselab_worker.digest import identity_digest

MIB = 2**20  # invariant: bytes in a MiB


@dataclass
class _State:
    device: str
    held: list[object] = field(default_factory=list)


def load(init: dict[str, Any]) -> object:
    """Return the worker's state on `init["device"]`."""
    return _State(str(init.get("device", "cpu")))


def state_bytes(state: object) -> int:  # noqa: ARG001 - no weights
    """Return 0: the worker loads no weights."""
    return 0


def handle(state: object, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Hold `held_mib` MiB on a CUDA device, then mark the pid in `pid_dir`, then wait `hold_s` seconds.

    The mark follows the allocation, so whoever reads it reads the device memory already held.
    """
    assert isinstance(state, _State)
    given = params["backend_params"]
    if state.device.startswith("cuda") and not state.held and given["held_mib"]:
        import torch  # noqa: PLC0415 - only a CUDA run imports torch

        state.held.append(torch.ones(given["held_mib"] * MIB, dtype=torch.uint8, device=state.device))
        torch.cuda.synchronize(state.device)
    Path(given["pid_dir"], str(os.getpid())).write_text(state.device, encoding="utf-8")
    time.sleep(given["hold_s"])
    return [
        {"outputs": {"value": identity_digest("fake-output@1", {"inputs": item["inputs"], "params": params})}}
        for item in items
    ]
