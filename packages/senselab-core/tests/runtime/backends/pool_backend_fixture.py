"""A host backend for pool tests whose loads and faults any process can count and plant, through files.

Each load appends its pid to the file `SENSELAB_TEST_LOADS` names. A load raises `MemoryError` while the file
`SENSELAB_TEST_OOM_LOADS` names holds a positive count, taking one from it, and `RuntimeError` while
`SENSELAB_TEST_BROKEN` names an existing file. While the file `SENSELAB_TEST_REFUSED` names holds `load` or `call`,
that step refuses the model (`PrecisionMismatch`) and adds a line to that file. An item sleeps `SENSELAB_TEST_SLEEP_S`
seconds and waits while the file `SENSELAB_TEST_HOLD` names exists, looking every `HOLD_POLL_S`, then returns its input
as `value`. A call with an input that starts with `BROKEN_CALL` raises `RuntimeError`.
"""

import os
import time
from pathlib import Path
from typing import Any

from senselab_worker.precision import PrecisionMismatch

HOLD_POLL_S = 0.05
"""How often a held item looks for its hold file: short against any test's wait, cheap against a poll's cost."""

BROKEN_CALL = "broken"


def _take(variable: str) -> bool:
    """Take one from the count in the file `variable` names; whether there was one to take."""
    named = os.environ.get(variable)
    if not named or not Path(named).is_file():
        return False
    left = int(Path(named).read_text() or 0)
    if left <= 0:
        return False
    Path(named).write_text(str(left - 1))
    return True


def _refuse(step: str) -> None:
    """Refuse the model at `step` when that is planted, counting the refusal."""
    named = Path(os.environ.get("SENSELAB_TEST_REFUSED", os.devnull))
    if named.is_file() and named.read_text().split()[0] == step:
        with named.open("a") as written:
            written.write("refused\n")
        raise PrecisionMismatch("planted: use another model")


def load(init: dict[str, Any]) -> object:
    """Record the load; raise a planted out-of-memory or broken load."""
    loads = os.environ.get("SENSELAB_TEST_LOADS")
    if loads:
        with Path(loads).open("a") as written:
            written.write(f"{os.getpid()}\n")
    if _take("SENSELAB_TEST_OOM_LOADS"):
        raise MemoryError("planted: the load ran out of memory")
    broken = os.environ.get("SENSELAB_TEST_BROKEN")
    if broken and Path(broken).exists():
        raise RuntimeError("planted: the load is broken")
    _refuse("load")
    return init


def handle(state: object, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Answer each item with its input, after the planted sleep and hold; never one that hangs."""
    _refuse("call")
    texts = [str(next(iter(item["inputs"].values()))) for item in items]
    while os.environ.get("SENSELAB_TEST_HANG") in texts:
        time.sleep(HOLD_POLL_S)
    time.sleep(float(os.environ.get("SENSELAB_TEST_SLEEP_S", "0")))
    hold = os.environ.get("SENSELAB_TEST_HOLD")
    while hold and Path(hold).exists():
        time.sleep(HOLD_POLL_S)
    if any(str(next(iter(item["inputs"].values()))).startswith(BROKEN_CALL) for item in items):
        raise RuntimeError("planted: the call is broken")
    return [{"outputs": {"value": text}} for text in texts]
