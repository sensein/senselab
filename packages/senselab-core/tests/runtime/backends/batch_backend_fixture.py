"""A host backend for batched pool tests whose loads, request sizes and faults any process can count and plant.

Each load appends its pid to the file `SENSELAB_TEST_LOADS` names, and raises `MemoryError` while the file
`SENSELAB_TEST_OOM_LOADS` names holds a positive count, taking one from it. Each request appends its size to the file
`SENSELAB_TEST_SIZES` names. An item `fail` is a content fault; while a request also holds `fail`, every other item
of it is a resource fault, so only a request without `fail` serves them. While the file `SENSELAB_TEST_INFRA` names
exists, every item is an infrastructure fault. Any other item answers its input `text` as
`value`, then its `note` if the task has one and it is given.
"""

import os
from pathlib import Path
from typing import Any

from senselab_worker.faults import ContentFault, InfrastructureFault, ResourceFault

FAIL = "fail"
"""The input that is a content fault, and that makes the other items of its request resource faults."""


def _append(variable: str, line: str) -> None:
    named = os.environ.get(variable)
    if named:
        with Path(named).open("a") as written:
            written.write(f"{line}\n")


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


def load(init: dict[str, Any]) -> object:
    """Record the load; raise a planted out-of-memory load."""
    _append("SENSELAB_TEST_LOADS", str(os.getpid()))
    if _take("SENSELAB_TEST_OOM_LOADS"):
        raise MemoryError("planted: the load ran out of memory")
    return init


def handle(state: object, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Record the request's size; answer each item with its input, or the fault its request plants."""
    _append("SENSELAB_TEST_SIZES", str(len(items)))
    values = [f"{item['inputs']['text']}{item['inputs'].get('note') or ''}" for item in items]
    mixed = FAIL in values and len(values) > 1
    infra = os.environ.get("SENSELAB_TEST_INFRA")
    if infra and Path(infra).exists():
        return [{"error": InfrastructureFault("planted: the service was lost")} for _ in values]
    entries: list[dict[str, Any]] = []
    for value in values:
        if value == FAIL:
            entries.append({"error": ContentFault("asked to fail")})
        elif mixed:
            entries.append({"error": ResourceFault("planted: the request ran out of memory")})
        else:
            entries.append({"outputs": {"value": value}})
    return entries


def state_bytes(state: object) -> int:  # noqa: ARG001 - the state is its init, which holds no weights
    """Return 0."""
    return 0
