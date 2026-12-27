"""Only what a backend says of its item is a refusal: no fault the pool or senselab makes is one."""

import ast
from pathlib import Path
from typing import Any

import pytest
from senselab_core.runtime.execution import outputs, warm
from senselab_core.runtime.execution.executor import REFUSED_ITEM, FaultRecord
from senselab_core.runtime.worker_client import item_error
from senselab_core.vendor.pydra.workers.pool import faults as pool_faults
from senselab_worker.faults import ContentFault, ResourceFault, UnsupportedInput, WireValueError, item_error_record

pytestmark = pytest.mark.logic

POOL = Path(pool_faults.__file__).parent


def _of_backend(raised: BaseException) -> FaultRecord:
    """Return what a run records of a backend that answers its one item with `raised`."""
    result = item_error("a", item_error_record(raised))
    failed = warm.ItemFailed(FaultRecord.of(result["error"]))
    return FaultRecord.from_pool(warm.classify(failed, "call").to_json(), "TaskError")


@pytest.mark.parametrize(
    ("raised", "refusal"),
    [
        (ContentFault("two channels"), True),
        (UnsupportedInput("no"), True),
        (WireValueError("an output with no wire form"), False),
        (outputs.OutputTypeMismatch("not an Intervals"), False),
        (ValueError("list index out of range"), False),
        (ResourceFault("memory"), False),
        (RuntimeError("cuda"), False),
    ],
)
def test_a_backends_own_content_fault_is_a_refusal_through_the_pool(raised: BaseException, refusal: bool) -> None:
    """The mark survives the wire record, the pool's record and the run's event."""
    record = _of_backend(raised)
    assert record.refusal is refusal
    assert FaultRecord.model_validate(record.model_dump(mode="json")) == record
    assert ("refusal" in record.model_dump(mode="json")) is refusal


def _made_by_the_pool() -> list[tuple[str, ast.Call]]:
    """Return every call in pydra's pool that builds a fault record, with where it is."""
    return [
        (f"{path.name}:{node.lineno}", node)
        for path in sorted(POOL.glob("*.py"))
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "FaultRecord"
    ]


MADE = _made_by_the_pool()


@pytest.mark.parametrize("made", [node for _, node in MADE], ids=[where for where, _ in MADE])
def test_no_fault_the_pool_makes_is_a_refusal(made: ast.Call) -> None:
    """Each is read back as the pool writes it: the constants of its call, any reason of its own, under each kind."""
    order = ("kind", "type", "message", "phase", "reason", "gap")
    given: dict[str, Any] = dict(zip(order, made.args, strict=False)) | {str(k.arg): k.value for k in made.keywords}
    stated = {k: v.value for k, v in given.items() if isinstance(v, ast.Constant)}
    assert stated.get("reason") != REFUSED_ITEM
    for kind in ("content", "resource", "infrastructure", "policy"):
        fault = pool_faults.FaultRecord(**{"kind": kind, "type": "Any", **stated})
        assert not FaultRecord.from_pool(fault.to_json(), "TaskError").refusal


def test_the_pools_faults_were_found() -> None:
    """The sweep reads the pool's own sources."""
    assert "JobCrashedWorker" in {a.value for _, node in MADE for a in node.args if isinstance(a, ast.Constant)}
