"""Deleted queue, lease and host-budget names stay deleted; each copy of pydra that stays names its replacement."""

import ast
import dataclasses
import importlib
import typing
from pathlib import Path

import pytest

pytestmark = pytest.mark.logic

PACKAGES = Path(__file__).resolve().parents[3]
DEAD = frozenset(
    {
        "form_batches",
        "Batch",
        "one_node",
        "one_call",
        "ItemCrashedWorker",
        "CorruptItem",
        "WrongKey",
        "MissingItem",
        "Admission",
        "ADMISSION",
        "LeaseBreak",
        "admits",
        "Admits",
        "servable_jobs",
        "FAULT_MARK",
        "item_failure",
        "Orphan",
        "adopting",
        "own_children",
        "subreaper_supported",
        "REAPED_KEPT",
        "SupervisedGroup",
        "LeaseState",
        "BrokenLease",
        "LEASE_SUFFIX",
        "check_bound",
        "MEM_FROM_ALLOCATION",
        "check_host_budget",
        "ClassMemoryUnstated",
    }
)
"""Names no senselab module defines, imports or reads: the deleted queue's, senselab's leases and host-budget check."""
DEAD_MEMBERS = (
    ("senselab_core.runtime.store", "ResultStore"),
    ("senselab_core.runtime.locks", "Lease"),
    ("senselab_core.runtime.execution.supervisor", "Supervisor.orphans"),
    ("senselab_core.runtime.execution.supervisor", "Supervisor.reap"),
    ("senselab_core.runtime.execution_settings", "JobLease.check_bound"),
)
"""Members gone from the module that held them."""
DEAD_KINDS = frozenset({"claimed", "yielded", "verify", "reclaimed"})
"""Run-event kinds no writer logs."""
STAYING = (
    (
        "a pool bound on no progress after a successful listing",
        "senselab_core.runtime.execution.warm",
        "PoolSession.working",
    ),
    ("a pool bound on no progress after a successful listing", "senselab_core.runtime.execution.warm", "claim_leases"),
    (
        "a pool bound on no progress after a successful listing",
        "senselab_core.runtime.execution.executor",
        "NoProgress",
    ),
    ("a public coordinator_live", "senselab_core.runtime.execution.warm", "coordinator_live"),
    ("an in-memory ResultStore", "senselab_core.runtime.execution.runner", "SenselabStore"),
    ("an in-memory ResultStore", "senselab_core.runtime.execution.runner", "_EpochLease"),
)
"""Copies of pydra behaviour that stay until pydra gives their replacement: (that replacement, module, name).

`consolidation.md` (Runtime copies of pydra) names the follow-up of each.
"""


def _member(module: str, dotted: str) -> object:
    found: object = importlib.import_module(module)
    for part in dotted.split("."):
        found = getattr(found, part)
    return found


def _names(tree: ast.AST) -> set[str]:
    """Return every name `tree` defines, imports or reads: functions, classes, assignments, aliases and loads."""
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            found.add(node.name)
        elif isinstance(node, ast.alias):
            found.add(node.asname or node.name.rpartition(".")[2])
        elif isinstance(node, ast.Name):
            found.add(node.id)
    return found


def test_no_dead_runtime_names() -> None:
    """No senselab source outside the vendored pydra names a deleted runtime name, member or event kind."""
    found = sorted(
        f"{path.relative_to(PACKAGES)}: {name}"
        for path in PACKAGES.glob("*/src/**/*.py")
        if "vendor" not in path.relative_to(PACKAGES).parts
        for name in _names(ast.parse(path.read_text(encoding="utf-8"))) & DEAD
    )
    assert found == []
    gone = [f"{m}.{n}" for m, n in DEAD_MEMBERS if _has(m, n)]
    assert gone == []
    events = importlib.import_module("senselab_core.runtime.execution.events")
    assert set(typing.get_args(events.EventKind)) & DEAD_KINDS == set()
    assert "reclaimed" not in {f.name for f in dataclasses.fields(events.RunStatus)}
    assert "lease" not in events.Event.model_fields
    executor = importlib.import_module("senselab_core.runtime.execution.executor")
    assert {"attempt", "admission"} & set(executor.PlanFragment.model_fields) == set()
    assert not any(
        t.startswith("plan-fragment@") for t in importlib.import_module("senselab_worker.digest").IDENTITY_TAGS
    )


def _has(module: str, dotted: str) -> bool:
    try:
        _member(module, dotted)
    except AttributeError:
        return False
    return True


@pytest.mark.parametrize(("replacement", "module", "name"), STAYING, ids=[n for _, _, n in STAYING])
def test_a_copy_that_stays_names_its_replacement(replacement: str, module: str, name: str) -> None:
    """Each copy that stays exists; once pydra gives its replacement it is deleted and moves to `DEAD`."""
    assert replacement and _has(module, name)


@pytest.mark.parametrize(
    ("source", "found"),
    [
        ("from x import admits\n", {"admits"}),
        ("def item_failure(t): ...\n", {"item_failure"}),
        ("class Admission: ...\n", {"Admission"}),
        ("y = FAULT_MARK + 's'\n", {"FAULT_MARK"}),
        ("y = store.verdict(job)\n", set()),
    ],
)
def test_a_planted_name_is_found(source: str, found: set[str]) -> None:
    """A definition, an import or a read of a dead name is found; an attribute of the same spelling is not."""
    assert _names(ast.parse(source)) & DEAD == found
