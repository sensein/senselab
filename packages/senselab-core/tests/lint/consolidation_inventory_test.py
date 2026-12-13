"""The consolidation inventory: every open group has an owner, closed groups leave the registry, sources stay pinned."""

import hashlib
import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from senselab_core.testing import consolidation

pytestmark = pytest.mark.contract

ROOT = Path(__file__).resolve().parents[4]
MEMBERS = ROOT / "packages" / "senselab" / "tests" / "consolidation" / "members.yaml"
POOL = "a" * 40
PROVISIONAL = "b" * 40

_SCRIPT = ROOT / "scripts" / "check_source_digests.py"
_spec = importlib.util.spec_from_file_location("check_source_digests", _SCRIPT)
assert _spec and _spec.loader
_digests = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("check_source_digests", _digests)
_spec.loader.exec_module(_digests)


def _declared_tasks() -> set[str]:
    declared = _digests.digests_of(_digests.sources_at(ROOT, None))
    return {key.removeprefix("task:") for key in declared if key.startswith("task:")}


def _member(name: str, source: str, text: bytes, **extra: object) -> dict[str, Any]:
    return {
        "name": name,
        "task": "audio.x",
        "params": {},
        "backend": None,
        "model": None,
        "replaces": f"{source}:f",
        "line": 1,
        "mark": POOL,
        "source": source,
        "sha256": hashlib.sha256(text).hexdigest(),
        "owner": "11a",
        "status": "open",
        "former_defaults": {},
        **extra,
    }


def _inventory(groups: list[dict[str, Any]], ceiling: int | None = None) -> dict[str, Any]:
    return {
        "format": "consolidation@1",
        "marks": {"pool": POOL, "provisional": {PROVISIONAL: "ref"}},
        "ceiling": len(groups) if ceiling is None else ceiling,
        "groups": groups,
    }


def _group(index: int, members: list[dict[str, Any]], **extra: object) -> dict[str, Any]:
    return {"id": f"C-{index}", "replacement": "audio.x", "version": "1", "owner": "11a", "status": "open"} | {
        "members": members,
        **extra,
    }


@pytest.fixture(scope="module")
def inventory() -> consolidation.Inventory:
    """The packaged inventory."""
    return consolidation.load_inventory(MEMBERS)


def test_every_open_group_names_an_owner_task(inventory: consolidation.Inventory) -> None:
    """Each open group and each of its members names the plan task that merges it, or the phase that will."""
    assert consolidation.open_groups(inventory)
    for group in consolidation.open_groups(inventory):
        assert consolidation.owners(group.owner), group.id
        assert all(consolidation.owners(m.owner) for m in group.members), group.id
    with pytest.raises(ValidationError, match="owner"):
        consolidation.Inventory.model_validate(_inventory([_group(1, [_member("m", "s.py", b"")], owner="later")]))


@pytest.mark.parametrize("owner", ["not migrated", "deferred (triage)", "Phase 5", "11a, Phase 5"])
def test_owner_accepts_deferral_values(owner: str) -> None:
    """An owner names plan tasks, a phase, `not migrated` or `deferred (triage)`."""
    assert consolidation.owners(owner)
    given = {"owner": owner, "status": "not migrated" if owner == "not migrated" else "open"}
    planted = _inventory([_group(1, [_member("m", "s.py", b"", **given)], **given)])
    assert consolidation.Inventory.model_validate(planted).groups[0].owner == owner


def test_not_migrated_group_is_neither_open_nor_closed(inventory: consolidation.Inventory) -> None:
    """A `not migrated` group holds only `not migrated` members, is not open and does not need its members ported."""
    assert any(g.status == "not migrated" for g in inventory.groups)
    gone = {"owner": "not migrated", "status": "not migrated"}
    planted = consolidation.Inventory.model_validate(
        _inventory([_group(1, [_member("m", "s.py", b"", **gone)], **gone)], ceiling=0)
    )
    assert consolidation.open_groups(planted) == []
    assert consolidation.registered_in_closed(planted, {"m"}) == []
    closed = [_member("p", "s.py", b"", status="ported"), _member("n", "s.py", b"", **gone)]
    assert consolidation.Inventory.model_validate(_inventory([_group(1, closed, status="closed")], ceiling=0))
    with pytest.raises(ValidationError, match="not migrated"):
        consolidation.Inventory.model_validate(_inventory([_group(1, [_member("m", "s.py", b"")], **gone)]))
    with pytest.raises(ValidationError, match="not migrated"):
        consolidation.Inventory.model_validate(
            _inventory([_group(1, [_member("m", "s.py", b"", owner="not migrated")])])
        )


def test_closed_group_members_absent_from_registry(inventory: consolidation.Inventory) -> None:
    """A closed group's registered members are gone from the task registry; a lingering one is named."""
    assert consolidation.registered_in_closed(inventory, _declared_tasks()) == []
    closed = _inventory(
        [_group(1, [_member("m", "s.py", b"", status="ported", registered="old_task")], status="closed")]
    )
    planted = consolidation.Inventory.model_validate(closed)
    assert consolidation.registered_in_closed(planted, {"old_task", "audio.x"}) == ["old_task"]
    with pytest.raises(ValidationError, match="ported"):
        consolidation.Inventory.model_validate(_inventory([_group(1, [_member("m", "s.py", b"")], status="closed")]))


def test_open_group_count_never_increases(inventory: consolidation.Inventory) -> None:
    """Open groups never exceed the recorded ceiling, and a group is closed, never deleted (ids stay dense)."""
    assert len(consolidation.open_groups(inventory)) <= inventory.ceiling
    one = [_member("m", "s.py", b"")]
    with pytest.raises(ValidationError, match="ceiling"):
        consolidation.Inventory.model_validate(_inventory([_group(1, one)], ceiling=0))
    with pytest.raises(ValidationError, match="dense"):
        consolidation.Inventory.model_validate(_inventory([_group(2, one)]))


def test_member_source_digest_matches_reference(inventory: consolidation.Inventory, tmp_path: Path) -> None:
    """Every member's source in this tree is the one its parity ran against; a changed one is named."""
    assert consolidation.digest_mismatches(inventory, ROOT) == []
    (tmp_path / "a.py").write_bytes(b"one")
    (tmp_path / "packages").mkdir()
    (tmp_path / "packages" / "p.py").write_bytes(b"in tree")
    (tmp_path / "b.py").write_bytes(b"pool copy")
    members = [
        _member("pinned", "a.py", b"one"),
        _member("provisional", "b.py", b"at T", mark=PROVISIONAL, pool_sha256=hashlib.sha256(b"pool copy").hexdigest()),
        _member("absent", "c.py", b"at T", mark=PROVISIONAL, pool_sha256=None),
        _member("in_tree", "packages/p.py", b"in tree", mark="tree"),
    ]
    planted = consolidation.Inventory.model_validate(_inventory([_group(1, members)]))
    assert consolidation.digest_mismatches(planted, tmp_path) == []
    (tmp_path / "a.py").write_bytes(b"two")
    (tmp_path / "b.py").write_bytes(b"merged")
    (tmp_path / "c.py").write_bytes(b"arrived")
    (tmp_path / "packages" / "p.py").write_bytes(b"edited")
    assert consolidation.digest_mismatches(planted, tmp_path) == ["pinned", "provisional", "absent", "in_tree"]
    for source, mark in (("packages/p.py", POOL), ("a.py", "tree")):
        with pytest.raises(ValidationError, match="packages/"):
            consolidation.Inventory.model_validate(_inventory([_group(1, [_member("m", source, b"", mark=mark)])]))
    with pytest.raises(ValidationError, match="pool_sha256"):
        consolidation.Inventory.model_validate(_inventory([_group(1, [_member("m", "a.py", b"", mark=PROVISIONAL)])]))
