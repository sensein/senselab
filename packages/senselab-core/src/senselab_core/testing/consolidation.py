"""The consolidation inventory (`consolidation@1`): former task variants grouped under one replacement task each.

`load_inventory(path)` reads and validates a `members.yaml`; `open_groups`, `registered_in_closed` and
`digest_mismatches` are the checks the inventory test runs over it.
"""

import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from senselab_worker.digest import file_digest

from senselab_core.runtime.config import load_yaml

FORMAT = "consolidation@1"
TREE = "tree"
"""The mark of a 2.x member: its source as committed beside the inventory."""
_SHA1 = r"^[0-9a-f]{40}$"
_SHA256 = r"^[0-9a-f]{64}$"
_OWNER = re.compile(r"^(?:\d+[a-z]?(?:-\d+)?|Phase \d+|deferred \(triage\))$")
NOT_MIGRATED = "not migrated"
"""The owner and status of a member, or a whole group, that no task will port."""


def owners(owner: str) -> tuple[str, ...]:
    """The plan tasks (`14`, `1b`, `25a`), phases (`Phase 5`) or `deferred (triage)` a comma-separated owner names.

    `not migrated` is an owner of its own; empty when malformed.
    """
    if owner == NOT_MIGRATED:
        return (owner,)
    parts = tuple(p.strip() for p in owner.split(","))
    return parts if all(_OWNER.match(p) for p in parts) else ()


class Member(BaseModel):
    """One former variant: the configuration of its replacement that reproduces it, and its pinned source.

    `mark` is the reference commit of a 1.x source (`src/`), or `tree` for a 2.x source (`packages/`), whose `line`
    and `sha256` are of the file as committed with this inventory.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    task: str
    params: dict[str, Any]
    backend: str | None
    model: str | None
    replaces: str
    line: int = Field(ge=1)
    mark: str = Field(pattern=r"^(?:[0-9a-f]{40}|tree)$")
    source: str
    sha256: str = Field(pattern=_SHA256)
    pool_sha256: str | None = Field(default=None, pattern=_SHA256)
    owner: str
    status: Literal["open", "ported", "not migrated"]
    former_defaults: dict[str, str]
    registered: str | None = None


class Group(BaseModel):
    """Members that compute one output type from one input type, merged into `replacement`@`version`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(pattern=r"^C-\d+$")
    replacement: str
    version: str
    owner: str
    status: Literal["open", "closed", "not migrated"]
    members: tuple[Member, ...] = Field(min_length=1)


class Marks(BaseModel):
    """`pool`: the commit whose `src/` this tree carries; `provisional`: other reference commits and their branch."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    pool: str = Field(pattern=_SHA1)
    provisional: dict[str, str]


class Inventory(BaseModel):
    """Every group, open or closed, with ids dense from `C-1`; at most `ceiling` open."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    format: Literal["consolidation@1"]
    marks: Marks
    ceiling: int = Field(ge=0)
    groups: tuple[Group, ...]

    @model_validator(mode="after")
    def _consistent(self) -> "Inventory":
        if [g.id for g in self.groups] != [f"C-{i}" for i in range(1, len(self.groups) + 1)]:
            raise ValueError("group ids must be dense from C-1: a group is closed, never deleted")
        if len(open_groups(self)) > self.ceiling:
            raise ValueError(f"{len(open_groups(self))} open groups exceed the ceiling {self.ceiling}")
        names = [m.name for g in self.groups for m in g.members]
        if len(names) != len(set(names)):
            raise ValueError("member names must be unique across groups")
        for group in self.groups:
            if not owners(group.owner) or not all(owners(m.owner) for m in group.members):
                raise ValueError(f"{group.id}: an owner must name plan tasks or a phase")
            if group.status == "closed" and any(m.status not in ("ported", NOT_MIGRATED) for m in group.members):
                raise ValueError(f"{group.id}: closed with members not yet ported")
            if (group.owner == NOT_MIGRATED) != (group.status == NOT_MIGRATED) or (
                group.status == NOT_MIGRATED and any(m.status != NOT_MIGRATED for m in group.members)
            ):
                raise ValueError(f"{group.id}: a {NOT_MIGRATED!r} group has that owner and status, as do its members")
            for m in group.members:
                if (m.owner == NOT_MIGRATED) != (m.status == NOT_MIGRATED):
                    raise ValueError(f"{m.name}: a {NOT_MIGRATED!r} member has that owner and status")
                _check_mark(m, self.marks)
        return self


def _check_mark(m: Member, marks: Marks) -> None:
    if (m.mark == TREE) != m.source.startswith("packages/"):
        raise ValueError(f"{m.name}: a source in packages/ has the mark {TREE!r}, and only such a source")
    if m.mark in (TREE, marks.pool):
        if "pool_sha256" in m.model_fields_set:
            raise ValueError(f"{m.name}: pool_sha256 is only for a provisional mark")
    elif m.mark not in marks.provisional or "pool_sha256" not in m.model_fields_set:
        raise ValueError(f"{m.name}: a provisional mark is listed and carries pool_sha256")


def load_inventory(path: Path) -> Inventory:
    """Read and validate a `members.yaml`."""
    return Inventory.model_validate(load_yaml(path, "consolidation inventory"))


def open_groups(inventory: Inventory) -> list[Group]:
    """The groups not yet closed; a `not migrated` group is neither."""
    return [g for g in inventory.groups if g.status == "open"]


def registered_in_closed(inventory: Inventory, declared: Iterable[str]) -> list[str]:
    """Task names still in `declared` that a closed group's members held before their merge."""
    names = set(declared)
    return [m.registered for g in inventory.groups if g.status == "closed" for m in g.members if m.registered in names]


def digest_mismatches(inventory: Inventory, root: Path) -> list[str]:
    """Members whose source under `root` differs from `sha256` (pool mark or tree) or else from `pool_sha256`."""

    def digest(path: Path) -> str | None:
        return file_digest("file@1", path) if path.is_file() else None

    return [
        m.name
        for g in inventory.groups
        for m in g.members
        if digest(root / m.source) != (m.sha256 if m.mark in (inventory.marks.pool, TREE) else m.pool_sha256)
    ]
