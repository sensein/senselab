"""Content identity: the digest of a value's canonical form under a type hasher (ADR-006)."""

from collections.abc import Mapping

import numpy
from senselab_worker.faults import ContentFault

from senselab_core.kernel._base import Frozen, value_digest
from senselab_core.kernel.identity import (
    EXACT,
    ContentIdentity,
    IdentityPolicy,
    InputIdentity,
    TypeHasher,
    bucket,
    buckets,
    field_pattern,
    index_free,
)
from senselab_core.kernel.signals import PlainText, Recording, RegularGroup, group_content
from senselab_core.kernel.wire import WIRE_FORMATS, wire_form

_WIRE_TYPES = tuple(WIRE_FORMATS.values())
_TYPE_TAGS = {cls: tag.split(".", 1)[0] for tag, cls in WIRE_FORMATS.items()}


def source_identity(value: object) -> str | None:
    """Return the content identity of a file-backed value, or None when `value` is not one.

    A recording holding a stamped group has its own identity and a stamped group the digest of its fields with the
    file's content root; neither holds the path or the stamp's stat fields, so one file at two paths is one identity.
    """
    if isinstance(value, Recording) and any(
        isinstance(g, RegularGroup) and g.source_stamp is not None for g in value.groups.values()
    ):
        return value.identity
    if isinstance(value, RegularGroup) and value.source_stamp is not None:
        return "content:" + value_digest("regular-group-source", {"group": group_content(value)})
    return None


def effective_hasher(value: object, hasher: TypeHasher) -> TypeHasher:
    """Return the hasher `input_identity` applies to `value`: `EXACT` for a source and a text, else `hasher`."""
    return EXACT if isinstance(value, PlainText) or source_identity(value) is not None else hasher


def _is_number(node: object) -> bool:
    if isinstance(node, numpy.ndarray):
        return node.dtype.kind in "iuf"
    return isinstance(node, int | float | numpy.integer | numpy.floating) and not isinstance(node, bool)


def _ignored(path: str, patterns: tuple[str, ...]) -> bool:
    free = index_free(path)
    return any(field_pattern(p).fullmatch(free) for p in patterns)


def _kernel_form(node: Frozen, hasher: TypeHasher) -> object:
    if (own := source_identity(node)) is not None:
        return {"source": own}
    if not isinstance(node, _WIRE_TYPES):
        return {"value": node.canonical_digest()}
    return _canonical(wire_form(node), "", hasher, type(node).identity_ignore)


def _canonical(node: object, path: str, hasher: TypeHasher, ignore: tuple[str, ...]) -> object:
    if isinstance(node, Frozen):
        return _kernel_form(node, hasher)
    if isinstance(node, Mapping):
        children = ((str(k), v, f"{path}.{k}" if path else str(k)) for k, v in node.items())
        return {k: _canonical(v, p, hasher, ignore) for k, v, p in children if not _ignored(p, ignore)}
    if isinstance(node, list | tuple):
        return [_canonical(v, f"{path}[{i}]", hasher, ignore) for i, v in enumerate(node)]
    grid = hasher.grid(path) if _is_number(node) else None
    if grid is None:
        return node
    return buckets(node, grid) if isinstance(node, numpy.ndarray) else bucket(node, grid)  # type: ignore[arg-type]


def canonical_form(value: object, hasher: TypeHasher = EXACT) -> object:
    """Return `value`'s canonical form under `hasher`.

    A kernel value is its wire form without what its type is not made of (`Frozen.identity_ignore`), also when it is
    held in a list or mapping; a file-backed one is its source identity, and one no port carries (no wire form) its
    canonical digest. A leaf matching a precision of `hasher` is its bucket index.
    """
    return _canonical(value, "", hasher, ())


def input_identity(value: object, hasher: TypeHasher = EXACT) -> InputIdentity:
    """Return the content identity of an input `value`: `content:` and a 64-hex digest.

    A text keeps its own identity and a file-backed value its source identity (`source_identity`) under every hasher.
    Any other value has the digest of its canonical form under `hasher`, the hasher included, so an exact and a
    quantised identity of one input differ.

    Raises:
        ValueError: if a kernel value has no wire form.
    """
    if isinstance(value, PlainText):
        return value.identity
    if (own := source_identity(value)) is not None:
        return own
    return "content:" + value_digest(
        "identity-form", {"hasher": hasher.model_dump(), "form": canonical_form(value, hasher)}
    )


class MixedHashers(ContentFault, ValueError):
    """A list or tuple holds kernel values whose types the policy hashes differently, so no one hasher applies."""


def content_identity(value: object, policy: IdentityPolicy) -> ContentIdentity:
    """Return the content identity of `value` under `policy`: `input_identity` under its kernel type's hasher.

    A list or tuple takes the one hasher its members' kernel types have; a value of no kernel type is exact.

    Raises:
        MixedHashers: a list or tuple holds kernel values whose types `policy` hashes differently.
        ValueError: as `input_identity`.
    """
    members: list[object] = list(value) if isinstance(value, list | tuple) else [value]
    tags = {_TYPE_TAGS[type(m)] for m in members if isinstance(m, Frozen) and type(m) in _TYPE_TAGS}
    hashers = {policy.hasher(t) for t in tags}
    if len(hashers) > 1:
        raise MixedHashers(
            f"a value holds kernel types {sorted(tags)}, which policy {policy.name!r} hashes differently"
        )
    return input_identity(value, hashers.pop() if hashers else EXACT)
