"""Content identity: the digest of a value's canonical form under a type hasher (ADR-006)."""

from collections.abc import Callable, Mapping
from functools import partial
from typing import NamedTuple

import numpy
from senselab_worker.digest import npy_digest

from senselab_core.kernel._base import Frozen, HashedArray, value_digest
from senselab_core.kernel.identity import (
    EXACT,
    EXACT_SLICE,
    TIME_STEP_FIELD,
    ContentIdentity,
    IdentityPolicy,
    InputIdentity,
    TypeHasher,
    buckets,
    field_pattern,
    index_free,
    policy_slice,
    quantised,
    resolves,
)
from senselab_core.kernel.media import Video
from senselab_core.kernel.signals import PlainText, Recording, RegularGroup, group_content
from senselab_core.kernel.wire import WIRE_FORMATS, type_tag, wire_form

_WIRE_TYPES = tuple(WIRE_FORMATS.values())


def source_identity(value: object) -> str | None:
    """Return the content identity of a file-backed value, or None when `value` is not one.

    A video and a recording holding a stamped group have their own identity, and a stamped group the digest of its
    fields with the file's content root; none holds the path or the stamp's stat fields, so one file at two paths
    is one identity.
    """
    if isinstance(value, Video):
        return value.identity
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


ByType = Callable[[Frozen], TypeHasher]
"""The hasher a kernel value is canonicalised under, chosen by its type."""


def _kernel_form(node: Frozen, hasher: TypeHasher, by_type: ByType | None) -> object:
    if (own := source_identity(node)) is not None:
        return {"source": own}
    if not isinstance(node, _WIRE_TYPES):
        return {"value": node.canonical_digest()}
    own_hasher = hasher if by_type is None else by_type(node)
    step = getattr(node, TIME_STEP_FIELD, None)
    return _canonical(wire_form(node), "", own_hasher, type(node).identity_ignore, by_type, step)


def _canonical(  # noqa: PLR0913 - the node, its path, the hasher, what is ignored, the per-type hasher, the step
    node: object,
    path: str,
    hasher: TypeHasher,
    ignore: tuple[str, ...],
    by_type: ByType | None = None,
    step: int | None = None,
) -> object:
    if isinstance(node, Frozen):
        return _kernel_form(node, hasher, by_type)
    if isinstance(node, Mapping):
        children = ((str(k), v, f"{path}.{k}" if path else str(k)) for k, v in node.items())
        return {k: _canonical(v, p, hasher, ignore, by_type, step) for k, v, p in children if not _ignored(p, ignore)}
    if isinstance(node, list | tuple):
        return [_canonical(v, f"{path}[{i}]", hasher, ignore, by_type, step) for i, v in enumerate(node)]
    grid = hasher.grid(path, step) if _is_number(node) else None
    if grid is None:
        return node
    if isinstance(node, numpy.ndarray) and resolves(node, grid):
        return HashedArray(npy_digest("npy@1", node, partial(buckets, grid=grid)))
    return quantised(node, grid)


def canonical_form(value: object, hasher: TypeHasher = EXACT) -> object:
    """Return `value`'s canonical form under `hasher`.

    A kernel value is its wire form without what its type is not made of (`Frozen.identity_ignore`), also when it is
    held in a list or mapping; a file-backed one is its source identity, and one no port carries (no wire form) its
    canonical digest. A leaf matching a precision of `hasher` is its bucket index, and an array the digest of its
    bucket indices (`HashedArray`), a frame precision taken at the value's own `time_step_ns`.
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


def placed_identity(identity: str, span_ns: tuple[int, int], source: str | None = None) -> str:
    """Return the identity of a clip of frames identity `identity` cut at `span_ns` of its source's clock.

    With `source`, the content root of the source file, clips cut from two files differ.
    """
    named = {} if source is None else {"source": source}
    return "content:" + value_digest("clip-placement", {"frames": identity, "span_ns": list(span_ns), **named})


class Keyed(NamedTuple):
    """A value's content identity under a policy and the digest of the hashers applied to it (`policy_slice`)."""

    identity: ContentIdentity
    hasher: str


def content_identity(value: object, policy: IdentityPolicy) -> Keyed:
    """Return the content identity of `value` under `policy`, and the digest of the hashers that applied.

    Every kernel value, wherever `value` holds it, is canonicalised under the hasher `policy` gives its own type; a
    text and a file-backed value are exact, and every leaf outside a kernel value is exact. With no hasher but
    `EXACT` applied, the identity is `input_identity(value)` and the hasher digest `EXACT_SLICE`.

    Raises:
        ValueError: as `input_identity`.
    """
    applied: dict[str, TypeHasher] = {}

    def by_type(node: Frozen) -> TypeHasher:
        tag = type_tag(type(node))
        hasher = EXACT if tag is None or isinstance(node, PlainText) else policy.hasher(tag)
        if hasher.canonical != "exact":
            applied[str(tag)] = hasher
        return hasher

    if isinstance(value, PlainText) or source_identity(value) is not None:
        return Keyed(input_identity(value), EXACT_SLICE)
    form = _canonical(value, "", EXACT, (), by_type)
    if not applied:
        return Keyed(
            "content:" + value_digest("identity-form", {"hasher": EXACT.model_dump(), "form": form}), EXACT_SLICE
        )
    hashers = {t: h.model_dump() for t, h in sorted(applied.items())}
    return Keyed("content:" + value_digest("identity-form", {"hashers": hashers, "form": form}), policy_slice(applied))
