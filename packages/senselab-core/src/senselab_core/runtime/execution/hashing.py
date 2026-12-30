"""The registered digests of the values a compiled node's record holds; no senselab version enters a record.

A value read by content (`InputRef`, `PortRef`, `ElementRef`, a kernel value) digests as `content_digest`: an exact
value by its identity alone, a quantised one with its hasher; a clip through a span-keyed port (`TaskSpec.span_keyed`)
by its identity at its span (`placed_identity`), through a source-keyed one by its source file too; an accepted `Absent`
by its class and cause. `CallIdentity`, `GraphScope`, `EnvLock` and the worker's `WorkerSpec` digest by their own tags.
Every one is registered unversioned (`versioned=False`).
"""

import functools
from collections.abc import Iterator

import attrs
from senselab_worker.digest import identity_digest

from senselab_core.kernel._base import Frozen
from senselab_core.kernel.content import input_identity, placed_identity
from senselab_core.kernel.declare import kernel_types
from senselab_core.kernel.identity import CALL_TAG, EXACT_SLICE, CallIdentity, EnvLock, content_digest
from senselab_core.runtime.execution.absence import from_pydra
from senselab_core.runtime.execution.executor import (
    ClipSpanNs,
    ElementRef,
    GraphScope,
    InputRef,
    PortRef,
    WorkerSpec,
    source_of,
)
from senselab_core.vendor.pydra.engine.absent import Absent as PydraAbsent
from senselab_core.vendor.pydra.utils.digest import register_digest
from senselab_core.vendor.pydra.utils.hash import register_serializer

SCOPE_TAG = "senselab_scope@1"
"""The registered digest tag of a `GraphScope`."""
WORKER_TAG = "senselab_worker@1"
"""The registered digest tag of a `WorkerSpec`, its key projection."""


def _keyed(identity: str, span: ClipSpanNs | None, ref: InputRef | PortRef | ElementRef) -> str:
    """Return the identity `ref` is keyed by: a span- or source-keyed clip's `placed_identity`, else `identity`."""
    if span is None or not (ref.span_keyed or ref.source_keyed):
        return identity
    return placed_identity(identity, (span[0], span[1]), source_of(span) if ref.source_keyed else None)


def _kernel(value: Frozen) -> str:
    return content_digest(input_identity(value), EXACT_SLICE)


def _whole(value: Frozen, cache: object) -> Iterator[bytes]:  # noqa: ARG001 - pydra's serializer signature
    """Yield every field of `value`, by which pydra tells a workflow's inputs apart; the code of its class is not read.

    pydra calls it for a constructed workflow (`Workflow.construct`), never for a record, which holds the digest.
    """
    yield f"{type(value).__name__}:{value.model_dump_json()}".encode()


UNSET = attrs.NOTHING
"""The value of a compiled node's input that is left out, which pydra leaves out of the record."""


@functools.cache
def register_identity_digests() -> None:
    """Register, once, the digest of every type a compiled node's record holds, unversioned.

    A record holds no digest of `UNSET`; pydra reads its registration to leave its package out too.
    """
    digests = {
        InputRef: lambda r: content_digest(_keyed(r.input_identity, r.input_span_ns, r), r.input_hasher),
        PortRef: lambda r: content_digest(_keyed(r.port_identity, r.port_span_ns, r), r.port_hasher),
        ElementRef: lambda r: content_digest(_keyed(r.element_identity, r.element_span_ns, r), r.element_hasher),
        PydraAbsent: lambda a: _kernel(from_pydra(PydraAbsent(a.cause))),
        CallIdentity: lambda c: f"{CALL_TAG}:{c.digest()}",
        EnvLock: EnvLock.tagged,
        type(UNSET): repr,
        GraphScope: lambda s: f"{SCOPE_TAG}:{identity_digest(SCOPE_TAG, s.model_dump(mode='json'))}",
        WorkerSpec: lambda w: f"{WORKER_TAG}:{identity_digest(WORKER_TAG, w.key_projection())}",
    }
    for kernel in {t for t in kernel_types().values() if isinstance(t, type) and issubclass(t, Frozen)}:
        digests[kernel] = _kernel
    for type_, digest in digests.items():
        register_digest(type_, digest, replace=True, versioned=False)
    for held in (GraphScope, InputRef, PortRef, ElementRef):
        register_serializer(held)(_whole)
