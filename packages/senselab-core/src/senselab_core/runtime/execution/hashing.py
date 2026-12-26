"""The registered digests of the values a compiled node's record holds; no senselab version enters a record.

A value read by content (`InputRef`, `PortRef`, `ElementRef`, a kernel value) digests as `content_digest`: an exact
value by its identity alone, a quantised one with its hasher; a clip through a span-keyed port (`TaskSpec.span_keyed`)
by its identity at its span (`placed_identity`); an accepted `Absent` by its class and cause. `CallIdentity`,
`GraphScope`, `EnvLock` and the worker's `WorkerSpec` digest by their own tags. Every one is registered unversioned
(`versioned=False`).
"""

import functools

from senselab_worker.digest import identity_digest

from senselab_core.kernel._base import Frozen
from senselab_core.kernel.content import input_identity, placed_identity
from senselab_core.kernel.declare import kernel_types
from senselab_core.kernel.identity import CALL_TAG, EXACT_SLICE, CallIdentity, EnvLock, content_digest
from senselab_core.runtime.execution.absence import from_pydra
from senselab_core.runtime.execution.executor import ElementRef, GraphScope, InputRef, PortRef, WorkerSpec
from senselab_core.vendor.pydra.engine.absent import Absent as PydraAbsent
from senselab_core.vendor.pydra.utils.digest import register_digest

SCOPE_TAG = "senselab_scope@1"
"""The registered digest tag of a `GraphScope`."""
WORKER_TAG = "senselab_worker@1"
"""The registered digest tag of a `WorkerSpec`, its key projection."""


def _keyed(identity: str, span_ns: tuple[int, int] | None, span_keyed: bool) -> str:
    """Return the identity a reference is keyed by: a span-keyed clip's `placed_identity`, else `identity`."""
    return placed_identity(identity, span_ns) if span_keyed and span_ns is not None else identity


def _kernel(value: Frozen) -> str:
    return content_digest(input_identity(value), EXACT_SLICE)


@functools.cache
def register_identity_digests() -> None:
    """Register, once, the digest of every type a compiled node's record holds, unversioned."""
    digests = {
        InputRef: lambda r: content_digest(_keyed(r.input_identity, r.input_span_ns, r.span_keyed), r.input_hasher),
        PortRef: lambda r: content_digest(_keyed(r.port_identity, r.port_span_ns, r.span_keyed), r.port_hasher),
        ElementRef: lambda r: content_digest(
            _keyed(r.element_identity, r.element_span_ns, r.span_keyed), r.element_hasher
        ),
        PydraAbsent: lambda a: _kernel(from_pydra(PydraAbsent(a.cause))),
        CallIdentity: lambda c: f"{CALL_TAG}:{c.digest()}",
        EnvLock: EnvLock.tagged,
        GraphScope: lambda s: f"{SCOPE_TAG}:{identity_digest(SCOPE_TAG, s.model_dump(mode='json'))}",
        WorkerSpec: lambda w: f"{WORKER_TAG}:{identity_digest(WORKER_TAG, w.key_projection())}",
    }
    for kernel in {t for t in kernel_types().values() if isinstance(t, type) and issubclass(t, Frozen)}:
        digests[kernel] = _kernel
    for type_, digest in digests.items():
        register_digest(type_, digest, replace=True, versioned=False)
