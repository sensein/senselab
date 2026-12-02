"""pydra's object hash of senselab values: a kernel value, and an element reference, hash as their content identity."""

import functools
from collections.abc import Iterator

from senselab_core.kernel._base import Frozen
from senselab_core.kernel.content import input_identity
from senselab_core.kernel.declare import kernel_types
from senselab_core.runtime.execution.executor import ElementRef
from senselab_core.vendor.pydra.utils.hash import Cache, register_serializer


def _kernel_bytes(value: Frozen, cache: Cache) -> Iterator[bytes]:  # noqa: ARG001 - pydra's serializer signature
    yield input_identity(value).encode()


def _element_bytes(element: ElementRef, cache: Cache) -> Iterator[bytes]:  # noqa: ARG001 - pydra's serializer signature
    yield element.element_identity.encode()


@functools.cache
def register_kernel_hashes() -> None:
    """Register, once, pydra serializers giving each kernel value type and `ElementRef` its content identity's bytes.

    pydra's hash of a value is its own; it never enters a senselab key.
    """
    for kernel in {t for t in kernel_types().values() if isinstance(t, type) and issubclass(t, Frozen)}:
        register_serializer(kernel)(_kernel_bytes)
    register_serializer(ElementRef)(_element_bytes)
