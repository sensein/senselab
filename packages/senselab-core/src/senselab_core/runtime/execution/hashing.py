"""pydra's object hash of senselab values: a kernel value, and an element reference, hash as their content identity."""

from collections.abc import Iterator

from pydra.utils.hash import Cache, register_serializer

from senselab_core.kernel._base import Frozen
from senselab_core.kernel.content import input_identity
from senselab_core.runtime.execution.executor import ElementRef


def _kernel_bytes(value: Frozen, cache: Cache) -> Iterator[bytes]:  # noqa: ARG001 - pydra's serializer signature
    yield input_identity(value).encode()


def _element_bytes(element: ElementRef, cache: Cache) -> Iterator[bytes]:  # noqa: ARG001 - pydra's serializer signature
    yield element.element_identity.encode()


def register_kernel_hashes() -> None:
    """Register pydra serializers giving a kernel value, and an `ElementRef`, the bytes of its content identity.

    pydra's hash of a value is its own; it never enters a senselab key.
    """
    register_serializer(Frozen)(_kernel_bytes)
    register_serializer(ElementRef)(_element_bytes)
