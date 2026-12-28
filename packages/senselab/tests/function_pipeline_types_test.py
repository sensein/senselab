"""pydra's check of a connection against senselab's own rule, over every pair of kernel types and lists of them."""

import itertools

import pytest
from senselab_core.kernel.declare import kernel_types
from senselab_core.kernel.graph import _accepts
from senselab_core.runtime.execution.pipelines.values import PortParser, port_type
from senselab_core.vendor.pydra.engine.lazy import LazyInField

pytestmark = pytest.mark.logic


def _pydra_accepts(source: str, target: str) -> bool:
    try:
        PortParser(port_type(target))(LazyInField(workflow=None, field="f", type=port_type(source)))
    except TypeError:
        return False
    return True


def test_pydra_accepts_a_connection_as_senselab_does() -> None:
    """Protocol types, a subclass, and a list of either are accepted; a list for one item is not."""
    names = {n for kind in kernel_types() for n in (kind, f"list[{kind}]")}
    pairs = list(itertools.product(sorted(names), repeat=2))
    differ = [(s, t, _pydra_accepts(s, t)) for s, t in pairs if _pydra_accepts(s, t) != _accepts(s, t)]
    assert differ == []
