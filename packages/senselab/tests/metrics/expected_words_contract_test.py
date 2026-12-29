"""`metrics.expected_words` as a declared task: the generated contract."""

from typing import Any

import pytest
from senselab_core.kernel.declare import REGISTRY
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases

pytestmark = pytest.mark.contract


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=packaged_lock_records("senselab"))
        if name.startswith(("metrics.expected_words::", "metrics.expected_words/numpy::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and its backend satisfy the generated contract."""
    case()
