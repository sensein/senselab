"""`signal.not_requested`: the rows of a step that a pipeline was told to leave out."""

from typing import Any

import pytest
from senselab.signal.tasks import not_requested
from senselab_core.kernel.declare import REGISTRY
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases

LOCK_RECORDS = packaged_lock_records("senselab")


@pytest.mark.logic
def test_the_rows_are_absent_and_not_an_empty_list() -> None:
    """The cause says that nobody looked."""
    [result] = not_requested.handle(None, [{"id": "a", "inputs": {}}], {})
    assert result["outputs"]["rows"] == {
        "format": "absent@1.0",
        "cause_class": "content",
        "cause": "not-requested",
        "source": None,
    }


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("signal.not_requested::", "signal.not_requested/numpy::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()
