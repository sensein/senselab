"""`text.decide` and its backends as declared: the generated contract."""

from typing import Any

import pytest
import senselab._api.modules  # noqa: F401 - declares the backends
from senselab_core.kernel.declare import REGISTRY
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases

pytestmark = pytest.mark.contract


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=packaged_lock_records("senselab"))
        if name.startswith(("text.decide::", "clef::", "clef-flash::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and its backends satisfy the generated contract."""
    case()
