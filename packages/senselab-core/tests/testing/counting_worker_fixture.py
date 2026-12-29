"""The fake worker, with a note that counts one `new_count` in each result that is no error."""

from typing import Any

from senselab_worker import fake
from senselab_worker.notes import validation

load = fake.load


def handle(state: Any, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:  # noqa: ANN401
    """Return the fake's results, each output with its note."""
    note = {"notes": [validation("fake", {"new_count": 1})]}
    return [{**r, **note} if "outputs" in r else r for r in fake.handle(state, items, params)]
