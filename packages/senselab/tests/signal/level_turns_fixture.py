"""A host backend that gives a recording's `windows` as its turns, or the `Absent` of `level_rows_fixture.ABSENT`."""

from typing import Any

import numpy
from level_embedding_fixture import load
from level_rows_fixture import ABSENT
from senselab.signal.tasks import series
from senselab_core.kernel.wire import wire_form

__all__ = ["handle", "load"]


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:  # noqa: ARG001 - a worker handle
    """Return, per item, its windows, or what its first sample stands for."""
    made = []
    for item in items:
        level = float(numpy.ravel(series.samples_of(series.series_of(item["inputs"]["audio"])))[0])
        made.append({"outputs": {"turns": wire_form(ABSENT.get(level, item["inputs"]["windows"]))}})
    return made
