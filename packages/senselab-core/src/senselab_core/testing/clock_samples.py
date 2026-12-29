"""What a job's result holds once stored, for tests of tasks that give values on clocks of their own."""

from collections.abc import Mapping

from senselab_core.kernel.declare import TaskSpec
from senselab_core.runtime.execution.executor import ValueClocks
from senselab_core.runtime.execution.outputs import as_stored, value_clocks


def stored_clocks(
    spec: TaskSpec, outputs: Mapping[str, object], source: str
) -> tuple[list[int], dict[str, list[ValueClocks]]]:
    """Return the absolute starts the stored form of `outputs` holds, and each list item's recorded clocks.

    `outputs` are a worker's wire outputs for a job whose one input recording is `source`.
    """
    read, stored, _ = as_stored(spec, outputs, frozenset({source}))
    items = {p: [value_clocks(v, frozenset({source})) for v in vs] for p, vs in read.items() if isinstance(vs, list)}
    ports = {p: [value_clocks(v, frozenset({source}))] for p, v in read.items() if not isinstance(v, list)}
    return _starts(stored), items | ports


def _starts(form: object) -> list[int]:
    if isinstance(form, Mapping):
        own = form.get("absolute_start_ns")
        return ([own] if isinstance(own, int) else []) + [s for v in form.values() for s in _starts(v)]
    if isinstance(form, list | tuple):
        return [s for v in form for s in _starts(v)]
    return []
