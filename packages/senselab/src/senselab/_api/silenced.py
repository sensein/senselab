"""How much sound a run silenced, in the line its results print, and the recordings that it silenced nothing in."""

import logging
from collections.abc import Mapping

import numpy
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.wire import from_wire_form
from senselab_core.runtime.execution.results import ResultSet
from senselab_worker.units import NS_PER_S

from senselab._api.doubtful_times import named
from senselab.audio.tasks.unwritten_speech import TASK, WITHOUT_SPEECH
from senselab.unread import noted, record_of

logger = logging.getLogger("senselab")

MASKS = ("audio.redact", "audio.mask_spans")
"""The tasks whose output `masked` says where sound was silenced."""


def say_of_run(results: ResultSet) -> None:
    """Give the results of a run that masks sound the line that says how much, and warn where nothing was silenced.

    It also warns of recordings with words in which nobody was heard to speak, where missing words were not looked for.
    A run whose outputs do not include `masked` has no such line.

    Raises:
        FileNotFoundError, OSError, ValueError, LookupError: a stored result cannot be read.
    """
    if results.run is None:
        return
    unheard = [record_of(results.run, step, at) or step for step, at, _ in noted(results.run, TASK, WITHOUT_SPEECH)]
    if unheard:
        logger.warning(
            "words were written, and the diarizer heard nobody speak, in %s. Speech without words was not looked for "
            "there",
            named(unheard),
        )
    if (found := _silenced(results)) is None:
        return
    without = [name for name, ns in found.items() if not ns]
    if any(node.task == TASK for node in results.run.plan.graph.nodes):
        left = "Part of the speech that was not written, and words that were missed, can still be audible"
    else:
        left = "Speech that was not written was not looked for and stays audible, as can words that were missed"
    results.remark = (
        f"silenced: {sum(found.values()) / NS_PER_S:.1f} s in {len(found) - len(without)} of {len(found)} "
        f"recording{'' if len(found) == 1 else 's'}. {left}: listen before sharing."
    )
    if without:
        logger.warning(
            "nothing was silenced in %s. The sound comes back as it was. That does not say that nobody is named: "
            "speech that no model heard is not searched",
            named(without),
        )


def _silenced(results: ResultSet) -> dict[str, int] | None:
    """Return how many ns of each recording are masked, each counted once; None when no output says so."""
    assert results.run is not None
    graph = results.run.plan.graph
    masks = {f"{n.id}.masked" for n in graph.nodes if n.task in MASKS}
    ports = [port for port, source in graph.outputs.items() if source in masks]
    if not ports:
        return None
    rows: dict[str, list[Intervals]] = {}
    for port in ports:
        for name, held in results.outputs(port).items():
            value = from_wire_form(held) if isinstance(held, Mapping) else held
            if isinstance(value, Intervals):
                rows.setdefault(name, []).append(value)
    return {name: _covered(found) for name, found in rows.items()}


def _covered(found: list[Intervals]) -> int:
    starts, ends = (numpy.concatenate([getattr(rows, at) for rows in found]) for at in ("start_ns", "end_ns"))
    covered, reached = 0, None
    for start, end in sorted(zip(starts.tolist(), ends.tolist(), strict=True)):
        first = start if reached is None else max(start, reached)
        covered += max(0, end - first)
        reached = max(first, end)
    return covered
