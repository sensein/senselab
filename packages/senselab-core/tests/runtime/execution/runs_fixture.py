"""Run a plan on a served pool, read what it gave, and forget stored entries: helpers the runner tests share."""

import os
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from senselab_core.runtime.execution import runner
from senselab_core.runtime.execution.events import TERMINAL, Event, EventLog, read_events
from senselab_core.runtime.execution.executor import ResultRef
from senselab_core.runtime.execution.portable import open_store, read_outputs
from senselab_core.runtime.execution.results import ResultSet
from senselab_core.runtime.execution.run import bind_sources
from senselab_core.runtime.planner import Plan
from senselab_core.testing.pools import POOL_PROFILE, served


def run_served(
    placed: Plan, root: Path, store: Path | None = None
) -> tuple[runner.RunOutcome, dict[str, dict[tuple[int, ...], Any]], list[Event]]:
    """Run `placed` on a pool served under `root` (its store `store`); return its outcome, values and events.

    Every job the run queued reaches a terminal event.
    """
    with served(root / "pool", store=store) as (session, _):
        outcome = runner.PydraRunner(profile=POOL_PROFILE, work_dir=root / "pydra").run_plan(
            placed, session, values=bind_sources(placed), events=EventLog(root / "run", "a1", 1)
        )
        values = {
            node: {r.job.element: stored_value(session.store, r) for r in refs if r.failure is None}
            for node, refs in outcome.results.items()
        }
    events = read_events(root / "run")
    queued = {(e.job.node, e.job.element) for e in events if e.job and e.kind == "queued"}
    ended = {(e.job.node, e.job.element) for e in events if e.job and e.kind in TERMINAL}
    assert queued <= ended, sorted(queued - ended)
    return outcome, values, events


def stored_value(store: Any, ref: ResultRef) -> object:  # noqa: ANN401 - the session's store
    """Return output `value` of the entry `ref` names in `store`."""
    assert ref.entry is not None and ref.output_identity is not None
    outputs = read_outputs(store, ref.entry, ref.output_identity)
    assert outputs is not None
    return outputs.get("value")


def sent(events: Sequence[Event], node: str) -> set[tuple[int, ...]]:
    """Return the elements of `node` the run sent to the pool: each logged `queued` with its key."""
    return {e.job.element for e in events if e.job and e.node == node and e.kind == "queued" and e.key is not None}


def ended(events: Sequence[Event], node: str) -> dict[tuple[int, ...], str]:
    """Return each element of `node` and the kind of its terminal event."""
    return {e.job.element: e.kind for e in events if e.job and e.node == node and e.kind in TERMINAL}


def forget(store: Path, keys: Sequence[str]) -> None:
    """Remove the store's entries of `keys`, as a run stopped before it committed them would have left it."""
    opened = open_store(store, store.parent / "forget-work")
    for key in keys:
        for _, context, _ in opened.stored(key):
            path = opened.entry_path(key, context)
            for parent, _, files in os.walk(path):
                os.chmod(parent, 0o700)
                for name in files:
                    os.chmod(os.path.join(parent, name), 0o600)
            shutil.rmtree(path)


def run_results(placed: Plan, root: Path) -> ResultSet:
    """Run `placed` to its end on a pool served under `root`, its store there; return its results."""
    store = root / "store"
    with served(root / "pool", store=store) as (session, _):
        ran = placed.run(session, store=store)
        assert ran.wait(60).done
        return ran.results()
