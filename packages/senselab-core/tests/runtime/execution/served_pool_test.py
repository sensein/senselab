"""`served`: a worker is live whenever its class has waiting tickets, and closing the helper leaves no worker thread."""

import threading
from collections.abc import Iterator
from pathlib import Path

import pytest
from pool_stack_fixture import packaged, planned, registry, scoring
from senselab_core.runtime.execution.run import start
from senselab_core.testing import pools
from senselab_core.testing.pools import POOL_PROFILE, served
from senselab_core.vendor.pydra.workers.pool.samples import host_memory

pytestmark = pytest.mark.contract

TASK = scoring("served_pool_test.score")
NEVER_IDLE = 10**9
"""An `idle_polls` no test reaches (decades of polls at the profile's `poll_s`): a worker under it never idles out."""


@pytest.fixture(autouse=True)
def stack(tmp_path: Path) -> Iterator[None]:
    """This module's registry, every env this interpreter under an MIT lock; the cache under `tmp_path`."""
    with packaged(registry(TASK), tmp_path / "cache"):
        yield


def test_a_run_submitted_after_the_first_worker_idled_out_completes(tmp_path: Path) -> None:
    """The first job arrives after the worker started at open has exited idle; another worker serves it."""
    placed, values = planned(TASK, POOL_PROFILE, ["a", "b"])
    with served(tmp_path / "pool", store=tmp_path / "store") as (session, pool):
        first = pool.threads[0]
        first.join(timeout=30)  # a hang cap only: the worker exits after `idle_polls` empty polls
        assert not first.is_alive()
        assert (pool.codes, pool.workers[0].polls) == ([0], POOL_PROFILE.pool.idle_polls)
        run = start(placed, session, values=values)
        assert run.wait(timeout=30).done
    assert sorted(str(given.outputs["value"]) for _, given in run.results()) == ["a", "b"]  # type: ignore[union-attr]


def test_closing_the_helper_stops_its_workers_without_waiting_for_them_to_idle_out(tmp_path: Path) -> None:
    """Closing `served` stops its workers: under an idle window no test outlives, each has exited when it returns.

    A worker that exited without reaching `idle_polls` empty polls was stopped, not idled out; no thread the helper or
    the pool's workers started is alive.
    """
    profile = POOL_PROFILE.model_copy(update={"pool": POOL_PROFILE.pool.model_copy(update={"idle_polls": NEVER_IDLE})})
    before = set(threading.enumerate())
    placed, values = planned(TASK, profile, ["a"])
    with served(tmp_path / "pool", profile, store=tmp_path / "store") as (session, pool):
        assert start(placed, session, values=values).wait(timeout=30).done
        assert all(t.is_alive() for t in pool.threads)
    try:
        assert pool.codes == [0] and all(w.polls < NEVER_IDLE for w in pool.workers)
        left = [t.name for t in threading.enumerate() if t not in before and t.is_alive()]
        assert left == []
    finally:  # a worker close left running would never idle out: stop it, so the failure does not hang the session
        for worker in pool.workers:
            worker.stop.set()


GIB = 2**30
"""Host byte counts a fake reader gives: one GiB, a size no test process reaches by its own loads."""


def test_since_start_reads_the_bytes_gained_over_the_resident_bytes_at_its_start() -> None:
    """`since_start` subtracts the resident bytes its reader gave when made, keeps None, and gives no negative bytes."""
    held: dict[str, tuple[int, int | None]] = {"now": (5 * GIB, 6 * GIB)}
    gained = pools.since_start(lambda: held["now"])
    held["now"] = (7 * GIB, 8 * GIB)
    assert gained() == (2 * GIB, 3 * GIB)
    held["now"] = (4 * GIB, None)
    assert gained() == (0, None)


def test_a_served_worker_reads_the_host_bytes_gained_since_it_started(tmp_path: Path) -> None:
    """A worker on a thread of this process measures what the process gained since it started, not the session's.

    The process held its interpreter and imports before the worker started, so the worker's bytes are fewer.
    """
    before, _ = host_memory()
    with served(tmp_path / "pool", store=tmp_path / "store") as (_, pool):
        gained, _ = pool.workers[0].memory()
    assert gained is not None and before is not None and gained < before
