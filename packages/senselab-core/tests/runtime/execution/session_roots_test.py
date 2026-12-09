"""A caller-owned session's store and root hold its plan's reading, its run directory, records and telemetry."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from runner_test import (  # noqa: F401 - `packaged` is the autouse fixture of the fake stack
    CHAIN_EDGES,
    CHAINED,
    PROFILE,
    _graph,
    packaged,
)
from senselab_core.kernel.dataset import Record, ValueInput
from senselab_core.runtime.call import RunConfig
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.execution.events import read_events, run_dir_of
from senselab_core.runtime.execution.run import Run
from senselab_core.runtime.planner import Plan, plan
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.pools import served

pytest.importorskip("senselab_core.vendor.pydra.engine.submitter")

GRAPH = _graph(CHAINED, CHAIN_EDGES, text="list[json]")
ROWS = [{"text": t} for t in ("one", "two")]


@pytest.fixture(autouse=True)
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """The default cache root: an empty directory under `tmp_path`."""
    found = tmp_path / "cache"
    found.mkdir()
    monkeypatch.setenv("SENSELAB_CACHE", str(found))
    yield found


@pytest.fixture
def profile(tmp_path: Path) -> ExecutionProfile:
    """The pool profile, its measures kept under `tmp_path`: where measures go is the profile's, not the session's."""
    calibration = PROFILE.calibration.model_copy(update={"measures_roots": (str(tmp_path / "measures"),)})
    return PROFILE.model_copy(update={"calibration": calibration})


def _planned(session: Any) -> Plan:  # noqa: ANN401 - a PoolSession
    records = [Record(id=f"r{i}", inputs={k: ValueInput(value=v) for k, v in r.items()}) for i, r in enumerate(ROWS)]
    return plan(GRAPH, RecordSet(records), config=RunConfig(), execution=session.profile, session=session)


def _ran(root: Path, profile: ExecutionProfile) -> Run:
    """Plan and run `GRAPH` on a session over `root` and its own store; return the finished run."""
    with served(root, profile, store=root / "store") as (session, _):
        run = _planned(session).run(session)
        assert run.wait(60).done
        assert run.run_dir == run_dir_of(run.plan.hash, session.root)
    return run


@pytest.mark.contract
def test_caller_owned_session_writes_nothing_under_the_default_cache(
    tmp_path: Path, cache: Path, profile: ExecutionProfile
) -> None:
    """Planning and running on a session over its own store and root leaves the default cache root empty."""
    run = _ran(tmp_path / "pool", profile)
    assert (run.run_dir / "plan.json").is_file()
    assert {e.kind for e in read_events(run.run_dir)} >= {"queued", "finished"}
    assert sorted(cache.rglob("*")) == []


@pytest.mark.contract
def test_two_sessions_with_different_stores_run_one_plan_in_two_run_directories(
    tmp_path: Path, profile: ExecutionProfile
) -> None:
    """One plan run on two sessions over two stores is two runs, each its own first attempt, each computed."""
    first, second = _ran(tmp_path / "a", profile), _ran(tmp_path / "b", profile)
    assert first.plan.hash == second.plan.hash and first.run_dir != second.run_dir
    for run in (first, second):
        assert sorted(p.name for p in (run.run_dir / "attempts").iterdir()) == ["1"]
        assert "cache_hit" not in {e.kind for e in read_events(run.run_dir)}
