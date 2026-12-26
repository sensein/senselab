"""`benchmarks/scale/warm_pool.py`: the per-row verdict, the wait and duration join, and each worker's peak."""

import importlib.util
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from senselab_core.testing.pools import Poller, worker_peaks
from senselab_core.vendor.pydra.workers.pool.settings import PoolSettings

pytestmark = pytest.mark.logic

SCRIPT = Path(__file__).resolve().parents[4] / "benchmarks" / "scale" / "warm_pool.py"
POLL_S, SMALL, LARGE, JOBS, RATIO = 30.0, 100, 10000, 8, 1.2
ON_TIME = {"polls": 2, "scheduled": 3, "waits": [[0.25, 0.25, 0.1], [2.0, 0.5, 2.0]]}


def _module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("warm_pool", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _doc(items: int, jobs: int, measured: tuple[float, int, float], iqr: float) -> dict[str, Any]:
    wait, peak, median = measured
    return {
        "task": "fake.echo",
        "items": items,
        "jobs": jobs,
        "poll_s": POLL_S,
        "done": True,
        "wait_s": {"n": items, "median": wait, "iqr": 0.0},
        "per_job_s": {"n": items * jobs, "median": median, "iqr": iqr},
        "worker_peak_bytes": {"w0": peak, "w1": peak // 2},
    }


def _calls(report: dict[str, Any]) -> dict[str, Any]:
    polls = [{"claim": ON_TIME, "report": ON_TIME}, {"claim": ON_TIME, "report": report}]
    return {"task": "fake.echo", "calls": SMALL, "wait_s": {"n": 2, "median": POLL_S, "iqr": 0.0}, "polls": polls}


def _rows(docs: list[dict[str, Any]], report: dict[str, Any] = ON_TIME) -> dict[str, bool]:
    found = _module().verdict([*docs, _calls(report)], SMALL, LARGE, JOBS, RATIO)
    return {r["row"]: r["pass"] for r in found["rows"]}


def test_every_row_passes_inside_its_bound() -> None:
    """Calls found on schedule, however many seconds that took, a peak within the ratio and a slope under the spread."""
    docs = [_doc(SMALL, 1, (1.0, 100, 0.010), 0.004), _doc(LARGE, 1, (1.0, 110, 0.010), 0.004)]
    docs.append(_doc(SMALL, JOBS, (1.0, 100, 0.010 + 0.0001 * (JOBS - 1)), 0.004))
    assert _rows(docs) == {"wait": True, "peak": True, "slope": True}


@pytest.mark.parametrize(
    ("row", "small", "large", "many"),
    [
        ("peak", (1.0, 100, 0.010), (1.0, 121, 0.010), 0.010),
        ("slope", (1.0, 100, 0.010), (1.0, 100, 0.010), 0.010 + 0.005 * (JOBS - 1)),
    ],
    ids=["peak-over-ratio", "slope-over-spread"],
)
def test_a_row_past_its_bound_fails_alone(
    row: str, small: tuple[float, int, float], large: tuple[float, int, float], many: float
) -> None:
    """Each row fails on its own measure only."""
    docs = [_doc(SMALL, 1, small, 0.004), _doc(LARGE, 1, large, 0.004), _doc(SMALL, JOBS, (1.0, 100, many), 0.004)]
    rows = _rows(docs)
    assert rows[row] is False and all(v for k, v in rows.items() if k != row)


@pytest.mark.parametrize(
    "late", [{"polls": 4}, {"waits": [[0.25, 0.25, 0.1], [2.1, 0.5, 2.0]]}], ids=["a-poll-too-many", "a-wait-too-long"]
)
def test_a_call_off_its_poll_schedule_fails_the_wait_row_alone(late: dict[str, Any]) -> None:
    """One part of one call past its scheduled polls, or with a wait past its step and its listing cost's, fails."""
    docs = [_doc(items, jobs, (1.0, 100, 0.01), 0.004) for items, jobs in ((SMALL, 1), (LARGE, 1), (SMALL, JOBS))]
    assert _rows(docs, {**ON_TIME, **late}) == {"wait": False, "peak": True, "slope": True}


def test_the_polls_of_a_call_count_from_the_progress_before_it_was_found() -> None:
    """Waits of 1, 2 and 4 s: what is there at 2.5 s is found by the third poll, one spare; a fifth is late."""
    module = _module()
    poller = Poller(PoolSettings(first_poll_s=1.0, poll_s=60.0))

    def found_after(waits: list[float]) -> dict[str, Any]:
        at = 100.0
        poller.log = [(50.0, "progress", 0.0), (60.0, "poll", 0.0), (at, "progress", 0.0)]
        for wait in waits:
            poller.log += [(at + 0.01, "step", wait), (at + 0.02, "wait", wait), (at + wait, "poll", 0.0)]
            at += wait
        poller.log[-1] = (at, "progress", 0.0)
        return dict(module.polled(poller, ready=102.5, by=at + 1.0))

    third, fifth = found_after([1.0, 2.0, 4.0]), found_after([1.0, 2.0, 4.0, 8.0, 16.0])
    assert third == {"polls": 3, "scheduled": 3, "waits": [[1.0, 1.0, 0.0], [2.0, 2.0, 0.0], [4.0, 4.0, 0.0]]}
    assert module.on_schedule(third) and fifth["polls"] == 5 and not module.on_schedule(fifth)


def test_a_missing_or_unfinished_run_fails_its_rows() -> None:
    """Without the large run the peak row fails; a run that did not finish counts as missing."""
    docs = [_doc(SMALL, 1, (1.0, 100, 0.01), 0.004), _doc(SMALL, JOBS, (1.0, 100, 0.01), 0.004)]
    assert _rows(docs)["peak"] is False
    unfinished = {**_doc(LARGE, 1, (1.0, 100, 0.01), 0.004), "done": False}
    assert _rows([*docs, unfinished])["peak"] is False


@dataclass(frozen=True)
class _Event:
    kind: str
    key: str | None
    t_ns: int


class _Store:
    def __init__(self, contexts: dict[str, dict[str, Any]]) -> None:
        self.contexts = contexts

    def stored(self, key: str) -> list[tuple[None, dict[str, Any], str]]:
        return [(None, self.contexts[key], "")] if key in self.contexts else []


def test_a_jobs_wait_runs_from_its_sent_event_to_its_recorded_start() -> None:
    """The wait is the entry's `started` minus the job's last `queued`; the duration is the entry's `ended` minus it."""
    sent = 1_800_000_000
    events = [
        _Event("queued", "a", 0),
        _Event("queued", "a", sent * 10**9),
        _Event("finished", "a", 0),
        _Event("queued", "gone", 0),
    ]
    store = _Store({"a": {"senselab": {"started": _iso(sent + 2.0), "ended": _iso(sent + 2.5)}}})
    waits, durations = _module().job_times(events, store)
    assert waits == pytest.approx([2.0]) and durations == pytest.approx([0.5])


def test_a_job_the_store_served_has_no_wait() -> None:
    """A job served as a `cache_hit` was never sent: its plan-time `queued` gives it no wait or duration."""
    events = [_Event("queued", "hit", 0), _Event("cache_hit", "hit", 1)]
    store = _Store({"hit": {"senselab": {"started": _iso(5.0), "ended": _iso(6.0)}}})
    assert _module().job_times(events, store) == ([], [])


def _iso(seconds: float) -> str:
    return datetime.fromtimestamp(seconds, tz=timezone.utc).isoformat()


def _sample(worker: str, ended: float, peak: int | None) -> dict[str, Any]:
    return {
        "baseline_bytes": 1,
        "batch_size": 1,
        "claim_s": 0.0,
        "cold": False,
        "device_baseline_bytes": None,
        "device_bytes": None,
        "device_peak_bytes": None,
        "ended": ended,
        "hardware": {"cpus": None, "device": "cpu", "gpus": []},
        "key": "k",
        "load_s": 0.0,
        "others": 0,
        "peak_bytes": peak,
        "reload": False,
        "resident_bytes": 1,
        "since_load": 1,
        "task": None,
        "units": None,
        "wall_s": 0.1,
        "worker": worker,
    }


def test_a_workers_peak_is_its_highest_sample_inside_the_window(tmp_path: Path) -> None:
    """Samples outside the run's window, and those with no per-call peak, do not count."""
    samples = tmp_path / "k" / "cpu" / "samples"
    samples.mkdir(parents=True)
    lines = [_sample("w0", 10.0, 5), _sample("w0", 11.0, 9), _sample("w0", 99.0, 50), _sample("w1", 10.5, None)]
    (samples / "w0.jsonl").write_text("".join(json.dumps(s) + "\n" for s in lines))
    assert worker_peaks([tmp_path], 9.0, 20.0) == {"w0": 9}
