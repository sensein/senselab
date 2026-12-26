"""`benchmarks/scale/warm_pool.py`: the per-row verdict, the wait and duration join, and each worker's peak."""

import importlib.util
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from senselab_core.testing.pools import worker_peaks

pytestmark = pytest.mark.logic

SCRIPT = Path(__file__).resolve().parents[4] / "benchmarks" / "scale" / "warm_pool.py"
POLL_S, FIRST_S, SMALL, LARGE, JOBS, RATIO, POLLS = 30.0, 0.25, 100, 10000, 8, 1.2, 8.0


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


def _calls(wait: float) -> dict[str, Any]:
    pool = {"poll_s": POLL_S, "first_poll_s": FIRST_S}
    return {"task": "fake.echo", "calls": SMALL, "pool": pool, "wait_s": {"n": SMALL - 1, "median": wait, "iqr": 0.0}}


def _rows(docs: list[dict[str, Any]], wait: float = POLLS * FIRST_S) -> dict[str, bool]:
    found = _module().verdict([*docs, _calls(wait)], SMALL, LARGE, JOBS, RATIO, POLLS)
    return {r["row"]: r["pass"] for r in found["rows"]}


def test_every_row_passes_inside_its_bound() -> None:
    """A wait of `POLLS` first polls, a peak within the ratio and a slope under the spread pass all three rows."""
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


def test_a_wait_of_half_the_longest_poll_fails_its_row_alone() -> None:
    """The time a warm call spends outside its own work is held to the first poll, not to `poll_s`."""
    docs = [_doc(SMALL, 1, (1.0, 100, 0.01), 0.004), _doc(LARGE, 1, (1.0, 100, 0.01), 0.004)]
    docs.append(_doc(SMALL, JOBS, (1.0, 100, 0.01), 0.004))
    assert _rows(docs, POLL_S / 2) == {"wait": False, "peak": True, "slope": True}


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
