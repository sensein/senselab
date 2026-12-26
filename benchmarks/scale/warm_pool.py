"""Warm-pool measurements of one task: queue-to-claim wait, each pool worker's peak RSS, and per-job time.

`uv run python benchmarks/scale/warm_pool.py run --profile PROFILE --task TASK --items N --jobs K --params JSON
--vary NAME=V0,V1,... --data DIR --out FILE`

plans TASK over N records with K nodes of it per record (node i takes `NAME` = `Vi`, so their keys differ), runs it on
the profile's warm pool into this process's cache root, and writes one document. For each job, the wait is the time from
the coordinator forming it for the pool (its `started` event) to its call starting in a worker (the `started` its store
entry records), so it holds the rest of its batch's forming, the queue wait and the claim. Per-job time is that call's
own duration. Each pool worker's peak RSS is the highest host peak its calibration samples of this run record. A
`fake.echo` record is a `payload` mapping; any other task's first input is a one-second tone file written under DIR.

`uv run python benchmarks/scale/warm_pool.py calls --profile PROFILE --task TASK --items N --params JSON --data DIR
--out FILE`

runs TASK over N records as N calls one after the other on one session, whose worker stays warm, and splits
each call's time: `claim` from submission to its start in a worker, `work` its own duration, `report` from its end to
its result. The first call, which starts the worker, is written apart.

`uv run python benchmarks/scale/warm_pool.py verdict --small N --large M --jobs K --rss-ratio R --wait-polls W FILE...`

reads the run documents and prints one JSON verdict, with one row per task and measure:
- `wait`: over N warm calls one after the other, the median of `claim` plus `report` is at most W of the profile's
  `pool.first_poll_s`;
- `peak`: the largest worker peak at M items is within R times that at N items (one job per record);
- `slope`: the per-job slope, `(median per-job time at K jobs - median at 1) / (K - 1)`, is below the per-item spread,
  the interquartile range of per-job time at 1 job (both at N items).
Each row carries its numbers and `pass`; the verdict passes when every row does. A row missing its runs fails.
"""

import argparse
import json
import statistics
import sys
import time
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from senselab_core.kernel.graph import Edge, Graph, TaskNode
from senselab_core.runtime.call import TaskCall, packaged
from senselab_core.runtime.config import load_yaml
from senselab_core.runtime.datasets import from_records
from senselab_core.runtime.execution.calls import call
from senselab_core.runtime.execution.events import read_events, run_dir_of
from senselab_core.runtime.execution.portable import JOB
from senselab_core.runtime.execution.run import results_root
from senselab_core.runtime.execution.warm import PoolSession, calibration_root
from senselab_core.runtime.planner import plan
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.runtime.revision import cache_root
from senselab_core.testing.pools import worker_peaks
from senselab_core.testing.synth import tone_set, write_wav

ECHO = "fake.echo"
"""The fake task, whose record is a JSON payload."""
TONE_S = 1.0
"""Seconds of each record's tone for a task over a recording."""
AMPLITUDE = 0.1
"""The tones' amplitude: well inside full scale."""
QUARTILES = 4
"""`statistics.quantiles` cut points for the interquartile range."""


def graph_of(task: str, params: Mapping[str, Any], vary: str, values: Sequence[Any], jobs: int) -> Graph:
    """Return `jobs` nodes of `task`, node i with `vary` = `values[i]`, each mapped over the records' first input."""
    registry = packaged().registry
    spec = registry.spec(task)
    port, kind = next(iter(spec.inputs.items()))
    nodes, edges = [], []
    outputs: dict[str, str] = {}
    for i in range(jobs):
        call = TaskCall.model_validate(
            {"task": task, "task_version": spec.version, "inputs": {}, "params": {**params, vary: values[i]}}
        )
        nodes.append(
            TaskNode(id=f"n{i}", task=task, task_version=spec.version, params=call.params.model_dump(mode="json"))
        )
        edges.append(Edge(source=f"input.{port}", target=f"n{i}.{port}", kind="map"))
        outputs |= {f"n{i}_{out}": f"n{i}.{out}" for out in spec.outputs}
    return Graph(inputs={port: f"list[{kind}]"}, nodes=tuple(nodes), edges=tuple(edges), outputs=outputs)


def records(task: str, items: int, data: Path) -> list[dict[str, Any]]:
    """Return the `items` records of `task`: a payload each for `fake.echo`, else a tone file each under `data`."""
    port = next(iter(packaged().registry.spec(task).inputs))
    if task == ECHO:
        return [{"id": f"r{i}", "inputs": {port: {"i": i}}} for i in range(items)]
    data.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, audio in enumerate(tone_set(items, (TONE_S,), amplitude=AMPLITUDE)):
        path = data / f"r{i:06d}.wav"
        if not path.is_file():
            write_wav(audio, path)
        rows.append({"id": f"r{i}", "inputs": {port: path}})
    return rows


def _seconds(text: str) -> float:
    return datetime.fromisoformat(text).timestamp()


def _call_times(store: Any, key: str) -> tuple[float, float] | None:  # noqa: ANN401 - a PortableStore
    """Return when the call of the job `key` started and ended, as its store entry records, or None."""
    sections = (context.get(JOB, {}) for _, context, _ in store.stored(key))
    return next(
        ((_seconds(s["started"]), _seconds(s["ended"])) for s in sections if s.get("started") and s.get("ended")), None
    )


def job_times(events: Sequence[Any], store: Any) -> tuple[list[float], list[float]]:  # noqa: ANN401 - a PortableStore
    """Return each executed job's wait (sent to started) and its call's duration, from the events and store entries.

    A job is sent at its last `queued` event with its key; a job served as a `cache_hit` was not executed here.
    """
    served = {e.key for e in events if e.kind == "cache_hit"}
    sent = {e.key: e.t_ns / 1e9 for e in events if e.kind == "queued" and e.key is not None and e.key not in served}
    waits, durations = [], []
    for key, at in sent.items():
        if times := _call_times(store, key):
            started, ended = times
            waits.append(started - at)
            durations.append(ended - started)
    return waits, durations


def summary(values: Sequence[float]) -> dict[str, float | int | None]:
    """Return the count, median and interquartile range of `values`."""
    if not values:
        return {"n": 0, "median": None, "iqr": None}
    if len(values) < QUARTILES:
        return {"n": len(values), "median": statistics.median(values), "iqr": None}
    q = statistics.quantiles(values, n=QUARTILES)
    return {"n": len(values), "median": statistics.median(values), "iqr": q[2] - q[0]}


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Plan and run one measurement; return its document."""
    profile = ExecutionProfile.model_validate(load_yaml(args.profile, "execution profile"))
    name, _, raw = args.vary.partition("=")
    values = [json.loads(v) for v in raw.split(",")]
    if len(values) < args.jobs:
        raise SystemExit(f"--vary gives {len(values)} values for {args.jobs} jobs")
    graph = graph_of(args.task, json.loads(args.params), name, values, args.jobs)
    placed = plan(graph, from_records(records(args.task, args.items, args.data)), execution=profile)
    began = time.time()
    started = placed.run()
    status = started.wait()
    ended = time.time()
    events = read_events(run_dir_of(placed.hash))
    waits, durations = job_times(events, started.store())
    roots = [r for r in (calibration_root(profile), cache_root() / "2x" / "pools") if r is not None]
    peaks = worker_peaks(roots, began, ended)
    return {
        "task": args.task,
        "items": args.items,
        "jobs": args.jobs,
        "poll_s": profile.pool.poll_s,
        "done": status.done,
        "counts": dict(status.counts),
        "wall_s": ended - began,
        "wait_s": summary(waits),
        "per_job_s": summary(durations),
        "worker_peak_bytes": peaks,
    }


def calls(args: argparse.Namespace) -> dict[str, Any]:
    """Run the task's records as calls one after the other; return each part of the calls' times."""
    profile = ExecutionProfile.model_validate(load_yaml(args.profile, "execution profile"))
    version = packaged().registry.spec(args.task).version
    params = json.loads(args.params)
    parts: list[dict[str, float]] = []
    with PoolSession(profile, cache_root() / "calls", results_root()) as session:
        for record in records(args.task, args.items, args.data):
            document = {"task": args.task, "task_version": version, "inputs": record["inputs"], "params": params}
            began = time.time()
            result = call(TaskCall.model_validate(document), profile=profile, session=session)
            ended = time.time()
            times = _call_times(session.store, result.checksum)
            if times is None:
                raise SystemExit(f"no entry records the times of call {len(parts)}")
            started, stopped = times
            parts.append({"claim": started - began, "work": stopped - started, "report": ended - stopped})
    first, *warm = parts
    return {
        "calls": args.items,
        "task": args.task,
        "pool": profile.pool.model_dump(mode="json"),
        "first_s": first,
        "warm_s": {part: summary([p[part] for p in warm]) for part in first},
        "wait_s": summary([p["claim"] + p["report"] for p in warm]),
        "total_s": summary([sum(p.values()) for p in warm]),
    }


def _find(docs: Sequence[Mapping[str, Any]], task: str, items: int, jobs: int) -> Mapping[str, Any] | None:
    return next(
        (d for d in docs if (d["task"], d.get("items"), d.get("jobs")) == (task, items, jobs) and d["done"]), None
    )


def verdict(  # noqa: PLR0913 - the runs' sizes and one bound per row
    docs: Sequence[Mapping[str, Any]], small: int, large: int, jobs: int, rss_ratio: float, wait_polls: float
) -> dict[str, Any]:
    """Return the rows of every task in `docs` and whether all pass."""
    rows = []
    for task in sorted({d["task"] for d in docs}):
        one, big, many = _find(docs, task, small, 1), _find(docs, task, large, 1), _find(docs, task, small, jobs)
        warm = next((d for d in docs if (d["task"], d.get("calls")) == (task, small)), None)
        wait = warm["wait_s"]["median"] if warm else None
        bound = wait_polls * warm["pool"]["first_poll_s"] if warm else None
        rows.append(
            {
                "row": "wait",
                "task": task,
                "median_wait_s": wait,
                "bound_s": bound,
                "pass": bool(wait is not None and bound is not None and wait <= bound),
            }
        )
        small_peak = max(one["worker_peak_bytes"].values(), default=None) if one else None
        large_peak = max(big["worker_peak_bytes"].values(), default=None) if big else None
        rows.append(
            {
                "row": "peak",
                "task": task,
                "peak_bytes": {str(small): small_peak, str(large): large_peak},
                "ratio": large_peak / small_peak if small_peak and large_peak else None,
                "pass": bool(small_peak and large_peak and large_peak <= rss_ratio * small_peak),
            }
        )
        base, more = (one["per_job_s"] if one else {}), (many["per_job_s"] if many else {})
        slope = (
            (more["median"] - base["median"]) / (jobs - 1)
            if base.get("median") is not None and more.get("median") is not None
            else None
        )
        spread = base.get("iqr")
        rows.append(
            {
                "row": "slope",
                "task": task,
                "slope_s_per_job": slope,
                "spread_s": spread,
                "pass": bool(slope is not None and spread is not None and slope < spread),
            }
        )
    return {"rows": rows, "pass": bool(rows) and all(r["pass"] for r in rows)}


def main(argv: Sequence[str] | None = None) -> int:
    """Run one measurement, or judge a set of them."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("run", help="plan and run one measurement")
    one.add_argument("--profile", type=Path, required=True, help="a whole execution profile file")
    one.add_argument("--task", required=True)
    one.add_argument("--items", type=int, required=True)
    one.add_argument("--jobs", type=int, required=True, help="nodes of the task per record")
    one.add_argument("--params", required=True, help="the task's params, as JSON")
    one.add_argument("--vary", required=True, help="NAME=V0,V1,...: the param each node takes, one JSON value each")
    one.add_argument("--data", type=Path, required=True, help="where tone records are written")
    one.add_argument("--out", type=Path, required=True)
    several = sub.add_parser("calls", help="run and time calls one after the other")
    several.add_argument("--profile", type=Path, required=True, help="a whole execution profile file")
    several.add_argument("--task", required=True)
    several.add_argument("--items", type=int, required=True, help="calls to make, the first of them cold")
    several.add_argument("--params", required=True, help="the task's params, as JSON")
    several.add_argument("--data", type=Path, required=True, help="where tone records are written")
    several.add_argument("--out", type=Path, required=True)
    judge = sub.add_parser("verdict", help="judge the run documents")
    judge.add_argument("--small", type=int, required=True)
    judge.add_argument("--large", type=int, required=True)
    judge.add_argument("--jobs", type=int, required=True)
    judge.add_argument("--rss-ratio", type=float, required=True)
    judge.add_argument("--wait-polls", type=float, required=True, help="the wait's bound, in `pool.first_poll_s`")
    judge.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args(argv)
    if args.command != "verdict":
        document = run(args) if args.command == "run" else calls(args)
        args.out.write_text(json.dumps(document, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(document, sort_keys=True))
        return 0 if document.get("done", True) else 1
    docs = [json.loads(f.read_text(encoding="utf-8")) for f in args.files]
    found = verdict(docs, args.small, args.large, args.jobs, args.rss_ratio, args.wait_polls)
    print(json.dumps(found, sort_keys=True))
    return 0 if found["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
