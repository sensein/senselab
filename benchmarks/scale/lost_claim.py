"""A claim broken mid-call: pydra's pool stops the senselab worker process, and the job commits once from another.

`PYTHONPATH=benchmarks/scale/fake_stack uv run python benchmarks/scale/lost_claim.py --profile PROFILE
--work DIR [--device cuda|cpu] [--hold-s S] [--held-mib M] [--out FILE]`

One `fake.echo` job of backend `hold` runs on `--device` on the profile's pool, its workers processes of this host.
Once the first senselab worker process has marked its pid, the job's claim lease is broken (its holder directory
removed), as a takeover does. The check: that process is gone before the first request's `hold_s` was up and before
the call of the job's one store entry has ended (the entry is committed after it) in a second worker process, and its
pid holds no device memory (`gpu_memory_by_pid`); on `cuda` it held some before the break. One JSON document is
printed, and written to `FILE` when given; the exit status is 0 only when the check passes.
"""

import argparse
import json
import shutil
import sys
import threading
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from senselab_core.runtime import locks
from senselab_core.runtime.call import TaskCall, packaged
from senselab_core.runtime.config import load_yaml
from senselab_core.runtime.datasets import from_records
from senselab_core.runtime.execution.warm import POOLS_DIR, claim_leases
from senselab_core.runtime.planner import one_node_graph, plan
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.runtime.revision import cache_root
from senselab_core.testing.pools import device_bytes
from senselab_core.testing.processes import alive
from senselab_core.testing.waits import until

NOTICE_INTERVALS = 2  # invariant: one renewal interval for the pool to see the break, one for the stop
TASK = "fake.echo"
BACKEND = "hold"
STACK = "bench"


def _break_claims(classes: Sequence[str]) -> list[str]:
    """Remove the holder directory of every claim lease on the queues of `classes`; return the leases broken."""
    broken = []
    for pool in (cache_root() / POOLS_DIR).glob("*/pool"):
        for lease in claim_leases(pool, classes):
            for holder in [p for p in lease.iterdir() if p.is_dir()]:
                shutil.rmtree(holder, ignore_errors=True)
                broken.append(str(lease))
    return broken


def hold_seconds(profile: ExecutionProfile, given: float | None) -> float:
    """Return a request's seconds: `given`, else `NOTICE_INTERVALS` renewal intervals of the profile's lease.

    The pool worker and its beater look at a claim once per renewal interval, so a shorter request ends before a
    break can be seen.

    Raises:
        ValueError: `given` is no longer than one renewal interval.
    """
    renew = float(locks.settings(profile.lease, profile.lease.attribute_delay_s).renew_interval)
    if given is None:
        return NOTICE_INTERVALS * renew
    if given <= renew:
        raise ValueError(
            f"hold_s {given} ends before a broken claim is seen; give more than the renew interval {renew}"
        )
    return given


def _gone_at(pid: int, poll_s: float, hang_s: float) -> float:
    """Return the time at which process `pid` is no longer running."""
    until(lambda: not alive(pid), f"worker process {pid} is gone", poll_s=poll_s, hang_s=hang_s)
    return time.time()


def main(argv: Sequence[str] | None = None) -> int:  # noqa: PLR0915 - one scripted scenario
    """Run the job, break its claim mid-call, and check what stopped and what committed."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--profile", type=Path, required=True, help="a whole execution profile file")
    parser.add_argument("--work", type=Path, required=True, help="a scratch directory of this run")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda", help="the device the job runs on")
    parser.add_argument("--hold-s", type=float, default=None, help="seconds each request takes (`hold_seconds`)")
    parser.add_argument("--held-mib", type=int, default=256, help="device MiB each worker holds during a request")
    parser.add_argument("--poll-s", type=float, default=0.2, help="seconds between two looks at a process or a file")
    parser.add_argument("--hang-s", type=float, default=900.0, help="seconds after which a look fails the run")
    parser.add_argument("--out", type=Path, default=None, help="where to write the verdict")
    args = parser.parse_args(argv)
    profile = ExecutionProfile.model_validate(load_yaml(args.profile, "execution profile"))
    local = profile.substrate.model_copy(update={"kind": "local"})
    preferences = {**profile.stack_preferences, TASK: (STACK,)}
    profile = profile.model_copy(
        update={"substrate": local, "devices": (args.device,), "stack_preferences": preferences}
    )
    pids = args.work / "pids"
    pids.mkdir(parents=True, exist_ok=True)
    hold_s = hold_seconds(profile, args.hold_s)
    params = {"hold_s": hold_s, "held_mib": args.held_mib, "pid_dir": str(pids)}
    spec = packaged().registry.spec(TASK)
    given = {
        "task": TASK,
        "task_version": spec.version,
        "inputs": {},
        "params": {},
        "backend_params": {BACKEND: params},
    }
    task = TaskCall.model_validate(given)
    graph = one_node_graph(task, packaged().registry, every_port=True)
    placed = plan(graph, from_records([{"id": "r0", "inputs": {"payload": {"n": 0}}}]), execution=profile)
    run = placed.run()
    status: list[Any] = []
    waiter = threading.Thread(target=lambda: status.append(run.wait()), daemon=True)
    waiter.start()
    until(lambda: any(pids.iterdir()), "the first worker marked its pid", poll_s=args.poll_s, hang_s=args.hang_s)
    [marker] = list(pids.iterdir())
    first, marked_at = int(marker.name), marker.stat().st_mtime
    held_before = device_bytes(first)
    classes = sorted(profile.resource_classes)
    broken = _break_claims(classes)
    gone_at = _gone_at(first, args.poll_s, args.hang_s)
    held_after = device_bytes(first)
    waiter.join(args.hang_s)
    done = bool(status) and status[0].done
    keys = sorted({k for _, given in run.results() for k in getattr(given, "keys", {}).values()}) if done else []
    entries = [context for key in keys for _, context, _ in run.store().stored(key)]
    ended = [datetime.fromisoformat(context["senselab"]["ended"]).timestamp() for context in entries]
    started = [datetime.fromisoformat(context["senselab"]["started"]).timestamp() for context in entries]
    committed_at = max(ended, default=None)
    workers = sorted(int(p.name) for p in pids.iterdir())
    verdict = {
        "hash": placed.hash,
        "done": done,
        "broken": broken,
        "first_pid": first,
        "workers": workers,
        "device_bytes_before": held_before,
        "device_bytes_after": held_after,
        "hold_s": hold_s,
        "first_marked_at": marked_at,
        "first_gone_at": gone_at,
        "committed_at": committed_at,
        "committed_call_started_at": min(started, default=None),
        "entries": len(entries),
        "jobs": dict(status[0].counts) if status else {},
    }
    verdict["pass"] = bool(
        done
        and broken
        and len(workers) == 2  # noqa: PLR2004 - the stopped worker process and the one that commits
        and held_after == 0
        and (args.device == "cpu" or held_before > 0)
        and len(entries) == 1
        and committed_at is not None
        and gone_at <= committed_at
        and gone_at < marked_at + hold_s
    )
    text = json.dumps(verdict, sort_keys=True)
    print(text)
    if args.out is not None:
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0 if verdict["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
