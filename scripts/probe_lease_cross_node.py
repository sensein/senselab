"""Cross-node lease probe: a renewed holder is never taken over, and a SIGKILLed one is taken over after one bound.

Roles share one directory on the filesystem under test, each on its own node, at one commit, under one execution
profile. Every lease is `locks.lease` at `locks.settings` of the profile's `lease` section and the delay `locks.probe`
measured on the directory. Node A takes the lease on ``<dir>/resource`` and holds it for ``--hold`` seconds (more than
``lease.stale_after_s``), then SIGKILLs itself. The other nodes wait for A's ``held`` event, then try to take it every
second, logging the lease's age (pydra's `newest_mark` on its storage clock) at each refusal; a taker logs the age pydra's `broke` judged it by, holds
the lease for two bounds and releases it. ``verdict`` passes when no take precedes the kill, the first take follows the
kill within ``stale_after_s`` plus ``--slack`` and was judged older than ``stale_after_s``, every refusal after the kill
saw an age within it, no two holds overlap, no holder lost its lease, and ``--hosts`` distinct hosts took part. Every
event is stamped on the storage clock (a probe directory's mtime) and appended to ``<dir>/events-<role>.jsonl``, with
the `attribute_delay` its lease carried and the delay measured on the directory.

The directory is the positional argument, or ``SENSELAB_LEASE_PROBE_DIR`` when it is omitted. Run (``<checkout>`` is
a clone at the commit under test, ``<shared>`` a fresh directory on the shared filesystem, ``<profile>`` the site
profile; A and B on distinct nodes, B started within one renewal interval of A)::

    export PYTHONPATH=<checkout>/packages/senselab-core/src:<checkout>/packages/senselab/src:<checkout>/packages/senselab-worker/src
    <checkout>/.venv/bin/python <checkout>/scripts/probe_lease_cross_node.py hold <shared> --profile <profile> --hold 660
    <checkout>/.venv/bin/python <checkout>/scripts/probe_lease_cross_node.py break <shared> --profile <profile> --name B --until 2400
    <checkout>/.venv/bin/python <checkout>/scripts/probe_lease_cross_node.py verdict <shared> --profile <profile> --slack 75
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import sys
import time
from pathlib import Path

from senselab_core.runtime import locks
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.runtime.storage import StorageDir
from senselab_core.vendor.pydra.engine.lease import newest_mark
from senselab_core.vendor.pydra.utils.storage import storage_now

DIR_VARIABLE = "SENSELAB_LEASE_PROBE_DIR"
EVENT_POLL_S = 5.0
TAKE_POLL_S = 1.0
HELD_WAIT_S = 300.0
HOSTS = 2


def _now(root: Path) -> float:
    with StorageDir.open_root(root) as directory:
        return directory.dir_now()


def _log(root: Path, role: str, **event: object) -> None:
    event.update(role=role, host=socket.gethostname(), storage_t=_now(root), local_t=time.time())
    with open(root / f"events-{role}.jsonl", "a") as handle:
        handle.write(json.dumps(event) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _settings(root: Path, profile: ExecutionProfile) -> locks.LeaseSettings:
    """The lease settings of `profile` at the delay measured on `root`."""
    return locks.settings_on(profile.lease, root)


def _delays(root: Path, profile: ExecutionProfile, settings: locks.LeaseSettings) -> dict[str, float]:
    return {
        "attribute_delay": settings.attribute_delay,
        "measured": locks.measured_delay(root, profile.lease.stale_after_s),
    }


def _age(resource: Path) -> float | None:
    """Seconds on the storage clock since the newest mark of the lease over `resource`, None when none is there."""
    newest = newest_mark(locks.lockfile(resource))
    return None if newest is None else float(storage_now(resource.parent)) - float(newest)


def hold(root: Path, profile: ExecutionProfile, seconds: float) -> None:
    """Take the lease, hold it for `seconds`, then SIGKILL this process while holding it."""
    settings = _settings(root, profile)
    with locks.lease(root / "resource", settings=settings, mode=profile.lease.mode) as lease:
        _log(root, "A", event="held", **_delays(root, profile, lease.settings))
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            time.sleep(EVENT_POLL_S)
            _log(root, "A", event="beat", lost=not lease.prove())
        _log(root, "A", event="kill", lost=not lease.prove())
        os.kill(os.getpid(), signal.SIGKILL)


def wait_held(root: Path, wait: float) -> None:
    """Block until the holder's `held` event is in ``events-A.jsonl``; raise `TimeoutError` after `wait` seconds."""
    deadline = time.monotonic() + wait
    path = root / "events-A.jsonl"
    while time.monotonic() < deadline:
        lines = path.read_text().splitlines() if path.exists() else []
        if any(json.loads(line).get("event") == "held" for line in lines if line):
            return
        time.sleep(TAKE_POLL_S)
    raise TimeoutError(f"the holder (role A) logged no 'held' event in {path} within {wait:.0f}s; not taking first")


def breaker(root: Path, profile: ExecutionProfile, name: str, until: float) -> None:
    """Try to take the lease every second until `until` seconds pass; hold a taken lease for two bounds."""
    settings = _settings(root, profile)
    stale = profile.lease.stale_after_s
    deadline = time.monotonic() + until
    while time.monotonic() < deadline:
        try:
            with locks.lease(root / "resource", settings=settings, mode=profile.lease.mode, max_wait=0.0) as lease:
                ages = [b["age"] for b in lease.broke]
                _log(root, name, event="took", broke=ages, **_delays(root, profile, lease.settings))
                time.sleep(2 * stale)
                lost = not lease.prove()
            _log(root, name, event="released", lost=lost)
            return
        except locks.LeaseTimeout:
            _log(root, name, event="refused", age=_age(root / "resource"))
        time.sleep(TAKE_POLL_S)
    _log(root, name, event="gave-up")


def verdict(root: Path, stale: float, slack: float, hosts: int = HOSTS) -> bool:
    """Print the probe's verdict as JSON; return whether it passed.

    It fails when a role's record is missing, a take has no release, fewer than `hosts` hosts took part, a take
    precedes the kill, a take follows it by more than `stale` plus `slack` or was judged no older than `stale`, a
    refusal after the kill saw an age above `stale`, two holds overlap, or a lease was lost.
    """
    events = [json.loads(line) for p in sorted(root.glob("events-*.jsonl")) for line in p.read_text().splitlines()]
    kill = next((e["storage_t"] for e in events if e["role"] == "A" and e["event"] == "kill"), None)
    held = next((e["storage_t"] for e in events if e["role"] == "A" and e["event"] == "held"), None)
    spans = []
    unreleased = 0
    for t in (e for e in events if e["event"] == "took"):
        released = next((r["storage_t"] for r in events if r["role"] == t["role"] and r["event"] == "released"), None)
        if released is None:
            unreleased += 1
        else:
            spans.append((t["storage_t"], released))
    spans.sort()
    took = sorted(e["storage_t"] for e in events if e["event"] == "took")
    overlaps = sum(later[0] < earlier[1] for earlier, later in zip(spans, spans[1:]))
    seen = sorted({e["host"] for e in events})
    lost = [e for e in events if e.get("lost")]
    early = [t for t in took if kill is not None and t < kill]
    first = min((e for e in events if e["event"] == "took"), key=lambda e: e["storage_t"], default=None)
    took_age = max(first["broke"], default=None) if first is not None else None
    refused = [e["age"] for e in events if e["event"] == "refused" and kill is not None and e["storage_t"] > kill]
    refused = [a for a in refused if a is not None]
    passed = (
        kill is not None
        and held is not None
        and bool(took)
        and len(seen) == hosts
        and took_age is not None
        and took_age > stale
        and all(a <= stale for a in refused)
        and not unreleased
        and not early
        and not lost
        and not overlaps
        and kill - held > stale
        and took[0] - kill <= stale + slack
    )
    report = {
        "hosts": seen,
        "took_age_s": took_age,
        "oldest_refused_age_s": max(refused, default=None),
        "attribute_delays": sorted({e["attribute_delay"] for e in events if "attribute_delay" in e}),
        "measured_delays": sorted({e["measured"] for e in events if "measured" in e}),
        "held_s": (kill - held) if kill is not None and held is not None else None,
        "take_after_kill_s": (took[0] - kill) if took and kill is not None else None,
        "takes_before_kill": len(early),
        "unreleased_takes": unreleased,
        "overlapping_holds": overlaps,
        "lost": len(lost),
        "takers": len(took),
        "pass": passed,
    }
    print(json.dumps(report))
    return passed


def main(argv: list[str] | None = None) -> int:
    """Run one role; `verdict` exits 1 when the probe failed."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("role", choices=["hold", "break", "verdict"])
    parser.add_argument("dir", type=Path, nargs="?", default=os.environ.get(DIR_VARIABLE))
    parser.add_argument("--profile", required=True)
    parser.add_argument("--hold", type=float, default=660.0)
    parser.add_argument("--name", default="B")
    parser.add_argument("--until", type=float, default=2400.0)
    parser.add_argument("--held-wait", type=float, default=HELD_WAIT_S)
    parser.add_argument("--slack", type=float, default=75.0)
    parser.add_argument("--hosts", type=int, default=HOSTS)
    args = parser.parse_args(argv)
    if args.dir is None:
        parser.error(f"give the shared directory, or set {DIR_VARIABLE}")
    root = Path(args.dir)
    root.mkdir(parents=True, exist_ok=True)
    profile = ExecutionProfile.load(args.profile)
    if args.role == "hold":
        hold(root, profile, args.hold)
    elif args.role == "break":
        wait_held(root, args.held_wait)
        breaker(root, profile, args.name, args.until)
    else:
        return 0 if verdict(root, profile.lease.stale_after_s, args.slack, args.hosts) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
