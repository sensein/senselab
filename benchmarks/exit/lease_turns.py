"""Two nodes ensure one env under the runtime's lease: one builds, one waits, one record; and the leases' delay.

Roles (``--profile`` is the site profile; ``--root`` a directory on the shared filesystem; ``--uv`` the stand-in uv
script, ``packages/senselab-core/tests/runtime/fake_uv_fixture.py`` of the checkout, which builds no real env and
takes ``FAKE_UV_DELAY`` seconds per install)::

    build    `ensure_env` of one isolated env under ROOT/envs, recording the `attribute_delay` of every lease
             taken, the delay `ensure_env` measured on ROOT/envs and the interpreter returned
    verdict  read each node's build document, the stand-in uv's log and the lease probe's verdict; print one JSON
             verdict and exit 1 unless it passes

The verdict passes when the stand-in uv made exactly one venv, ROOT/envs holds exactly one env record, both nodes
returned the same interpreter from distinct hosts (`host_token`), every lease carried
`max(lease.attribute_delay_s, measured)`, and the lease probe passed.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from senselab_core.kernel.declare import Env
from senselab_core.runtime import locks
from senselab_core.runtime.envs import ensure_env
from senselab_core.runtime.hardware import host_token
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.runtime.uv import Uv

LOCK = "# senselab subprocess-venv lock: turns\n# python: 3.12\n# torch: none\n# torch-index: none\nnumpy==2.1.0 \\\n"
"""A lock with one pin and no torch; the stand-in uv installs it without a download."""


def cmd_build(args: argparse.Namespace) -> int:
    """Ensure the env on this node; write what happened."""
    profile = ExecutionProfile.load(args.profile)
    root = args.root.absolute()
    lock = root / f"turns-{host_token()}.txt"
    lock.write_text(LOCK + f"    --hash=sha256:{'0' * 64}\n")
    carried: list[float] = []
    real = locks.DirectoryLease.__attrs_post_init__

    def record(self: Any) -> None:  # noqa: ANN401 - pydra's DirectoryLease
        real(self)
        carried.append(self.settings.attribute_delay)

    locks.DirectoryLease.__attrs_post_init__ = record
    handle = ensure_env(
        Env.isolated("turns"),
        lock,
        root / "envs",
        settings=profile.envs,
        lease=profile.lease,
        device="cpu",
        try_s=None,
        uv=Uv((sys.executable, str(args.uv))),
        network=profile.network,
    )
    document = {
        "host": host_token(),
        "python": handle.python,
        "floor": profile.lease.attribute_delay_s,
        "measured": locks.probe(root / "envs", limit=profile.lease.stale_after_s).mtime_delay,
        "carried": carried,
        "load": os.getloadavg(),
    }
    args.out.write_text(json.dumps(document) + "\n")
    return 0


def cmd_verdict(args: argparse.Namespace) -> int:
    """Print the verdict over both nodes' documents, the uv log and the lease probe's verdict."""
    builds = [json.loads(p.read_text()) for p in args.builds]
    calls = [json.loads(line) for line in args.uv_log.read_text().splitlines() if line]
    venvs = sum(1 for c in calls if c[:1] == ["venv"])
    records = sorted(p.name for p in (args.root / "envs").glob("*.json"))
    probe = json.loads(args.probe.read_text().splitlines()[-1])
    delays = [(b["carried"], max(b["floor"], b["measured"] or 0.0)) for b in builds]
    checks = {
        "one build": venvs == 1,
        "one env record": len(records) == 1,
        "one interpreter on two hosts": len({b["python"] for b in builds}) == 1
        and len({b["host"] for b in builds}) == len(builds),
        "every lease carried max(floor, measured)": all(c and all(d == want for d in c) for c, want in delays),
        "the SIGKILLed holder was taken over after stale_after and not before": probe.get("pass") is True,
    }
    report = {
        "pass": all(checks.values()),
        "failed": [name for name, ok in checks.items() if not ok],
        "checks": len(checks),
        "venvs": venvs,
        "records": records,
        "carried": [c for c, _ in delays],
        "expected_delay": [want for _, want in delays],
        "took_age_s": probe.get("took_age_s"),
        "oldest_refused_age_s": probe.get("oldest_refused_age_s"),
        "loads": [b["load"] for b in builds],
    }
    print(json.dumps(report))
    return 0 if report["pass"] else 1


def main(argv: list[str] | None = None) -> int:
    """Run one role."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="role", required=True)
    build = sub.add_parser("build")
    build.add_argument("--profile", required=True)
    build.add_argument("--root", type=Path, required=True)
    build.add_argument("--uv", type=Path, required=True)
    build.add_argument("--out", type=Path, required=True)
    verdict = sub.add_parser("verdict")
    verdict.add_argument("--root", type=Path, required=True)
    verdict.add_argument("--uv-log", type=Path, required=True)
    verdict.add_argument("--probe", type=Path, required=True)
    verdict.add_argument("builds", type=Path, nargs=2)
    args = parser.parse_args(argv)
    return cmd_build(args) if args.role == "build" else cmd_verdict(args)


if __name__ == "__main__":
    sys.exit(main())
