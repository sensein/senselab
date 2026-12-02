#!/usr/bin/env python3
"""The storage check on a cluster (`orcd/step-storage.sh`): pydra's probe per root, the leases a session takes on it.

Run with `uv run --no-sync python benchmarks/exit/storage_bound.py <command> ...` from a checkout. Each command writes
one JSON document to `--out`.

    profile load the profile and record its format and lease floor; the step's first command, so a profile this
            SHA refuses stops the step before any multi-node command
    open    probe ROOT (`warm.check_storage`), then open a `PoolSession` at ROOT/session over ROOT/store with the
            profile's substrate; record every probe result, the delay, the leases' attribute delays or the refusal
    see     on another node: whether ROOT/session/pool/pool.json is visible there
    watch   on another node: make DIR/watched, mark it ready, record when its mtime moved (the last look that missed)
    make    once DIR/ready shows, make an entry in DIR/watched and record when
"""

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

from senselab_core.runtime.execution import warm
from senselab_core.runtime.execution.warm import PoolSession, check_storage
from senselab_core.runtime.profiles import ExecutionProfile


def _write(out: Path, document: dict[str, Any]) -> None:
    document = {"node": os.environ.get("SLURM_NODEID"), "load": os.getloadavg(), **document}
    out.write_text(json.dumps(document) + "\n", encoding="utf-8")
    print(json.dumps(document), flush=True)


def _refusal(err: BaseException) -> dict[str, str]:
    return {"type": type(err).__name__, "module": type(err).__module__, "reason": str(err)}


def cmd_profile(args: argparse.Namespace) -> int:
    """Load the profile, or fail naming why; record its format, name and lease floor."""
    profile = ExecutionProfile.load(args.profile)
    _write(args.out, {"format": profile.format, "name": profile.name, "floor": profile.lease.attribute_delay_s})
    return 0


def cmd_open(args: argparse.Namespace) -> int:
    """Probe the root and open a session under it; record what each step found."""
    profile = ExecutionProfile.load(args.profile)
    probes: dict[str, Any] = {}
    probing: Any = getattr(warm, "pool_probe")  # noqa: B009 - pydra's probe module, reached through `warm`
    real = probing.probe

    def recorded(root: os.PathLike[str], **keys: Any) -> Any:  # noqa: ANN401 - pydra's keywords and its ProbeResult
        result = real(root, **keys)
        probes[str(Path(root).absolute())] = result.to_json()
        return result

    probing.probe = recorded
    root = args.root.absolute()
    document: dict[str, Any] = {"root": str(root), "floor": profile.lease.attribute_delay_s, "probes": probes}
    try:
        document["delay"] = check_storage(profile, root)
    except Exception as err:  # noqa: BLE001 - the refusal is the evidence
        document["refused"] = _refusal(err)
    try:
        with PoolSession(profile, root / "session", root / "store") as session:
            document["pool_attribute_delay"] = session.pool.settings.lease.attribute_delay
            document["store_attribute_delay"] = session.store.lease_settings.attribute_delay
            document["pool_json"] = (session.pool.root / "pool.json").is_file()
    except Exception as err:  # noqa: BLE001 - as above
        document["session_refused"] = _refusal(err)
    _write(args.out, document)
    return 0


def _on_node(node: str) -> None:
    """Exit unless this task runs on allocation node `node` (`SLURM_NODEID` of a step spanning the allocation)."""
    if os.environ.get("SLURM_NODEID") != node:
        raise SystemExit(f"this command must run on node {node}, not {os.environ.get('SLURM_NODEID')}")


def cmd_see(args: argparse.Namespace) -> int:
    """Record whether the session's pool header is visible from this node."""
    _on_node(args.node)
    header = args.root.absolute() / "session" / "pool" / "pool.json"
    _write(args.out, {"root": str(args.root), "pool_json": header.is_file()})
    return 0


def cmd_watch(args: argparse.Namespace) -> int:
    """Watch DIR/watched for a change made on another node, up to `--limit` seconds after it is marked ready."""
    _on_node(args.node)
    watched = args.dir / "watched"
    watched.mkdir(parents=True)
    before = os.stat(watched).st_mtime_ns
    (args.dir / "ready").write_text("ready", encoding="utf-8")
    end, missed, seen = time.monotonic() + args.limit, None, None
    while time.monotonic() < end:
        looked = time.time()
        if os.stat(watched).st_mtime_ns != before:
            seen = looked
            break
        missed = looked
        time.sleep(args.poll)
    _write(args.out, {"missed": missed, "seen": seen, "limit": args.limit})
    return 0


def cmd_make(args: argparse.Namespace) -> int:
    """Wait up to `--limit` seconds for DIR/ready, then make one entry in DIR/watched and record when."""
    end = time.monotonic() + args.limit
    while not (args.dir / "ready").is_file() and time.monotonic() < end:
        time.sleep(args.poll)
    if not (args.dir / "ready").is_file():
        _write(args.out, {"made": None})
        return 1
    fd = os.open(args.dir / "watched" / "entry", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.close(fd)
    _write(args.out, {"made": time.time()})
    return 0


def main() -> int:
    """Run one command."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    named = (("profile", cmd_profile), ("open", cmd_open), ("see", cmd_see), ("watch", cmd_watch), ("make", cmd_make))
    for name, function in named:
        sub = commands.add_parser(name)
        sub.set_defaults(function=function)
        sub.add_argument("--out", type=Path, required=True)
        if name in ("open", "see"):
            sub.add_argument("--root", type=Path, required=True)
        elif name in ("watch", "make"):
            sub.add_argument("--dir", type=Path, required=True)
            sub.add_argument("--limit", type=float, required=True)
            sub.add_argument("--poll", type=float, required=True)
        if name in ("profile", "open"):
            sub.add_argument("--profile", type=Path, required=True)
        if name in ("see", "watch"):
            sub.add_argument("--node", required=True, help="the allocation node (SLURM_NODEID) it must run on")
    args = parser.parse_args()
    return int(args.function(args))


if __name__ == "__main__":
    raise SystemExit(main())
