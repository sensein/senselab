"""The coordinator's cost per job: CPU seconds, peak resident growth, payload bytes and result bytes it reads.

`uv run python benchmarks/datapath/coordinator_cost.py run --profile PROFILE --config CONFIG --length-s L --root DIR
--out FILE`

writes `records` tones of `L` seconds under DIR, plans two `signal.resample` nodes over them (the second reads the
first's output, so its inputs are an upstream port), and runs them on a pool session of its own over a fresh store
under DIR. Over the run, this process's CPU seconds and peak resident growth are read from `getrusage`, the payload
bytes from the pool's codec and the result bytes from the store's entry reads (`testing.datapath.metered`); each is
divided by the jobs. One document is written to FILE.

`uv run python benchmarks/datapath/coordinator_cost.py lengths --config CONFIG` prints the lengths, one per line.

`uv run python benchmarks/datapath/coordinator_cost.py verdict --config CONFIG [--require-constant] FILE...` prints
the per-length table and one JSON verdict line: `done` when every run finished, `constant` when per-job payload and
read bytes at the longest length are within `constant_tolerance` of the shortest. It passes on `done`, and with
`--require-constant` also on `constant`.
"""

import argparse
import json
import resource
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from senselab_core.kernel.graph import Edge, Graph, TaskNode
from senselab_core.runtime.call import TaskCall, packaged
from senselab_core.runtime.config import load_yaml
from senselab_core.runtime.datasets import from_records
from senselab_core.runtime.execution.warm import PoolSession
from senselab_core.runtime.planner import plan
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.datapath import metered
from senselab_core.testing.synth import tone_set, write_wav

TASK = "signal.resample"
"""The task of both nodes: a recording in, a recording out, so stored bytes follow the recording's length."""
PORT = "series"
"""The task's input and output port."""
FORMAT = "datapath-bench@1.0"
"""The config's format."""
RSS_UNIT = 1 if sys.platform == "darwin" else 1024
"""`ru_maxrss` is in bytes on macOS and in KiB on Linux."""


def load_config(path: Path) -> dict[str, Any]:
    """Return the benchmark config at `path`.

    Raises:
        ValueError: its format is not `FORMAT`.
    """
    config = dict(load_yaml(path, "datapath config"))
    if config.get("format") != FORMAT:
        raise ValueError(f"{path} is {config.get('format')!r}, not {FORMAT}")
    return config


def graph_of(first_rate: int, second_rate: int) -> Graph:
    """Return two resample nodes: `n0` over the records, `n1` over `n0`'s output."""
    version = packaged().registry.spec(TASK).version
    nodes = []
    for node, rate in (("n0", first_rate), ("n1", second_rate)):
        call = TaskCall.model_validate(
            {"task": TASK, "task_version": version, "inputs": {}, "params": {"target_rate": rate}}
        )
        nodes.append(TaskNode(id=node, task=TASK, task_version=version, params=call.params.model_dump(mode="json")))
    edges = (
        Edge(source=f"input.{PORT}", target=f"n0.{PORT}", kind="map"),
        Edge(source=f"n0.{PORT}", target=f"n1.{PORT}"),
    )
    return Graph(inputs={PORT: "list[RegularSeries]"}, nodes=tuple(nodes), edges=edges, outputs={"out": f"n1.{PORT}"})


def records(config: Mapping[str, Any], length_s: float, data: Path) -> list[dict[str, Any]]:
    """Return the config's records at `length_s`: a tone file each, written under `data` once."""
    data.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, audio in enumerate(tone_set(int(config["records"]), (length_s,), amplitude=float(config["amplitude"]))):
        path = data / f"r{i:06d}.wav"
        if not path.is_file():
            write_wav(audio, path)
        rows.append({"id": f"r{i}", "inputs": {PORT: path}})
    return rows


def _cpu_s() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return usage.ru_utime + usage.ru_stime


def _peak_bytes() -> int:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * RSS_UNIT


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Plan and run one length; return its document."""
    config = load_config(args.config)
    profile = ExecutionProfile.model_validate(load_yaml(args.profile, "execution profile"))
    rows = records(config, args.length_s, args.root / "data")
    placed = plan(graph_of(config["first_rate"], config["second_rate"]), from_records(rows), execution=profile)
    jobs = 2 * len(rows)
    with PoolSession(profile, args.root / "pool", args.root / "store") as session, metered(session) as meters:
        cpu, peak, began = _cpu_s(), _peak_bytes(), time.time()
        status = placed.run(session, store=args.root / "store").wait()
        cpu, peak, wall = _cpu_s() - cpu, _peak_bytes() - peak, time.time() - began
    return {
        "length_s": args.length_s,
        "done": status.done,
        "counts": dict(status.counts),
        "jobs": jobs,
        "wall_s": wall,
        "rss_growth_bytes": peak,
        "per_job": {
            "cpu_s": cpu / jobs,
            "payload_bytes": meters.payloads.bytes / jobs,
            "read_bytes": meters.reads.bytes / jobs,
        },
        "payloads": meters.payloads.jobs,
        "entry_reads": meters.reads.reads,
        "context_reads": meters.reads.contexts,
    }


def verdict(docs: Sequence[Mapping[str, Any]], tolerance: float) -> dict[str, Any]:
    """Return whether every run finished and whether per-job payload and read bytes stay within `tolerance`."""
    ordered = sorted(docs, key=lambda d: d["length_s"])
    done = bool(ordered) and all(d["done"] for d in ordered)
    constant = {}
    for measure in ("payload_bytes", "read_bytes"):
        short, long = ordered[0]["per_job"][measure], ordered[-1]["per_job"][measure]
        constant[measure] = bool(short) and abs(long - short) <= tolerance * short
    return {"done": done, "constant": done and all(constant.values()), "measures": constant}


def table(docs: Sequence[Mapping[str, Any]]) -> str:
    """Return the per-length table: per job, CPU seconds, payload and read bytes; the run's peak resident growth."""
    lines = [
        "| length_s | cpu_s/job | rss_growth_bytes | payload_bytes/job | read_bytes/job |",
        "|---|---|---|---|---|",
    ]
    for d in sorted(docs, key=lambda d: d["length_s"]):
        per = d["per_job"]
        lines.append(
            f"| {d['length_s']:g} | {per['cpu_s']:.4f} | {d['rss_growth_bytes']} | {per['payload_bytes']:.0f} | "
            f"{per['read_bytes']:.0f} |"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Run one length, list the lengths, or judge the runs."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("run", help="plan and run one length")
    one.add_argument("--profile", type=Path, required=True, help="a whole execution profile file")
    one.add_argument("--config", type=Path, required=True)
    one.add_argument("--length-s", type=float, required=True)
    one.add_argument("--root", type=Path, required=True, help="where the records, pool and store go")
    one.add_argument("--out", type=Path, required=True)
    lengths = sub.add_parser("lengths", help="print the config's lengths")
    lengths.add_argument("--config", type=Path, required=True)
    judge = sub.add_parser("verdict", help="print the table and the verdict")
    judge.add_argument("--config", type=Path, required=True)
    judge.add_argument("--require-constant", action="store_true")
    judge.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args(argv)
    if args.command == "run":
        document = run(args)
        args.out.write_text(json.dumps(document, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(document, sort_keys=True))
        return 0 if document["done"] else 1
    config = load_config(args.config)
    if args.command == "lengths":
        print("\n".join(f"{length:g}" for length in config["lengths_s"]))
        return 0
    docs = [json.loads(f.read_text(encoding="utf-8")) for f in args.files]
    found = verdict(docs, float(config["constant_tolerance"]))
    print(table(docs))
    print(json.dumps({**found, "pass": found["done"] and (found["constant"] or not args.require_constant)}))
    return 0 if found["done"] and (found["constant"] or not args.require_constant) else 1


if __name__ == "__main__":
    sys.exit(main())
