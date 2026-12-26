"""Time turn-taking projection in 1.x and 2.x on one recording, in turns, on the CPUs this process may use.

`uv run python benchmarks/turn_taking_speed.py --python-1x PY --profile PROFILE --out FILE` gives both versions
`--seconds` of two channels of seeded noise, `--repeats` times each: 1.x with its three workers of one thread each, 2.x
in one resident worker, both with the backchannel model. A run of `WARM_S` before the clock starts builds the
environments and loads the files. The noise costs what speech costs, because the model does the same work for every
frame. Writes `turn-taking-speed@1`: the wall times, the CPUs, the thread variables, the threads and memory of each
process of the 2.x worker, and the largest difference between the frames. Exits 1 when the median of 2.x is above that
of 1.x or, on the CPU, a frame differs.
"""

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy

FORMAT = "turn-taking-speed@1"
RATE = 16_000
WARM_S = 2
SPEAKERS = ("a", "b")
COLUMNS = tuple(f"{measure}_{speaker}" for measure in ("p_now", "p_future", "vad", "p_bc") for speaker in SPEAKERS)
"""The columns of 1.x, in the order of 2.x's."""
THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
STATUS = {"Name": "name", "Threads": "threads", "VmHWM": "peak_kb"}
"""What is read of a process from `/proc/<pid>/status`."""


def noise(seconds: float) -> numpy.ndarray:
    """Return `(2, n)` samples of noise at a tenth of full scale."""
    found: numpy.ndarray = numpy.random.default_rng(0).normal(0.0, 0.1, (len(SPEAKERS), round(seconds * RATE)))
    return found.astype(numpy.float32)


def time_1x(samples: Path, out: Path, device: str) -> None:
    """Project `samples` with 1.x and write its frames and timing to `out`; runs in the 1.x environment."""
    from torch import from_numpy  # noqa: PLC0415 - the 1.x environment's

    from senselab.audio.data_structures import Audio  # noqa: PLC0415 - 1.x
    from senselab.audio.tasks.turn_taking_projection import project_voice_activity  # noqa: PLC0415 - 1.x
    from senselab.utils.data_structures import DeviceType  # noqa: PLC0415 - 1.x

    pair = [Audio(waveform=from_numpy(x)[None, :], sampling_rate=RATE) for x in numpy.load(samples)]
    warm = [Audio(waveform=x.waveform[:, : WARM_S * RATE], sampling_rate=RATE) for x in pair]
    project_voice_activity(warm, device=DeviceType(device))
    began = time.perf_counter()
    found = project_voice_activity(pair, device=DeviceType(device))
    wall = time.perf_counter() - began
    numpy.savez(out, frames=found.frames[list(COLUMNS)].to_numpy(), wall_s=wall, timing=json.dumps(found.timing))


def processes(root: int) -> list[dict[str, Any]]:
    """Return the name, threads and peak resident kB of process `root` and its descendants; none off Linux."""
    found = {}
    for path in Path("/proc").glob("[0-9]*/status"):
        try:
            fields = dict(line.split(":", 1) for line in path.read_text().splitlines() if ":" in line)
        except OSError:  # it ended
            continue
        found[int(path.parent.name)] = (int(fields["PPid"]), fields)
    held = {root} & found.keys()
    while grown := {pid for pid, (parent, _) in found.items() if parent in held} - held:
        held |= grown
    return [{key: found[pid][1].get(name, "").strip() for name, key in STATUS.items()} for pid in sorted(held)]


def compare(args: argparse.Namespace) -> dict[str, Any]:
    """Time both versions in turns and return the record."""
    from senselab_core.kernel.results import Intervals  # noqa: PLC0415 - the 2.x half
    from senselab_core.kernel.signals import Audio  # noqa: PLC0415 - as above
    from senselab_core.kernel.wire import from_wire_form, wire_form  # noqa: PLC0415 - as above
    from senselab_core.runtime.profiles import ExecutionProfile  # noqa: PLC0415 - as above
    from senselab_core.runtime.worker_client import WorkerClient  # noqa: PLC0415 - as above
    from senselab_core.testing.workers import RealWorkers  # noqa: PLC0415 - as above

    workers = RealWorkers(ExecutionProfile.load(str(args.profile)), args.device)
    worker = workers("audio.turn_taking", "maai")
    assert isinstance(worker, WorkerClient)

    def run(samples: numpy.ndarray) -> tuple[numpy.ndarray, float]:
        item = {"id": "a", "inputs": {"audio": wire_form(Audio.from_array(samples, RATE))}}
        began = time.perf_counter()
        [result] = worker.run([item], {"backend_params": {}})
        wall = time.perf_counter() - began
        if "error" in result:
            raise RuntimeError(str(result["error"]))
        frames = from_wire_form(result["outputs"]["frames"])
        assert isinstance(frames, Intervals) and frames.values is not None
        return frames.values, wall

    walls: dict[str, list[float]] = {"1x": [], "2x": []}
    timings, apart = [], 0.0
    given = noise(args.seconds)
    try:
        run(noise(WARM_S))
        with tempfile.TemporaryDirectory() as made:
            samples, out = Path(made) / "samples.npy", Path(made) / "1x.npz"
            numpy.save(samples, given)
            for _ in range(args.repeats):
                command = [args.python_1x, __file__, "--samples", str(samples), "--out", str(out)]
                subprocess.run([*command, "--device", args.device], check=True)  # noqa: S603 - this file under 1.x
                with numpy.load(out) as held:
                    want = held["frames"]
                    walls["1x"].append(float(held["wall_s"]))
                    timings.append(json.loads(str(held["timing"])))
                found, wall = run(given)
                walls["2x"].append(wall)
                apart = max(apart, float(numpy.abs(found - want).max()))
        tree = processes(worker.hello["pid"])
    finally:
        workers.close()
    affinity = getattr(os, "sched_getaffinity", None)
    return {
        "format": FORMAT,
        "device": args.device,
        "audio_s": args.seconds,
        "cpus": len(affinity(0)) if affinity else os.cpu_count(),
        "cpu": platform.processor() or platform.machine(),
        "load": os.getloadavg(),
        "thread_variables": {name: os.environ.get(name) for name in THREAD_VARIABLES},
        "wall_s": walls,
        "median_s": {version: statistics.median(found) for version, found in walls.items()},
        "timing_1x": timings,
        "worker_2x": tree,
        "max_abs_difference": apart,
    }


def main(argv: list[str]) -> int:
    """Run the comparison, or its 1.x half when `--samples` is given."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--samples", type=Path, help="the 1.x half: what to project")
    parser.add_argument("--python-1x")
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--seconds", type=int, default=600)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args(argv)
    if args.samples is not None:
        time_1x(args.samples, args.out, args.device)
        return 0
    if args.python_1x is None or args.profile is None:
        parser.error("--python-1x and --profile are required")
    record = compare(args)
    args.out.write_text(json.dumps(record, indent=1))
    print(json.dumps(record))
    median = record["median_s"]
    return int(median["2x"] > median["1x"] or (args.device == "cpu" and record["max_abs_difference"] != 0))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
