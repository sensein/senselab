"""Check that the recorded 1.x frame indices are what 1.x's `_resample_indices` gives, and that `frames.sample` agrees.

The 1.x function is read from the file of the 1.x commit it was recorded at (`--source`, the `api.py` of the video
`ssl_embeddings` task), by its syntax tree, so none of that module's imports runs. Each case of the golden file
(`packages/senselab/tests/multimodal/data/frame_sampling_1x.json`) is run through it and through `frames.sample` on the
constant-rate frame times of the case; a difference in either is a failure. The last line printed is one JSON verdict.

Usage::

    uv run --no-sync python benchmarks/exit/frame_sampling_1x.py --source <1.x api.py> [--golden <file>]
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
from senselab.multimodal import frames

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = ROOT / "packages" / "senselab" / "tests" / "multimodal" / "data" / "frame_sampling_1x.json"
NS = 1_000_000_000
NAME = "_resample_indices"


def load_1x(source: Path) -> Callable[[int, float, float], np.ndarray]:
    """Return `_resample_indices` compiled from the definition in `source` alone."""
    tree = ast.parse(source.read_text("utf-8"))
    (found,) = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == NAME]
    namespace: dict[str, object] = {"np": np}
    exec(compile(ast.Module([found], []), str(source), "exec"), namespace)  # noqa: S102 - one function of the 1.x tree
    return namespace[NAME]  # type: ignore[return-value]


def main() -> int:
    """Run every golden case against the 1.x function and `frames.sample`; print the verdict."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--golden", type=Path, default=GOLDEN)
    args = parser.parse_args()
    reference = load_1x(args.source)
    golden = json.loads(args.golden.read_text("utf-8"))
    recorded_differs, sample_differs = [], []
    for case in golden["cases"]:
        n, rate, fps = case["n"], case["source_fps"], case["fps"]
        theirs = reference(n, rate, fps).tolist()
        times = np.array([round(i * NS / rate) for i in range(n)], dtype=np.int64)
        ours = frames.sample(times, fps, round(n * NS / rate)).tolist()
        if theirs != case["indices"]:
            recorded_differs.append(case)
        if ours != theirs:
            sample_differs.append(case)
    verdict = {
        "pass": not recorded_differs and not sample_differs,
        "cases": len(golden["cases"]),
        "recorded_differs": len(recorded_differs),
        "sample_differs": len(sample_differs),
    }
    print(json.dumps(verdict))
    return 0 if verdict["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
