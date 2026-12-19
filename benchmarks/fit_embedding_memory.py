"""Write `senselab/data/embedding_memory.yaml` from the memory peaks of the ladder test.

Usage::

    python benchmarks/fit_embedding_memory.py OUT.yaml DEFAULT_PASS_BYTES HEADROOM LOG [LOG ...]

Each line of a `LOG` the ladder test (`all_layers_limit_test.py`) printed as `embedding-memory MODEL DEVICE LAYERS
SECONDS BYTES` is a measured peak above the weights. For each model, device kind and `layers` the cost is the least
squares line through its points, raised to the point furthest above it so that no measured peak is above the line.
"""

import argparse
import math
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy
from senselab_core.runtime.config import dump_yaml

TAG = "embedding-memory"
FORMAT = "embedding-memory@1"
SLOPE_DIGITS = 3
"""Decimals the slope is kept to, so the written line is the one the fixed part was raised for."""
FLOAT_SLACK = 1e-6
"""Bytes of floating-point error a point may sit above the exact line."""


def fit(points: Sequence[tuple[float, int]]) -> tuple[int, float]:
    """Return `(fixed_bytes, bytes_per_second)` of the line through `points` `(seconds, bytes)`, above every point.

    Raises:
        ValueError: the points are not at two lengths, or their slope is not positive.
    """
    seconds = numpy.array([s for s, _ in points])
    peaks = numpy.array([b for _, b in points], dtype=float)
    if len(set(seconds.tolist())) < 2:  # noqa: PLR2004 - a slope needs two lengths
        raise ValueError("a fit needs measured peaks at two lengths")
    slope = round(float(numpy.polyfit(seconds, peaks, 1)[0]), SLOPE_DIGITS)
    if slope <= 0:
        raise ValueError(f"the measured peaks do not grow with the length: slope {slope}")
    fixed = max(0, math.ceil(float((peaks - slope * seconds).max()) - FLOAT_SLACK))
    return fixed, slope


def build(lines: Iterable[str], default_pass_bytes: int, headroom: float) -> dict[str, Any]:
    """Return the profile document of the `embedding-memory` lines in `lines`."""
    found: dict[tuple[str, str, str], list[tuple[float, int]]] = {}
    for line in lines:
        parts = line.split()
        if len(parts) == 6 and parts[0] == TAG:  # noqa: PLR2004 - the tag and five fields
            found.setdefault((parts[1], parts[2], parts[3]), []).append((float(parts[4]), int(float(parts[5]))))
    models: dict[str, dict[str, dict[str, Any]]] = {}
    for (model, device, layers), points in sorted(found.items()):
        points.sort()
        fixed, slope = fit(points)
        models.setdefault(model, {}).setdefault(device, {})[layers] = {
            "fixed_bytes": fixed,
            "bytes_per_second": slope,
            "measured": [[s, b] for s, b in points],
        }
    return {"format": FORMAT, "default_pass_bytes": default_pass_bytes, "headroom": headroom, "models": models}


def main() -> None:
    """Read the logs and write the profile."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("default_pass_bytes", type=int)
    parser.add_argument("headroom", type=float)
    parser.add_argument("logs", type=Path, nargs="+")
    arguments = parser.parse_args()
    lines = [line for log in arguments.logs for line in log.read_text().splitlines()]
    arguments.out.write_text(dump_yaml(build(lines, arguments.default_pass_bytes, arguments.headroom)))


if __name__ == "__main__":
    main()
