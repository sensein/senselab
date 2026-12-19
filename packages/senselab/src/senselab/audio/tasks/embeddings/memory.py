"""The memory a pass of `audio.embeddings` (`transformers`) costs, and the longest item a worker's memory allows.

A model's peak memory above its weights for one item is `fixed_bytes + bytes_per_second * seconds`, measured per model,
device kind (`cpu`, `cuda`) and `layers`; the profile is `data/embedding_memory.yaml`. A `layers` with no entry for a
model is not length-bound.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import resources

from senselab_core.runtime.config import load_yaml

PROFILE_FILE = "data/embedding_memory.yaml"
FORMAT = "embedding-memory@1"


@dataclass(frozen=True)
class Cost:
    """A line `fixed_bytes + bytes_per_second * seconds`, above every point in `measured` `(seconds, bytes)`."""

    fixed_bytes: int
    bytes_per_second: float
    measured: tuple[tuple[float, int], ...] = ()


@dataclass(frozen=True)
class MemoryProfile:
    """Costs by model, device kind and `layers`; the pass bytes without a worker memory; the share of memory usable."""

    default_pass_bytes: int
    headroom: float
    costs: Mapping[str, Mapping[str, Mapping[str, Cost]]]


def memory_profile() -> MemoryProfile:
    """Return the packaged profile.

    Raises:
        ValueError: the file is not of format `embedding-memory@1`.
    """
    raw = load_yaml(resources.files("senselab").joinpath(PROFILE_FILE), PROFILE_FILE)
    if raw.get("format") != FORMAT:
        raise ValueError(f"{PROFILE_FILE} is not of format {FORMAT}")
    costs = {
        model: {
            device: {
                layers: Cost(
                    int(entry["fixed_bytes"]),
                    float(entry["bytes_per_second"]),
                    tuple((float(s), int(b)) for s, b in entry["measured"]),
                )
                for layers, entry in modes.items()
            }
            for device, modes in devices.items()
        }
        for model, devices in raw["models"].items()
    }
    return MemoryProfile(int(raw["default_pass_bytes"]), float(raw["headroom"]), costs)


def pass_bytes(profile: MemoryProfile, memory_bytes: int | None, weights_bytes: int) -> int:
    """Return the bytes one pass may use: the default, or `(memory_bytes - weights_bytes) * headroom`, at least 0."""
    if memory_bytes is None:
        return profile.default_pass_bytes
    return max(0, math.floor((memory_bytes - weights_bytes) * profile.headroom))


def limit_samples(cost: Cost, rate: int, pass_bytes: int) -> int:
    """Return the longest item, in samples at `rate`, whose cost is within `pass_bytes`; 0 if its fixed part is not.

    The line is trusted over the lengths it was measured at, so the limit stops at the longest of them.
    """
    if pass_bytes < cost.fixed_bytes:
        return 0
    samples = math.floor((pass_bytes - cost.fixed_bytes) / cost.bytes_per_second * rate)
    return min(samples, math.floor(max(s for s, _ in cost.measured) * rate)) if cost.measured else samples
