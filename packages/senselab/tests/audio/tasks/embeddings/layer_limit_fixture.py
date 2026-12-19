"""One run of the real worker, for the all-layers memory limit: its peak memory over the loaded weights.

Usage: layer_limit_fixture.py MODEL REVISION DEVICE SECONDS. With SECONDS `load` it only loads the model; otherwise it
also runs one `layers="all"`, `pool="none"` pass over that many seconds of noise. It prints one JSON line. On `cpu` the
figure is the process's peak resident set, whose difference between the two runs is the pass's peak over the load's
(and not below zero); on `cuda` it is the allocator's peak during the pass above what the weights hold.
"""

import importlib
import json
import resource
import sys

import numpy
from senselab.audio.tasks.embeddings import transformers as tf
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import wire_form

BYTES_PER_RSS_UNIT = 1 if sys.platform == "darwin" else 1024
"""`ru_maxrss` is in bytes on macOS and in KiB on Linux."""


def peak_rss_bytes() -> int:
    """Return the process's peak resident set so far, in bytes."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * BYTES_PER_RSS_UNIT


def main(model: str, revision: str, device: str, seconds: str) -> dict[str, float | str]:
    """Return the peak bytes of loading `model` on `device`, and of a pass over `seconds` when it is a number."""
    torch = importlib.import_module("torch")
    state = tf.load({"model": {"source": "hf", "id": model, "identity": revision}, "device": device})
    if device == "cuda":
        torch.cuda.synchronize()
        held = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
    if seconds != "load":
        samples = (numpy.random.default_rng(0).standard_normal(round(float(seconds) * tf.EXPECTED_RATE)) * 0.1).astype(
            numpy.float32
        )
        item = {"id": "a", "inputs": {"audio": wire_form(Audio.from_array(samples[None, :], tf.EXPECTED_RATE))}}
        [result] = tf.handle(state, [item], {"layers": "all", "pool": "none", "backend_params": {}})
        assert "outputs" in result, result
    peak = torch.cuda.max_memory_allocated() - held if device == "cuda" else peak_rss_bytes()
    return {"seconds": seconds, "peak_bytes": float(peak)}


if __name__ == "__main__":
    print(json.dumps(main(*sys.argv[1:5])))
