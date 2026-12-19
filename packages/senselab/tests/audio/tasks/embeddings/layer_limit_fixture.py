"""One pass of the real worker over `layers="all"` audio at a given length: its peak memory above the loaded weights.

Usage: layer_limit_fixture.py MODEL REVISION DEVICE SECONDS. Prints one JSON line. On `cpu` the peak is the resident set
sampled every `SAMPLE_S`; on `cuda` it is the allocator's peak.
"""

import gc
import json
import sys
import threading

import numpy
import psutil
from senselab.audio.tasks.embeddings import transformers as tf
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import wire_form

SAMPLE_S = 0.02
"""Seconds between resident-set samples; a peak shorter than this can be missed, which only lowers the figure."""


def main(model: str, revision: str, device: str, seconds: float) -> dict[str, float]:
    """Return the peak bytes above the loaded weights of one `layers="all"`, `pool="none"` pass over `seconds`."""
    import torch  # noqa: PLC0415 - the worker's own stack

    state = tf.load({"model": {"source": "hf", "id": model, "identity": revision}, "device": device})
    samples = (numpy.random.default_rng(0).standard_normal(round(seconds * tf.EXPECTED_RATE)) * 0.1).astype(
        numpy.float32
    )
    item = {"id": "a", "inputs": {"audio": wire_form(Audio.from_array(samples[None, :], tf.EXPECTED_RATE))}}
    gc.collect()
    process, stop = psutil.Process(), threading.Event()
    base = process.memory_info().rss
    peak = [base]
    if device == "cuda":
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()

    def watch() -> None:
        while not stop.wait(SAMPLE_S):
            peak[0] = max(peak[0], process.memory_info().rss)

    sampler = threading.Thread(target=watch)
    sampler.start()
    [result] = tf.handle(state, [item], {"layers": "all", "pool": "none", "backend_params": {}})
    stop.set()
    sampler.join()
    assert "outputs" in result, result
    above = (
        torch.cuda.max_memory_allocated() - base if device == "cuda" else max(peak[0], process.memory_info().rss) - base
    )
    return {"seconds": seconds, "peak_above_weights_bytes": float(above)}


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]))))
