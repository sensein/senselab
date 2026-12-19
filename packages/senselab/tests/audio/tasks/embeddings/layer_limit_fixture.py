"""One run of the real worker, for the all-layers memory limit: its peak memory over the loaded weights.

Usage: layer_limit_fixture.py MODEL REVISION DEVICE SECONDS LAYERS LIMIT. It loads the model, then runs one pass of
LAYERS
(`all` with `pool="none"`, `output` with `pool="mean"`) over SECONDS of noise and prints one JSON line. The
figure (Linux only) is the pass's peak resident set, reset after the load, less the resident set after the load; on
`cuda` it is the larger of that and the allocator's peak above what the weights hold.
"""

import importlib
import json
import sys
from pathlib import Path

import numpy
from senselab.audio.tasks.embeddings import transformers as tf
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import wire_form

PROC = Path("/proc/self")
RESET_PEAK = "5"
"""Written to `clear_refs`, it resets the peak resident set (`VmHWM`) of the process."""
KIB = 1024
UNLIMITED_BYTES = 2**62
"""Invariant: more memory than any host has, so that a worker given it refuses no length."""


def status_kib(field: str) -> int:
    """Return `field` (`VmRSS` or `VmHWM`) of this process in KiB."""
    line = next(ln for ln in (PROC / "status").read_text().splitlines() if ln.startswith(f"{field}:"))
    return int(line.split()[1])


def main(  # noqa: PLR0913 - the model and its revision, the device, the length, the choice and the limit
    model: str, revision: str, device: str, seconds: str, layers: str, limit: str
) -> dict[str, float | str]:
    """Return the peak bytes over the loaded weights of one `layers` pass over `seconds` of audio on `device`.

    `limit` is `unlimited` to give the worker so much memory that its length limit refuses nothing.
    """
    torch = importlib.import_module("torch")
    state = tf.load({"model": {"source": "hf", "id": model, "identity": revision}, "device": device})
    samples = (numpy.random.default_rng(0).standard_normal(round(float(seconds) * tf.EXPECTED_RATE)) * 0.1).astype(
        numpy.float32
    )
    item = {"id": "a", "inputs": {"audio": wire_form(Audio.from_array(samples[None, :], tf.EXPECTED_RATE))}}
    if device == "cuda":
        torch.cuda.synchronize()
        held = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
    (PROC / "clear_refs").write_text(RESET_PEAK)
    loaded = status_kib("VmRSS")
    backend_params = {"memory_bytes": UNLIMITED_BYTES} if limit == "unlimited" else {}
    [result] = tf.handle(
        state,
        [item],
        {"layers": layers, "pool": "none" if layers == "all" else "mean", "backend_params": backend_params},
    )
    assert "outputs" in result, result
    peaks = [(status_kib("VmHWM") - loaded) * KIB]
    if device == "cuda":
        peaks.append(torch.cuda.max_memory_allocated() - held)
    return {"seconds": seconds, "peak_bytes": float(max(peaks))}


if __name__ == "__main__":
    print(json.dumps(main(*sys.argv[1:7])))
