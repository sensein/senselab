"""Measure the peak memory of one SepFormer `separate()` call on the CPU: one process, one length.

Usage, in the `speechbrain` env::

    python benchmarks/sepformer_peak.py MODEL_ID REVISION SECONDS

Prints one JSON object: `seconds`, `baseline_bytes` (resident set after the model loaded) and `above_bytes` (the peak
resident set of the call minus it). The values of `data/sepformer_memory.py` are `above_bytes / 1e9`.
"""

import gc
import json
import os
import resource
import subprocess
import sys

import numpy
import torch

RATE = 16_000
SAMPLE_GAIN = 0.3
SEED = 0


def resident_bytes() -> int:
    """Return this process's resident set in bytes."""
    return int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())]).split()[0]) * 1024


def peak_bytes() -> int:
    """Return the highest resident set this process has had, in bytes (`ru_maxrss` is bytes on macOS, KiB elsewhere)."""
    unit = 1 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit


def main() -> None:
    """Load the model at its revision, run one forward pass over noise and print the peak."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415 - loads after the arguments are read
    from speechbrain.inference.separation import SepformerSeparation  # noqa: PLC0415

    model_id, revision, seconds = sys.argv[1], sys.argv[2], float(sys.argv[3])
    separator = SepformerSeparation.from_hparams(
        source=snapshot_download(model_id, revision=revision), run_opts={"device": "cpu"}
    )
    gc.collect()
    baseline = resident_bytes()
    noise = numpy.random.default_rng(SEED).uniform(-1, 1, round(seconds * RATE)).astype(numpy.float32)
    with torch.inference_mode():
        separator.separate_batch(torch.from_numpy(SAMPLE_GAIN * noise[None, :]))
    print(json.dumps({"seconds": seconds, "baseline_bytes": baseline, "above_bytes": peak_bytes() - baseline}))


if __name__ == "__main__":
    main()
