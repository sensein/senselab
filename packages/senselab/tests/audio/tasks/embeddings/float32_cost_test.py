"""What running the forward without TF32 costs on a GPU: the median time of one forward with and without it, printed."""

import statistics
import time
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext

import numpy
import pytest
from senselab._api.packaged import CATALOGUE
from senselab.audio.tasks.embeddings import transformers as tf
from senselab_worker.precision import EXACT, computing

torch = pytest.importorskip("torch")

REPEATS = 5
"""Timed forwards per setting, after one that is not timed."""
SECONDS = 30
"""The length of the audio timed: one Whisper window."""


def _median_seconds(forward: Callable[[], object], context: Callable[[], AbstractContextManager[object]]) -> float:
    with torch.inference_mode(), context():
        forward()
        times = []
        for _ in range(REPEATS):
            torch.cuda.synchronize()
            began = time.perf_counter()
            forward()
            torch.cuda.synchronize()
            times.append(time.perf_counter() - began)
    return statistics.median(times)


@pytest.mark.usecase
@pytest.mark.model
@pytest.mark.skipif(not torch.cuda.is_available(), reason="the cost is measured on a GPU")
@pytest.mark.parametrize("layers", ["output", "all"])
@pytest.mark.parametrize("model", [tf.WAV2VEC2_MODEL, tf.WHISPER_MODEL])
def test_the_cost_of_the_forward_without_tf32(model: str, layers: str) -> None:
    """Print the median time of one forward over 30 s with TF32 off (the worker's) and with the process's own flags."""
    encoder = tf.Encoder.pinned({"id": model, "identity": CATALOGUE.entry(model).revision}, "cuda", "float32")
    samples = (numpy.random.default_rng(0).standard_normal(SECONDS * tf.EXPECTED_RATE) * 0.1).astype(numpy.float32)
    inputs = encoder.extractor(samples, sampling_rate=tf.EXPECTED_RATE, return_tensors="pt")
    features = inputs[encoder.extractor.model_input_names[0]].to("cuda")

    def forward() -> object:
        return encoder.model(features, output_hidden_states=layers == "all")

    exact = _median_seconds(forward, lambda: computing(EXACT))
    process = _median_seconds(forward, nullcontext)
    print(f"float32 cost {model} layers={layers}: TF32 off {exact * 1e3:.1f} ms, process flags {process * 1e3:.1f} ms")
    assert exact > 0 and process > 0
