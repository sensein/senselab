"""The length limit of each model, derived from the memory profile, keeps a pass inside the pass bytes, measured."""

import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from senselab._api.packaged import CATALOGUE
from senselab.audio.tasks.embeddings import memory
from senselab.audio.tasks.embeddings import transformers as tf

torch = pytest.importorskip("torch")

PROBE = Path(__file__).resolve().parent / "layer_limit_fixture.py"
PROFILE = memory.memory_profile()
DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
LADDER_S = (30, 60, 120, 180)
"""Invariant: the lengths, in seconds, whose peaks the ladder measures: whole Whisper windows, from one to six."""
CASES = [
    (model, layers)
    for model, devices in PROFILE.costs.items()
    for layers in sorted({layers for modes in devices.values() for layers in modes})
]
LADDER_CASES = [
    (tf.WAV2VEC2_MODEL, "all"),
    (tf.WAV2VEC2_MODEL, "output"),
    (tf.WHISPER_MODEL, "all"),
    (tf.WHISPER_MODEL, "output"),
]
"""The models and `layers` whose peaks the ladder measures, including the one-vector path of Whisper, which is flat."""


def _peak(model: str, device: str, seconds: float, layers: str, limit: str) -> float:
    done = subprocess.run(  # noqa: S603 - this interpreter and the fixture beside this file
        [sys.executable, str(PROBE), model, CATALOGUE.entry(model).revision, device, str(seconds), layers, limit],
        check=True,
        capture_output=True,
        text=True,
    )
    return float(json.loads(done.stdout.splitlines()[-1])["peak_bytes"])


def _skip_without_a_readable_peak(device: str) -> None:
    if not sys.platform.startswith("linux"):
        pytest.skip("the resident peak of a pass alone is readable on Linux only")


@pytest.mark.usecase
@pytest.mark.model
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(("model", "layers"), CASES)
def test_a_pass_at_the_derived_limit_stays_inside_the_default_pass_bytes(
    model: str, layers: str, device: str, record_property: Callable[[str, object], None]
) -> None:
    """An item of exactly the limit the default pass bytes give peaks at most those bytes above the weights."""
    _skip_without_a_readable_peak(device)
    cost = PROFILE.costs[model]["cuda" if device == "cuda" else "cpu"][layers]
    seconds = memory.limit_samples(cost, tf.EXPECTED_RATE, PROFILE.default_pass_bytes) / tf.EXPECTED_RATE
    above = _peak(model, device, seconds, layers, "limited")
    record_property("peak_above_weights_mib", round(above / 2**20))
    print(f"derived limit {model} {device} {layers}: {seconds:g} s peaks {above / 2**20:.0f} MiB above the weights")
    assert above <= PROFILE.default_pass_bytes


@pytest.mark.usecase
@pytest.mark.model
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(("model", "layers"), LADDER_CASES)
def test_the_ladder_of_peaks_the_profile_is_fitted_from(model: str, layers: str, device: str) -> None:
    """Print the peak above the weights at each length of the ladder, as the lines `fit_embedding_memory.py` reads."""
    _skip_without_a_readable_peak(device)
    for seconds in LADDER_S:
        peak = _peak(model, device, seconds, layers, "unlimited")
        print(f"embedding-memory {model} {device} {layers} {seconds} {peak:.0f}")
