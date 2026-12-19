"""The all-layers limit of each model keeps one worker's pass inside the per-worker memory budget, measured."""

import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from senselab._api.packaged import CATALOGUE
from senselab.audio.tasks.embeddings import transformers as tf

torch = pytest.importorskip("torch")

PROBE = Path(__file__).resolve().parent / "layer_limit_fixture.py"
BUDGET_BYTES = 4 * 2**30
"""The per-worker budget: 4 GiB of memory above the loaded weights, as the span limits of `audio.align`."""
DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]


def _peak(model: str, device: str, seconds: str) -> float:
    done = subprocess.run(  # noqa: S603 - this interpreter and the fixture beside this file
        [sys.executable, str(PROBE), model, CATALOGUE.entry(model).revision, device, seconds],
        check=True,
        capture_output=True,
        text=True,
    )
    return float(json.loads(done.stdout.splitlines()[-1])["peak_bytes"])


@pytest.mark.usecase
@pytest.mark.model
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("model", list(tf.ALL_LAYERS_SAMPLES))
def test_a_pass_at_the_all_layers_limit_stays_inside_the_budget(
    model: str, device: str, record_property: Callable[[str, object], None]
) -> None:
    """An item of exactly the limit peaks at most `BUDGET_BYTES` above the loaded weights, alone in a process."""
    if device == "cpu" and not sys.platform.startswith("linux"):
        pytest.skip("the resident peak of a pass alone is readable on Linux only")
    seconds = tf.ALL_LAYERS_SAMPLES[model] / tf.EXPECTED_RATE
    above = _peak(model, device, str(seconds))
    record_property("peak_above_weights_mib", round(above / 2**20))
    print(f"all-layers limit {model} {device}: {seconds:g} s peaks {above / 2**20:.0f} MiB above the weights")
    assert above <= BUDGET_BYTES
