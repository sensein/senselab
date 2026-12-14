"""A `like` task keeps its input's class and clock: an Audio stays Audio and spans found on it still cut its result."""

from types import ModuleType
from typing import Any

import numpy
import pytest
from senselab.signal.tasks import channels, crop, envelope, resample, rescale
from senselab.signal.tasks import filter as flt
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Accelerometry, Audio
from senselab_core.testing.signal_samples import Run
from senselab_core.testing.synth import accelerometry, tone

CASES = [
    pytest.param(channels, {"op": "mean", "channels": []}, id="channels"),
    pytest.param(envelope, {"method": "hilbert", "smooth_s": None, "units": "linear"}, id="envelope"),
    pytest.param(flt, {"kind": "highpass", "cutoff_hz": [2.0], "order": None}, id="filter"),
    pytest.param(resample, {"target_rate": 25}, id="resample"),
    pytest.param(rescale, {"to_units": "m/s^2"}, id="rescale"),
]


def _inputs() -> list[Any]:
    return [tone(5.0, duration_s=2.0, sampling_rate=50), accelerometry(2.0, 50.0)]


@pytest.mark.logic
@pytest.mark.parametrize(("module", "params"), CASES)
def test_the_output_is_the_inputs_class_on_the_inputs_clock(
    run: Run, module: ModuleType, params: dict[str, Any]
) -> None:
    """Every class the task accepts comes out as itself, with the input's anchor, so its clock is not moved."""
    kept = 0
    for source in _inputs():
        if module is rescale and isinstance(source, Audio):
            continue
        [(_, out)] = run(module, params, series=source).items()
        assert type(out) is type(source) and out.anchor == source.anchor
        kept += 1
    assert kept


@pytest.mark.logic
@pytest.mark.parametrize(("module", "params"), CASES)
def test_spans_found_on_the_input_still_cut_the_result(run: Run, module: ModuleType, params: dict[str, Any]) -> None:
    """Spans on the raw recording's clock crop a filtered, rescaled or resampled one."""
    source = accelerometry(2.0, 50.0)
    [(_, processed)] = run(module, params, series=source).items()
    spans = Intervals(
        start_ns=numpy.array([500_000_000]),
        end_ns=numpy.array([1_000_000_000]),
        label=numpy.array(["s"]),
        clock_id=source.anchor.clock_id,
        time_step_ns=1,
    )
    [clip] = run(crop, {"pad_s": 0.0}, series=processed, spans=spans)["clips"]
    assert isinstance(clip, Accelerometry)
