"""`audio.normalize_loudness`: one gain to a target loudness, and what it says when the peak is in the way."""

import math
from typing import Any

import numpy
import pytest
from pydantic import ValidationError
from senselab.audio.tasks import normalize_loudness
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases

LOCK_RECORDS = packaged_lock_records("senselab")
RATE = 48_000


def _tone(amplitude: float, seconds: float = 2.0) -> Audio:
    t = numpy.arange(round(seconds * RATE)) / RATE
    return Audio.from_array((amplitude * numpy.sin(2.0 * numpy.pi * 997.0 * t)).astype(numpy.float32), RATE)


def _click() -> Audio:
    """A quiet tone (-40 dBFS) with one full-scale sample."""
    samples = _tone(0.01).read().copy()
    samples[0, RATE] = 1.0
    return Audio.from_array(samples, RATE)


def _run(audio: Audio, **params: Any) -> tuple[Audio, dict[str, float]]:  # noqa: ANN401
    [result] = normalize_loudness.handle(
        None, [{"id": "a", "inputs": {"audio": wire_form(audio)}}], {**params, "backend_params": {}}
    )
    assert "error" not in result, result["error"]
    out = {port: from_wire_form(form) for port, form in result["outputs"].items()}
    gained, report = out["audio"], out["report"]
    assert isinstance(gained, Audio) and isinstance(report, Intervals)
    assert report.values is not None and report.values.shape == (1, 4)
    return gained, dict(zip(report.value_names, report.values[0].tolist(), strict=True))


@pytest.mark.logic
def test_one_gain_takes_the_loudness_to_the_target() -> None:
    """A -3.01 LUFS tone to -23 LUFS is a gain of -19.99 dB, on every sample, on the same clock."""
    source = _tone(1.0)
    audio, report = _run(source, target_lufs=-23.0)
    assert audio.anchor == source.anchor and audio.sampling_rate == RATE
    assert report["measured_lufs"] == pytest.approx(-3.01, abs=0.02) and report["gain_lowered"] == 0.0
    assert report["gain_db"] == pytest.approx(-19.99, abs=0.02)
    numpy.testing.assert_allclose(audio.read(), source.read() * 10 ** (report["gain_db"] / 20), rtol=1e-6)
    assert _run(audio, target_lufs=-23.0)[1]["gain_db"] == pytest.approx(0.0, abs=1e-4)


@pytest.mark.logic
def test_the_default_lowers_the_gain_at_full_scale_and_says_so() -> None:
    """A full-scale click leaves no room: the sound is unchanged, under the target, and marked."""
    audio, report = _run(_click(), target_lufs=-16.0)
    assert report["gain_lowered"] == 1.0 and report["gain_db"] == 0.0 and report["peak_after"] == 1.0
    assert report["measured_lufs"] + report["gain_db"] < -30.0
    numpy.testing.assert_array_equal(audio.read(), _click().read())


@pytest.mark.logic
def test_allow_applies_the_gain_as_asked() -> None:
    """Samples pass full scale and none is clipped."""
    audio, report = _run(_click(), target_lufs=-16.0, peak_action="allow")
    assert report["gain_lowered"] == 0.0 and report["measured_lufs"] + report["gain_db"] == pytest.approx(-16.0)
    assert report["peak_after"] > 1.0
    assert float(numpy.abs(audio.read()).max()) == pytest.approx(report["peak_after"], rel=1e-6)


@pytest.mark.logic
@pytest.mark.parametrize("audio", [_tone(0.5, 0.399), _tone(0.0)])
def test_a_recording_with_no_loudness_is_returned_unchanged(audio: Audio) -> None:
    """No gain is invented."""
    out, report = _run(audio, target_lufs=-23.0)
    numpy.testing.assert_array_equal(out.read(), audio.read())
    assert math.isnan(report["measured_lufs"]) and report["gain_db"] == 0.0 and report["gain_lowered"] == 0.0


@pytest.mark.logic
@pytest.mark.parametrize("params", [{}, {"target_lufs": 1.0}, {"target_lufs": -23.0, "peak_action": "clip"}])
def test_the_target_must_be_given_and_in_range(params: dict[str, Any]) -> None:
    """No target is chosen for the caller."""
    with pytest.raises(ValidationError):
        normalize_loudness.NormalizeLoudnessParams.model_validate(params)


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("audio.normalize_loudness::", "audio.normalize_loudness/numpy::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()
