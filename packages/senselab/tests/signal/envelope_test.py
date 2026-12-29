"""`signal.envelope`: the Hilbert or RMS envelope of a series, linear or in dBFS, against known answers and 1.x."""

import base64
import json
import math
from pathlib import Path
from typing import Any

import numpy
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from senselab.signal.tasks import channels as ch
from senselab.signal.tasks import crop
from senselab.signal.tasks import envelope as env
from senselab.signal.tasks.floor import FLOOR_DBFS
from senselab.signal.tasks.series import clock_of
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.graph import _accepts
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio, ChannelInfo, RegularGroup, RegularRecording
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.consolidation import load_inventory
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.signal_samples import Refused, Run
from senselab_core.testing.synth import accelerometry
from senselab_worker.faults import ContentFault, UnsupportedInput

LOCK_RECORDS = packaged_lock_records("senselab")
HERE = Path(__file__).resolve().parent
MEMBERS = HERE.parent / "consolidation" / "members.yaml"
GOLDEN = json.loads((HERE / "data" / "envelope_1x.json").read_text())
RATE = 1000.0
HALF = 5
"""Half of the 11-sample window of `smooth_s=0.01` at 1 kHz: the edge samples 1.x padded with zeros."""
SLOW = settings(max_examples=25)


def _golden(key: str, shape: tuple[int, ...]) -> numpy.ndarray:
    return numpy.frombuffer(base64.b64decode(GOLDEN[key]), dtype="<f4").reshape(shape)


def _noise() -> numpy.ndarray:
    return (numpy.random.default_rng(7).standard_normal((2, 400)) * 0.2).astype(numpy.float32)


def _stepped_tone() -> Audio:
    """A 100 Hz tone of amplitude 0.2 for one second, then 0.8 for one second, at 1 kHz."""
    t = numpy.arange(2000) / RATE
    amplitude = numpy.where(t < 1.0, 0.2, 0.8)
    return Audio.from_array((amplitude * numpy.sin(2 * numpy.pi * 100.0 * t)).astype(numpy.float32), RATE)


def _call(run: Run, series: Any, **params: Any) -> Any:  # noqa: ANN401
    return run(env, params, series=series)["envelope"]


@pytest.mark.logic
def test_the_hilbert_envelope_of_a_step_in_amplitude_is_the_amplitude(run: Run) -> None:
    """Away from the step and the ends a tone's envelope is its amplitude: 0.2 then 0.8."""
    out = _call(run, _stepped_tone(), method="hilbert", units="linear")
    x = out.read()[0]
    numpy.testing.assert_allclose(x[200:800], 0.2, atol=0.01)
    numpy.testing.assert_allclose(x[1200:1800], 0.8, atol=0.01)
    assert out.read().dtype == numpy.float32 and out.sampling_rate == RATE and out.frames == 2000


@pytest.mark.logic
def test_the_rms_envelope_of_a_tone_is_its_amplitude_over_root_two(run: Run) -> None:
    """Over a whole number of periods (10 at 100 Hz in 0.1 s) a sine's RMS is A / sqrt(2)."""
    out = _call(run, _stepped_tone(), method="rms", smooth_s=0.1, units="linear")
    x = out.read()[0]
    numpy.testing.assert_allclose(x[200:800], 0.2 / math.sqrt(2), rtol=0.01)
    numpy.testing.assert_allclose(x[1200:1800], 0.8 / math.sqrt(2), rtol=0.01)


@pytest.mark.logic
def test_dbfs_is_twenty_log10_of_the_linear_envelope(run: Run) -> None:
    """A 0.8 amplitude reads 20 log10(0.8) dBFS, and the units say so."""
    out = _call(run, _stepped_tone(), method="hilbert", units="dbfs")
    assert type(out) is RegularRecording and {c.units for c in out.channels} == {"dBFS"}
    numpy.testing.assert_allclose(out.read()[0][1200:1800], 20 * math.log10(0.8), atol=0.1)


@pytest.mark.logic
def test_a_sample_with_no_decibel_value_reads_the_resolution_floor(run: Run) -> None:
    """Silence is below float32 resolution: it reads 20 log10(eps) dBFS, finite, as a regular series holds no NaN."""
    out = _call(run, Audio.from_array(numpy.zeros((1, 100), dtype=numpy.float32), RATE), units="dbfs")
    assert numpy.all(out.read() == numpy.float32(FLOOR_DBFS))
    assert FLOOR_DBFS == pytest.approx(-138.47, abs=0.01)


@pytest.mark.logic
def test_the_median_smoothed_envelope_is_not_pulled_down_where_it_falls_at_the_start(run: Run) -> None:
    """A tone whose amplitude starts at 1 and falls fast reads about 1 at sample 0, not the padded window's minimum."""
    t = numpy.arange(2000) / RATE
    amplitude = 1.0 - 0.8 * numpy.sin(2 * numpy.pi * 2.0 * t)
    tone = Audio.from_array((amplitude * numpy.sin(2 * numpy.pi * 100.0 * t)).astype(numpy.float32), RATE)
    x = _call(run, tone, smooth_s=0.1, units="linear").read()[0]
    assert abs(x[0] - 1.0) < 0.05


@pytest.mark.logic
@SLOW
@given(seed=st.integers(0, 2**16), window_s=st.sampled_from([0.005, 0.0071, 0.02, 0.05]))
def test_rms_after_digital_silence_is_finite_and_zero_where_the_window_holds_only_silence(
    seed: int, window_s: float
) -> None:
    """Sound then zeros: a window of zeros holds nothing of the sound before it."""
    rate = 16000.0
    x = numpy.zeros((1, 6000))
    x[0, :3000] = numpy.random.default_rng(seed).standard_normal(3000) * 0.9
    out = env.envelope(x, rate, "rms", window_s, "linear")
    assert numpy.all(numpy.isfinite(out)) and numpy.all(out >= 0)
    assert numpy.all(out[0, 3000 + round(window_s * rate) :] == 0.0)


@pytest.mark.logic
@pytest.mark.parametrize("window", [1, 4, 5, 300])
def test_rms_is_over_the_samples_of_each_window_alone(window: int) -> None:
    """Sound 1e-7 of the sound before it reads its own level; the ends are reflected, over a window longer than all."""
    rng = numpy.random.default_rng(window)
    x = numpy.concatenate((rng.standard_normal(100), 1e-7 * rng.standard_normal(100)))
    beyond = numpy.pad(x, window, mode="symmetric")
    first = window - window // 2
    expected = [math.sqrt(numpy.mean(beyond[first + i : first + i + window] ** 2)) for i in range(x.size)]
    out = env.envelope(x[None], 1.0, "rms", float(window), "linear")
    numpy.testing.assert_allclose(out[0], expected, rtol=1e-12)


@pytest.mark.logic
def test_each_channel_has_its_own_envelope_and_keeps_its_name(run: Run) -> None:
    """Channels are not averaged: two channels give two envelopes, named as they were, on the input's anchor."""
    series = Audio.from_array(_noise(), RATE)
    out = _call(run, series, units="linear")
    assert type(out) is RegularRecording and out.anchor == series.anchor and out.read().shape == (2, 400)
    assert [(c.name, c.type, c.units) for c in out.channels] == [("ch0", "audio", "FS"), ("ch1", "audio", "FS")]
    one = _call(run, Audio.from_array(_noise()[1:], RATE), units="linear")
    numpy.testing.assert_array_equal(out.read()[1], one.read()[0])


@pytest.mark.logic
def test_an_envelope_of_accelerometry_is_in_its_units_on_its_clock(run: Run) -> None:
    """A linear envelope is in the units of its samples, and is not itself accelerometry."""
    source = accelerometry(2.0, 50.0)
    out = _call(run, source, method="hilbert", units="linear")
    assert type(out) is RegularRecording and out.anchor == source.anchor
    assert {c.units for c in out.channels} == {"g"} and out.read().shape[0] == 3


@pytest.mark.logic
def test_an_envelope_of_a_bare_group_is_on_the_groups_clock(run: Run) -> None:
    """Spans found on the group, which name its clock, cut its envelope."""
    source = accelerometry(2.0, 50.0).group
    out = _call(run, source, method="hilbert", units="linear")
    assert type(out) is RegularRecording and out.anchor.clock_id == clock_of(source)


@pytest.mark.logic
@pytest.mark.parametrize("units", ["linear", "dbfs"])
def test_spans_found_on_a_sound_cut_its_envelope(run: Run, units: str) -> None:
    """The clips of an envelope are plain regular series too, not sounds."""
    source = _stepped_tone()
    spans = Intervals(
        start_ns=numpy.array([500_000_000]),
        end_ns=numpy.array([1_000_000_000]),
        label=numpy.array(["s"]),
        clock_id=source.anchor.clock_id,
        time_step_ns=1,
    )
    [clip] = run(crop, {"pad_s": 0.0}, series=_call(run, source, units=units), spans=spans)["clips"]
    assert type(clip) is RegularRecording and clip.frames == RATE / 2


@pytest.mark.logic
def test_an_envelope_is_refused_where_a_sound_is_needed() -> None:
    """A pipeline that wires an envelope into a task for sound is refused when it is checked; `signal.crop` takes it."""
    ports = {task.name: task for task in REGISTRY.tasks()}
    made = ports["signal.envelope"].outputs["envelope"]
    assert not _accepts(made, "Audio")
    assert _accepts(made, ports["signal.crop"].inputs["series"])
    assert _accepts(made, ports["signal.track_movement"].inputs["track"])


@pytest.mark.logic
def test_dbfs_is_refused_for_samples_that_are_not_full_scale(refused: Refused) -> None:
    """A decibel is relative to full scale; samples in g have none: the class is not taken, and the error says so."""
    error = refused(env, {"units": "dbfs"}, series=accelerometry(2.0, 50.0))
    assert isinstance(error, UnsupportedInput) and "FS" in str(error)


@pytest.mark.logic
def test_rms_needs_a_window_and_a_window_is_positive_and_finite() -> None:
    """RMS over no window is undefined; a window of zero, a negative or a non-finite width is no window."""
    with pytest.raises(ValidationError, match="rms"):
        env.EnvelopeParams(method="rms")
    for bad in (0.0, -0.1, math.inf, math.nan):
        with pytest.raises(ValidationError):
            env.EnvelopeParams(smooth_s=bad)


@pytest.mark.logic
def test_a_series_without_samples_is_a_content_fault(refused: Refused) -> None:
    """The Hilbert transform of nothing is undefined: the item fails, naming the series."""
    empty = RegularGroup(
        channels=(ChannelInfo(name="c", type="audio", units="FS"),),
        sampling_rate=RATE,
        data=numpy.zeros((1, 0), dtype=numpy.float32),
    )
    assert isinstance(refused(env, {}, series=empty), ContentFault)


@pytest.mark.logic
@SLOW
@given(seed=st.integers(0, 2**16), gain=st.floats(0.1, 10.0), method=st.sampled_from(["hilbert", "rms"]))
def test_the_linear_envelope_is_non_negative_and_scales_with_the_input(seed: int, gain: float, method: str) -> None:
    """For either method the envelope is >= 0 and `E(g x) = g E(x)`; in dBFS the gain adds 20 log10(g)."""
    x = numpy.random.default_rng(seed).standard_normal((2, 200))
    window = 0.021 if method == "rms" else None
    base = env.envelope(x, RATE, method, window, "linear")
    scaled = env.envelope(gain * x, RATE, method, window, "linear")
    assert numpy.all(base >= 0)
    numpy.testing.assert_allclose(scaled, gain * base, rtol=1e-9, atol=1e-12)
    numpy.testing.assert_allclose(
        env.envelope(gain * x, RATE, method, window, "dbfs"),
        env.envelope(x, RATE, method, window, "dbfs") + 20 * math.log10(gain),
        atol=1e-6,
    )


def _member(name: str) -> Any:  # noqa: ANN401
    (member,) = [m for g in load_inventory(MEMBERS).groups for m in g.members if m.name == name]
    return member


SMOOTH_S = 0.01
"""The 1.x golden's `MedianSmoothing(window_s=0.01)`: an 11-sample window at 1 kHz."""


@pytest.mark.logic
def test_member_analytic_magnitude_parity(run: Run) -> None:
    """C-2's `analytic_magnitude` is the unsmoothed linear Hilbert envelope, one row per channel (`axis=-1`)."""
    member = _member("analytic_magnitude")
    assert (member.task, member.status) == ("signal.envelope", "ported")
    assert member.former_defaults == {"axis": "-1"}
    out = _call(run, Audio.from_array(_noise(), RATE), method="hilbert", units="linear")
    numpy.testing.assert_allclose(out.read(), _golden("analytic_magnitude", (2, 400)), rtol=0, atol=1e-6)


@pytest.mark.logic
def test_member_analytic_envelope_parity(run: Run) -> None:
    """C-2's `analytic_envelope` is the linear Hilbert envelope of the channel mean; the mean is `signal.channels`."""
    member = _member("analytic_envelope")
    assert (member.task, member.status) == ("signal.envelope", "ported")
    mono = run(ch, {"op": "mean", "channels": []}, series=Audio.from_array(_noise(), RATE))["channels"]
    out = _call(run, mono, method="hilbert", units="linear")
    numpy.testing.assert_allclose(out.read()[0], _golden("analytic_envelope", (400,)), rtol=0, atol=1e-6)
    assert GOLDEN["analytic_envelope_resolution"] == float(numpy.finfo(numpy.float32).eps)


@pytest.mark.logic
def test_member_envelope_dbfs_parity(run: Run) -> None:
    """C-2's `envelope_dbfs` of the mean's magnitude under `MedianSmoothing(0.01)` is `smooth_s=0.01`, `dbfs`."""
    member = _member("envelope_dbfs")
    assert (member.task, member.status) == ("signal.envelope", "ported")
    mono = run(ch, {"op": "mean", "channels": []}, series=Audio.from_array(_noise(), RATE))["channels"]
    out = _call(run, mono, method="hilbert", smooth_s=SMOOTH_S, units="dbfs")
    numpy.testing.assert_allclose(
        out.read()[0][HALF:-HALF], _golden("envelope_dbfs", (400,))[HALF:-HALF], rtol=0, atol=1e-4
    )


@pytest.mark.logic
def test_member_hilbert_envelope_dbfs_parity(run: Run) -> None:
    """C-2's `hilbert_envelope_dbfs` is the same on the audio; unmeasurable samples read the floor, not NaN."""
    member = _member("hilbert_envelope_dbfs")
    assert (member.task, member.status) == ("signal.envelope", "ported")
    out = _call(run, Audio.from_array(_noise()[:1], RATE), method="hilbert", smooth_s=SMOOTH_S, units="dbfs")
    numpy.testing.assert_allclose(
        out.read()[0][HALF:-HALF], _golden("hilbert_envelope_dbfs", (400,))[HALF:-HALF], rtol=0, atol=1e-4
    )
    silent = _call(
        run, Audio.from_array(numpy.zeros((1, 100), dtype=numpy.float32), RATE), smooth_s=SMOOTH_S, units="dbfs"
    )
    assert GOLDEN["silent_is_nan"] and numpy.isnan(_golden("silent_dbfs", (100,))).all()
    numpy.testing.assert_allclose(silent.read(), FLOOR_DBFS, atol=1e-4)


@pytest.mark.logic
def test_defaults_declared_per_member() -> None:
    """Each member's params are values of the task's declared params; the task's defaults add nothing to them."""
    for name in ("analytic_magnitude", "analytic_envelope", "envelope_dbfs", "hilbert_envelope_dbfs"):
        member = _member(name)
        given = {k: v for k, v in member.params.items() if v is not None}
        params = env.EnvelopeParams.model_validate(given)
        assert (params.method, params.units) == (member.params["method"], member.params["units"])
        assert params.smooth_s is None


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("signal.envelope::", "signal.envelope/numpy::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()
