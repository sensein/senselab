"""`signal.qc`: gaps, flatlines, clipping and discontinuities as intervals, and per-window quality measures."""

import json
import math
from pathlib import Path
from typing import Any

import numpy
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from senselab.signal.tasks import place, qc
from senselab.signal.tasks import series as series_helpers
from senselab.signal.tasks.floor import FLOOR_DBFS
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Accelerometry, Audio, ChannelInfo, RegularGroup
from senselab_core.runtime.audio_io import READER
from senselab_core.runtime.execution import absence
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.consolidation import load_inventory
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.signal_samples import Refused, Run
from senselab_core.testing.synth import accelerometry
from senselab_worker.faults import UnsupportedInput

LOCK_RECORDS = packaged_lock_records("senselab")
HERE = Path(__file__).resolve().parent
MEMBERS = HERE.parent / "consolidation" / "members.yaml"
GOLDEN = json.loads((HERE / "data" / "signal_qc_1x.json").read_text())
NS = 1_000_000_000
RATE = 16000.0
PORTS = ("clipping", "gaps", "flatline", "discontinuities", "measures")


def _audio(x: numpy.ndarray, rate: float = RATE) -> Audio:
    return Audio.from_array(numpy.asarray(x, dtype=numpy.float32).reshape(1, -1), rate)


def _sine(seconds: float, freq: float = 220.0, amplitude: float = 0.3, noise: float = 0.005) -> numpy.ndarray:
    n = round(seconds * RATE)
    rng = numpy.random.default_rng(5)
    return amplitude * numpy.sin(2 * numpy.pi * freq * numpy.arange(n) / RATE) + noise * rng.standard_normal(n)


def _planted() -> Audio:
    """Two seconds of a 220 Hz tone with a gap, a flat stretch and a clipped stretch planted in it."""
    x = _sine(2.0)
    x[8000:9600] = 0.0
    x[16000:17600] = 0.2
    x[24000:24400] = 0.9
    return _audio(x)


def _rows(out: Intervals) -> list[tuple[int, int]]:
    return list(zip(out.start_ns.tolist(), out.end_ns.tolist(), strict=True))


def _ns(frame: int, rate: float = RATE) -> int:
    return int(series_helpers.ns_at(frame, rate))


def _columns(out: Intervals) -> dict[str, list[float]]:
    assert out.values is not None
    return {n: out.values[:, i].tolist() for i, n in enumerate(out.value_names)}


@pytest.mark.logic
def test_qc_finds_planted_clip_flatline_gap(run: Run) -> None:
    """A planted stretch of zeros is a gap, a held 0.2 a flatline and a held peak a clip; each in its own output.

    A clip event ends at its last sample within the near threshold of the extreme: the 400 held ones.
    """
    audio = _planted()
    out = run(qc, {}, series=audio)
    assert _rows(out["gaps"]) == [(_ns(8000), _ns(9600))]
    assert (_ns(16000), _ns(17600)) in _rows(out["flatline"])
    assert (_ns(8000), _ns(9600)) not in _rows(out["flatline"])
    assert _rows(out["clipping"]) == [(_ns(24000), _ns(24400))]
    assert out["clipping"].values is not None and out["clipping"].values[:, 0].tolist() == [1.0]
    assert {out[p].clock_id for p in PORTS} == {audio.anchor.clock_id}


@pytest.mark.logic
def test_qc_emits_measures_not_labels(run: Run) -> None:
    """Every output is numbers on intervals: a label column that is a channel index, and value columns with units.

    There is no verdict: no output holds a name such as good or bad, the params take no threshold to judge by, and a
    clean and a damaged recording differ in their numbers only.
    """
    out = run(qc, {"measures": ["snr_db", "clipped_fraction", "out_of_range_fraction"]}, series=_planted())
    assert tuple(out) == PORTS
    for port in PORTS:
        assert isinstance(out[port], Intervals) and out[port].label.dtype.kind == "i"
    measures = out["measures"]
    assert measures.value_names == ("ch0.snr_db", "ch0.clipped_fraction", "ch0.out_of_range_fraction")
    assert measures.value_units == ("dB", "1", "1") and measures.values is not None
    assert numpy.isfinite(measures.values).all() and measures.values.dtype == numpy.float64
    assert set(qc.QcParams.model_fields) == {
        "measures",
        "window_s",
        "line_hz",
        "valid_range",
        "gap_min_s",
        "flatline_min_s",
    }
    clean = run(qc, {"measures": ["clipped_fraction"]}, series=_audio(_sine(2.0)))["measures"]
    assert clean.values is not None and clean.values.tolist() == [[0.0]]


@pytest.mark.logic
def test_clipped_fraction_is_the_share_of_each_window_inside_a_clip_event(run: Run) -> None:
    """The event is the 400 held samples of 32000: 0.0125 of the recording, and 400 of 16000 of its 1 s window."""
    whole = run(qc, {"measures": ["clipped_fraction"]}, series=_planted())["measures"]
    assert _columns(whole)["ch0.clipped_fraction"] == [pytest.approx(400 / 32000)]
    assert _rows(whole) == [(0, 2 * NS)]
    halves = run(qc, {"measures": ["clipped_fraction"], "window_s": 1.0}, series=_planted())["measures"]
    assert _rows(halves) == [(0, NS), (NS, 2 * NS)]
    assert _columns(halves)["ch0.clipped_fraction"] == [0.0, pytest.approx(400 / 16000)]


@pytest.mark.logic
def test_a_window_that_does_not_divide_the_recording_folds_its_tail_into_the_last_window(run: Run) -> None:
    """Windows tile the recording: 2 s in 0.75 s windows are two windows, the last 1.25 s long."""
    out = run(qc, {"measures": ["clipped_fraction"], "window_s": 0.75}, series=_planted())["measures"]
    assert _rows(out) == [(0, 750_000_000), (750_000_000, 2 * NS)]


@pytest.mark.logic
def test_out_of_range_fraction_counts_samples_beyond_the_types_bounds_in_the_channels_units(run: Run) -> None:
    """Accelerometry is bounded at 16 g: 10 of 1000 samples at 20 g read 0.01 on x; in m/s^2 the bound converts."""
    accel = accelerometry(10.0, 100.0)
    data = series_helpers.samples_of(accel).copy()
    data[0, 100:110] = 20.0
    group = RegularGroup(channels=accel.channels, sampling_rate=100.0, data=data)
    out = run(qc, {"measures": ["out_of_range_fraction"]}, series=group)["measures"]
    assert _columns(out) == {
        "x.out_of_range_fraction": [0.01],
        "y.out_of_range_fraction": [0.0],
        "z.out_of_range_fraction": [0.0],
    }
    metric = RegularGroup(
        channels=tuple(ChannelInfo(name=c.name, type=c.type, units="m/s^2") for c in accel.channels),
        sampling_rate=100.0,
        data=data * 9.80665,
    )
    again = run(qc, {"measures": ["out_of_range_fraction"]}, series=metric)["measures"]
    assert _columns(again) == _columns(out)


@pytest.mark.logic
def test_snr_is_the_mean_frame_power_over_the_quiet_frames_power(run: Run) -> None:
    """Half a second of noise at 0.01 then half a second of a 0.3 tone: about 10 log10(0.0225 / 1e-4) = 23.5 dB."""
    x = numpy.concatenate([0.01 * numpy.random.default_rng(1).standard_normal(8000), _sine(0.5, noise=0.0)])
    got = _columns(run(qc, {"measures": ["snr_db"]}, series=_audio(x))["measures"])["ch0.snr_db"][0]
    assert got == pytest.approx(23.5, abs=1.0)


@pytest.mark.logic
def test_the_share_of_silent_frames_the_snr_ignores_is_beside_it(run: Run) -> None:
    """A recording whose first fifth is zeros is measured on the rest; a silent one on none."""
    x = 0.1 * numpy.random.default_rng(0).standard_normal(16000)
    x[:3200] = 0.0
    both = {"measures": ["snr_db", "snr_frames_left_out"]}
    assert _columns(run(qc, both, series=_audio(x))["measures"])["ch0.snr_frames_left_out"] == [pytest.approx(0.2)]
    assert _columns(run(qc, both, series=_audio(numpy.zeros(8000)))["measures"])["ch0.snr_frames_left_out"] == [1.0]


@pytest.mark.logic
def test_a_window_with_no_measurable_frame_reads_the_floor_and_zero_frames_are_not_noise(run: Run) -> None:
    """Digital silence has no SNR: it reads `FLOOR_DBFS`, which `signal.summarize` masks.

    Half a tone and half digital zero measures the tone's frames only, so its SNR is that of a steady tone (near 0 dB),
    not a number set by the float floor (112 dB before frames at the floor were left out).
    """
    silent = run(qc, {"measures": ["snr_db"]}, series=_audio(numpy.zeros(8000)))["measures"]
    assert _columns(silent)["ch0.snr_db"] == [FLOOR_DBFS]
    half = numpy.concatenate([_sine(0.5, noise=0.0), numpy.zeros(8000)])
    got = _columns(run(qc, {"measures": ["snr_db"]}, series=_audio(half))["measures"])["ch0.snr_db"][0]
    assert abs(got) < 1.0


@pytest.mark.logic
def test_gravity_is_not_signal_power_to_the_snr_of_an_accelerometer(run: Run) -> None:
    """The 1 g on z does not count: a still accelerometer's three axes read alike, near 0 dB."""
    got = _columns(run(qc, {"measures": ["snr_db"]}, series=accelerometry(20.0, 100.0))["measures"])
    assert all(abs(v[0]) < 3.0 for v in got.values())


@pytest.mark.logic
def test_line_noise_is_the_share_of_power_within_the_half_width_of_the_mains_frequency(run: Run) -> None:
    """A 50 Hz tone of 0.03 beside a 220 Hz tone of 0.3 holds 1% of the power: -20.0 dB whatever the offset."""
    t = numpy.arange(16000) / RATE
    hum = 0.3 * numpy.sin(2 * numpy.pi * 220 * t) + 0.03 * numpy.sin(2 * numpy.pi * 50 * t)
    out = run(qc, {"measures": ["line_noise_db"], "line_hz": 50.0}, series=_audio(hum))["measures"]
    expected = 10 * math.log10(0.0009 / (0.09 + 0.0009))
    assert _columns(out)["ch0.line_noise_db"][0] == pytest.approx(expected, abs=0.3)
    offset = run(qc, {"measures": ["line_noise_db"], "line_hz": 50.0}, series=_audio(hum + 0.4))["measures"]
    assert _columns(offset)["ch0.line_noise_db"][0] == pytest.approx(expected, abs=0.3)
    clean = run(qc, {"measures": ["line_noise_db"], "line_hz": 50.0}, series=_audio(numpy.sin(2 * numpy.pi * 220 * t)))
    assert _columns(clean["measures"])["ch0.line_noise_db"][0] < -60.0


@pytest.mark.logic
def test_a_line_frequency_the_rate_cannot_hold_is_refused_and_the_measure_needs_it(refused: Refused) -> None:
    """50 Hz is Nyquist at 100 Hz, so its band is past it; `line_noise_db` and `line_hz` come together."""
    error = refused(qc, {"measures": ["line_noise_db"], "line_hz": 50.0}, series=accelerometry(5.0, 100.0))
    assert isinstance(error, UnsupportedInput) and "Nyquist" in str(error)
    for bad in (
        {"measures": ["line_noise_db"]},
        {"measures": ["snr_db"], "line_hz": 50.0},
        {"line_hz": -1.0},
        {"window_s": 0},
    ):
        with pytest.raises(ValidationError):
            qc.QcParams.model_validate(bad)


@pytest.mark.logic
def test_every_channel_has_its_own_events_and_columns_for_each_window(run: Run) -> None:
    """Three channels in two windows: a clip on y in the second and an excursion on z in the first stay where planted.

    The y clip is 60 held samples at 0.9; the z excursion is 20 samples at 1.5, beyond full scale and the channel's
    held extreme, so a clip event too. Columns run by channel, then measure in the order given, and rows by window.
    """
    rate = 1000.0
    data = 0.01 * numpy.random.default_rng(2).standard_normal((3, 10_000)).astype(numpy.float32)
    data[1, 7000:7060] = 0.9
    data[2, 1000:1020] = 1.5
    audio = Audio.from_array(data, rate)
    out = run(qc, {"measures": ["out_of_range_fraction", "clipped_fraction"], "window_s": 5.0}, series=audio)
    assert out["clipping"].label.tolist() == [1, 2]
    assert _rows(out["clipping"]) == [(_ns(7000, rate), _ns(7060, rate)), (_ns(1000, rate), _ns(1020, rate))]
    measures = out["measures"]
    names = [f"ch{c}.{m}" for c in range(3) for m in ("out_of_range_fraction", "clipped_fraction")]
    assert measures.value_names == tuple(names)
    assert measures.values is not None
    numpy.testing.assert_allclose(
        measures.values, [[0, 0, 0, 0, 20 / 5000, 20 / 5000], [0, 0, 0, 60 / 5000, 0, 0]], rtol=0, atol=1e-12
    )


@pytest.mark.logic
def test_short_clips_are_their_exact_extent_not_the_extent_and_a_tolerance(run: Run) -> None:
    """Three clips of two samples at 100 Hz are three intervals of two samples, and `clipped_fraction` is 6 of 5000.

    An event used to end at the sample that closed it, three after the clip, so each read as 5 samples at 100 Hz.
    """
    x = 0.05 * numpy.random.default_rng(3).standard_normal(5000)
    for first in (1000, 2000, 3000):
        x[first : first + 2] = 0.8
    out = run(qc, {"measures": ["clipped_fraction"]}, series=_audio(x, 100.0))
    assert _rows(out["clipping"]) == [(_ns(f, 100.0), _ns(f + 2, 100.0)) for f in (1000, 2000, 3000)]
    assert _columns(out["measures"])["ch0.clipped_fraction"] == [pytest.approx(6 / 5000)]


@pytest.mark.logic
def test_clipping_is_refused_off_audio_where_a_resting_gravity_axis_would_read_as_clipped(
    run: Run, refused: Refused
) -> None:
    """Quantised accelerometry at rest (600 s at 100 Hz, 3.9 mg step, 1 mg noise): `clipped_fraction` is refused.

    ClipDaT measures against zero, so the 1 g axis read 95 % clipped. Off audio the method is unmeasured: the call
    is refused with the reason, the `clipping` output is `Absent` (not measured for this type, never an empty set that
    reads as no clipping) and `out_of_range_fraction` stays the ceiling measure.
    """
    still = accelerometry(600.0, 100.0, noise_g=0.001, step_g=0.0039)
    data = series_helpers.samples_of(still)
    assert numpy.allclose(numpy.round(data / 0.0039) * 0.0039, data, atol=1e-6)
    error = refused(qc, {"measures": ["clipped_fraction"]}, series=still)
    assert isinstance(error, UnsupportedInput) and "audio" in str(error) and "accel" in str(error)
    out = run(qc, {"measures": ["out_of_range_fraction"]}, series=still)
    assert out["clipping"] == Absent(cause_class="content", cause="not-measured")
    assert _columns(out["measures"]) == {f"{a}.out_of_range_fraction": [0.0] for a in "xyz"}
    assert set(qc.QcParams().measures) == {qc.QcMeasure.OUT_OF_RANGE_FRACTION, qc.QcMeasure.AT_RANGE_FRACTION}


@pytest.mark.logic
def test_absent_clipping_is_a_cause_of_the_vocabulary_and_a_reader_of_it_propagates() -> None:
    """The cause is in the content vocabulary and pydra carries it as `content:not-measured`.

    `signal.spans` and `signal.summarize` take no absence, so the runtime completes them absent without running them.
    """
    absent = Absent(cause_class="content", cause="not-measured")
    assert absence.check_cause(absent) is absent
    assert absence.to_pydra(absent).cause == "content:not-measured"
    for name in ("signal.spans", "signal.summarize"):
        assert REGISTRY.spec(name).absent == {}
    with pytest.raises(absence.UnknownCause):
        absence.check_cause(Absent(cause_class="environment", cause="not-measured"))


@pytest.mark.logic
def test_a_clipping_that_was_not_measured_is_placed_apart_from_one_that_found_none(run: Run) -> None:
    """`signal.place` gives the same clipping rows for both, and names the span that was not measured, with the cause.

    With every clipping absent the placed result is that absence, not no clipping.
    """
    absent = Absent(cause_class="content", cause="not-measured")
    starts = numpy.array([0, 100], dtype=numpy.int64)
    label = numpy.array(["span"] * 2)
    spans = Intervals(start_ns=starts, end_ns=starts + 10, label=label, clock_id="recording", time_step_ns=1)
    clipped, clean = numpy.zeros(5000), 0.05 * numpy.random.default_rng(3).standard_normal(5000)
    clipped[1000:1020] = 0.8
    found, none = (
        run(qc, {"measures": ["clipped_fraction"]}, series=_audio(x, 100.0))["clipping"] for x in (clipped, clean)
    )
    assert len(found.start_ns) == 1 and len(none.start_ns) == 0
    unmeasured = run(place, {}, elements=[found, absent], spans=spans)
    measured = run(place, {}, elements=[found, none], spans=spans)
    assert _rows(unmeasured["placed"]) == _rows(measured["placed"]) and len(measured["absent"].start_ns) == 0
    assert _rows(unmeasured["absent"]) == [(100, 110)]
    assert unmeasured["absent"].label.tolist() == ["content:not-measured"]
    every = run(place, {}, elements=[absent, absent], spans=spans)
    assert every["placed"] == absent and _rows(every["absent"]) == [(0, 10), (100, 110)]


@pytest.mark.logic
def test_a_sensor_pinned_at_its_rail_reads_in_at_range_fraction_and_not_beyond_it(run: Run) -> None:
    """A saturated sensor reports exactly its rail: 30 samples at +8 g or -8 g in 6000 are 0.005 at the range.

    `out_of_range_fraction` counts only what is beyond a bound, so it stays 0; a sample just inside the rail is neither.
    """
    accel = accelerometry(60.0, 100.0)
    data = series_helpers.samples_of(accel).copy()
    data[0, 100:120] = 8.0
    data[0, 300:310] = -8.0
    data[0, 500] = 7.99
    group = RegularGroup(channels=accel.channels, sampling_rate=100.0, data=data)
    params = {"measures": ["out_of_range_fraction", "at_range_fraction"], "valid_range": [-8.0, 8.0]}
    got = _columns(run(qc, params, series=group)["measures"])
    assert got["x.at_range_fraction"] == [pytest.approx(0.005)] and got["x.out_of_range_fraction"] == [0.0]
    assert got["y.at_range_fraction"] == got["z.at_range_fraction"] == [0.0]
    wide = _columns(run(qc, {**params, "valid_range": None}, series=group)["measures"])
    assert wide["x.at_range_fraction"] == [0.0]


@pytest.mark.logic
@pytest.mark.parametrize("low_code", [-32767, -32768], ids=["symmetric", "asymmetric"])
def test_an_int16_file_clipped_hard_has_its_rails_at_range_whichever_the_negative_rail(run: Run, low_code: int) -> None:
    """A 220 Hz tone at 1.5 times full scale, stored as int16, reads the share of its samples on the rails.

    The positive rail decodes to 32767/32768, 3.1e-5 under 1.0, so half a float32 step at 1.0 misses it; the
    tolerance on `FS` is one int16 step. The negative rail is -32767/32768 or -1.0.
    """
    t = numpy.arange(16000) / RATE
    codes = numpy.clip(numpy.round(1.5 * numpy.sin(2 * numpy.pi * 220 * t) * 32768), low_code, 32767)
    audio = _audio(codes / 32768)
    on_rail = float(numpy.mean((codes == 32767) | (codes == low_code)))
    got = _columns(run(qc, {"measures": ["at_range_fraction"]}, series=audio)["measures"])["ch0.at_range_fraction"]
    assert got == [pytest.approx(on_rail)] and 0.5375 == pytest.approx(on_rail, abs=1e-3)


@pytest.mark.logic
def test_a_rail_that_float32_cannot_hold_is_still_found_to_half_a_step(run: Run) -> None:
    """A rail of 8 g in m/s^2 is not a float32: samples pinned at its float32 sit just under the float64 bound.

    They are at the range to half a float32 step, which a comparison with the bound itself would miss.
    """
    rail = float(numpy.float32(8 * 9.80665))
    bound = rail + 2e-6
    assert rail < bound
    data = numpy.zeros((1, 1000), dtype=numpy.float32)
    data[0, :10] = rail
    channels = (ChannelInfo(name="x", type="accel", units="m/s^2"),)
    group = RegularGroup(channels=channels, sampling_rate=100.0, data=data)
    params = {"measures": ["at_range_fraction"], "valid_range": [-bound, bound]}
    assert _columns(run(qc, params, series=group)["measures"])["x.at_range_fraction"] == [pytest.approx(0.01)]


@pytest.mark.logic
def test_float64_samples_are_measured_as_they_are(run: Run) -> None:
    """A float64 sample a hair beyond the bound is beyond it; cast to float32 it would sit on the rail."""
    data = numpy.zeros((1, 1000), dtype=numpy.float64)
    data[0, :10] = 8.0 + 1e-9
    channels = (ChannelInfo(name="x", type="accel", units="g"),)
    group = RegularGroup(channels=channels, sampling_rate=100.0, data=data)
    assert series_helpers.samples_of(group).dtype == numpy.float64
    params = {"measures": ["out_of_range_fraction"], "valid_range": [-8.0, 8.0]}
    assert _columns(run(qc, params, series=group)["measures"])["x.out_of_range_fraction"] == [pytest.approx(0.01)]


@pytest.mark.logic
def test_a_sensors_own_range_and_minimum_runs_replace_the_types(run: Run) -> None:
    """A 8 g sensor: 12 g readings are out of its range and not the type's 16 g one; a longer minimum drops a run."""
    accel = accelerometry(10.0, 100.0)
    data = series_helpers.samples_of(accel).copy()
    data[0, 100:110] = 12.0
    data[1, 300:330] = 0.0
    group = RegularGroup(channels=accel.channels, sampling_rate=100.0, data=data)
    packaged = run(qc, {"measures": ["out_of_range_fraction"]}, series=group)
    assert _columns(packaged["measures"])["x.out_of_range_fraction"] == [0.0]
    own = run(qc, {"measures": ["out_of_range_fraction"], "valid_range": [-8.0, 8.0]}, series=group)
    assert _columns(own["measures"])["x.out_of_range_fraction"] == [pytest.approx(0.01)]
    assert _rows(packaged["gaps"]) == []
    longer = run(qc, {"gap_min_s": 0.4}, series=group)
    assert _rows(longer["gaps"]) == []
    shorter = run(qc, {"gap_min_s": 0.3}, series=group)
    assert _rows(shorter["gaps"]) == [(_ns(300, 100.0), _ns(330, 100.0))]
    for bad in (
        {"valid_range": [8.0, -8.0]},
        {"valid_range": [1.0, 1.0]},
        {"valid_range": [-1.0, float("inf")]},
        {"gap_min_s": 0},
        {"flatline_min_s": -1.0},
    ):
        with pytest.raises(ValidationError):
            qc.QcParams.model_validate(bad)


@pytest.mark.logic
@settings(max_examples=40)
@given(seed=st.integers(0, 50), window=st.integers(1, 9), block=st.integers(1, 40))
def test_discontinuities_do_not_depend_on_the_size_of_the_blocks_they_are_found_in(
    seed: int, window: int, block: int
) -> None:
    """Steps are found over blocks with a halo of one window, so a step at a block's edge reads the same either side."""
    x = numpy.random.default_rng(seed).standard_normal(200) * 0.01
    for at in (37, 80, 120, 160):
        x[at:] += 0.5
    whole = qc.discontinuities(x, window, 10.0, block=10**6)
    assert qc.discontinuities(x, window, 10.0, block=block).tolist() == whole.tolist()
    assert len(whole) >= 4


@pytest.mark.logic
def test_a_channel_type_without_bounds_is_refused_with_the_types_that_have_them(refused: Refused) -> None:
    """Bounds are per channel type in `data/qc.yaml`; none is made up for another."""
    group = RegularGroup(
        channels=(ChannelInfo(name="e", type="ecg", units="mV"),),
        sampling_rate=100.0,
        data=numpy.zeros((1, 1000), dtype=numpy.float32),
    )
    error = refused(qc, {}, series=group)
    assert isinstance(error, UnsupportedInput) and "audio" in str(error) and "accel" in str(error)


@pytest.mark.logic
def test_the_series_is_read_once_whatever_the_windows_and_channels() -> None:
    """Eight windows of a three-channel series are one read."""
    reads: list[int] = []

    class Counted(Accelerometry):
        def read(self, start_ns: int | None = None, end_ns: int | None = None, reader: Any = None) -> Any:  # noqa: ANN401
            reads.append(1)
            return super().read(start_ns, end_ns, reader=reader)

    inner = accelerometry(8.0, 100.0)
    counted = Counted.model_validate(inner.model_dump())
    qc._work({"series": counted}, qc.QcParams(measures=["snr_db"], window_s=1.0))  # noqa: SLF001
    assert len(reads) == 1


def _member(name: str) -> Any:  # noqa: ANN401
    (member,) = [m for g in load_inventory(MEMBERS).groups for m in g.members if m.name == name]
    return member


def _clip_signal(key: str) -> numpy.ndarray:
    """The signals the 1.x clipping golden was taken on."""
    t = numpy.arange(16000) / RATE
    if key == "held":
        return numpy.clip(0.9 * numpy.sin(2 * numpy.pi * 40 * t[:3200]), -0.6, 0.6)
    if key == "lone_full_scale":
        y = 0.5 * numpy.sin(2 * numpy.pi * 300 * t)
        y[2000] = 1.0
        return y
    if key == "one_sided":
        z = numpy.zeros(16000)
        z[4000:4040] = 0.7
        return z
    return 0.8 * numpy.sin(2 * numpy.pi * 440 * t)


@pytest.mark.logic
@pytest.mark.parametrize("key", ["held", "lone_full_scale", "one_sided", "unclipped"])
def test_member_detect_clip_events_parity(run: Run, key: str) -> None:
    """ClipDaT's events: 1.x's start, and its end trimmed to the last sample within the near threshold (a 1.x fix)."""
    member = _member("detect_clip_events")
    assert (member.task, member.status) == ("signal.qc", "ported")
    events = GOLDEN["clipping"]["cases"][key]
    out = run(qc, {"measures": ["clipped_fraction"]}, series=_audio(_clip_signal(key)))["clipping"]
    x = _audio(_clip_signal(key)).read(reader=READER)[0].astype(numpy.float64)

    def last_within(end: int, polarity: str) -> int:
        edge = 0.995 * (x.max() if polarity == "positive" else x.min())
        while not (x[end] >= edge if polarity == "positive" else x[end] <= edge):
            end -= 1
        return end

    assert _rows(out) == [(_ns(a), _ns(last_within(b, p) + 1)) for a, b, p in events]
    sign = {"positive": 1.0, "negative": -1.0}
    expected = [sign[p] for _, _, p in events]
    assert (out.values[:, 0].tolist() if out.values is not None else []) == expected


def _disrupted() -> numpy.ndarray:
    t = numpy.arange(16000) / RATE
    d = 0.01 * numpy.sin(2 * numpy.pi * 200 * t) + 0.002 * numpy.sin(2 * numpy.pi * 1300 * t)
    d[3000:3400] = 0.0
    d[3600:3605] = 0.0
    d[8000:] += 0.5
    d[12000:12010] = 1.0
    return d


@pytest.mark.logic
def test_member_disruption_extents_and_detect_disruptions_parity(run: Run) -> None:
    """1.x's dropouts, jumps and clipped run are the gaps, discontinuities and clipping events of the same signal.

    Not carried: `dc_offset` and `zero_crossing_rate`, plain readings of a span, and absolute-headroom clip runs, which
    ClipDaT's relative extreme replaces (here the two agree: the 1.0 run is the file's extreme).
    """
    for name in ("detect_disruptions", "disruption_extents"):
        assert _member(name).status == "ported"
    golden = GOLDEN["disruptions"]
    out = run(qc, {}, series=_audio(_disrupted()))
    assert [(s / NS, e / NS) for s, e in _rows(out["gaps"])] == [tuple(d) for d in golden["dropouts"]]
    assert len(out["gaps"].start_ns) == golden["found"]["dropout_runs"]
    assert sum(e - s for s, e in _rows(out["gaps"])) / NS == pytest.approx(golden["found"]["dropout_s"])
    assert [e / NS for _, e in _rows(out["discontinuities"])] == golden["jumps"]
    assert len(out["discontinuities"].start_ns) == golden["found"]["discontinuities"]
    assert len(out["clipping"].start_ns) == golden["found"]["clipped_runs"]
    [(start, end)] = _rows(out["clipping"])
    assert start == _ns(12000) and end == _ns(12010)
    assert (end - start) / NS == pytest.approx(golden["found"]["clipped_s"])


@pytest.mark.logic
def test_defaults_declared_per_member() -> None:
    """The audio table holds the 1.x settings, each ported member is a value of the task, and Phase 5's stay open."""
    table = qc.SETTINGS["audio"]
    assert table["clip"] == {"near_threshold": 0.995, "leniency_samples": 3, "minimum_extreme": 0.0001}
    assert "clip" not in qc.SETTINGS["accel"]
    assert (table["gap_min_s"], table["discontinuity_local_factor"], table["discontinuity_window_s"]) == (
        0.01,
        10.0,
        0.02,
    )
    for name in ("detect_clip_events", "detect_disruptions", "disruption_extents"):
        member = _member(name)
        qc.QcParams.model_validate({k: v for k, v in member.params.items() if v is not None})
        assert member.former_defaults == {}
    assert _member("level_clipped_fraction").status == "not migrated"
    assert all(
        _member(n).owner == "Phase 5" for n in ("qc_proportion_silent", "qc_spectral_gating_snr", "qc_crest_factor")
    )
    defaults = qc.QcParams()
    assert (defaults.window_s, defaults.line_hz) == (None, None)


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("signal.qc::", "signal.qc/numpy::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()
