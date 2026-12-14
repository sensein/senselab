"""`signal.spectrum`: band power, roll-off, entropy, dominant frequency and continuity per window, against 1.x."""

import base64
import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from senselab.signal.tasks import series as series_helpers
from senselab.signal.tasks import spectrum as spec
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio, ChannelInfo, RegularGroup
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.consolidation import load_inventory
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.signal_samples import Refused, Run
from senselab_core.testing.synth import accelerometry
from senselab_worker.faults import ContentFault, UnsupportedInput

LOCK_RECORDS = packaged_lock_records("senselab")
HERE = Path(__file__).resolve().parent
MEMBERS = HERE.parent / "consolidation" / "members.yaml"
GOLDEN = json.loads((HERE / "data" / "spectrum_1x.json").read_text())
NS = 1_000_000_000
RATE = 16000.0
GAMMATONE_BA_DB = 0.01
"""The bound on 2.x's gammatone level against 1.x's, which filters in `ba` form (`lfilter`) where 2.x uses sections.

Measured on the 40 channels of the golden signal: the largest difference of a channel's mean level is 0.0061 dB, at
the channels of smallest pole radius (0.991 at 80 Hz), where the `ba` form loses precision. The bound is 0.01 dB, 1.6
times that. It bounds 1.x's error, not 2.x's: across hosts 2.x is held to the type's own `value` rule below."""
HOST = json.loads((HERE / "data" / "spectrum_host.json").read_text())
VALUE_RTOL, VALUE_ATOL = 1e-6, 1e-9
"""The `value` threshold of `run/default@1.yaml`, which `intervals@3` compares its values by."""
SLOW = settings(max_examples=25, deadline=None)


def _golden(key: str) -> numpy.ndarray:
    return numpy.frombuffer(base64.b64decode(GOLDEN[key]), dtype="<f8")


def _speech() -> numpy.ndarray:
    """The signal the 1.x golden was taken on: a 440 Hz tone with noise, 1.5 s at 16 kHz."""
    t = numpy.arange(int(1.5 * RATE)) / RATE
    rng = numpy.random.default_rng(3)
    return (0.3 * numpy.sin(2 * numpy.pi * 440 * t) + 0.05 * rng.standard_normal(t.size)).astype(numpy.float32)


def _shifting() -> numpy.ndarray:
    """The signal the 1.x continuity golden was taken on: 0.5 s at 300 Hz, then 0.5 s at 2500 Hz."""
    t = numpy.arange(8000) / RATE
    return numpy.concatenate(
        [0.4 * numpy.sin(2 * numpy.pi * 300 * t), 0.4 * numpy.sin(2 * numpy.pi * 2500 * t)]
    ).astype(numpy.float32)


def _audio(x: numpy.ndarray, rate: float = RATE) -> Audio:
    return Audio.from_array(numpy.asarray(x, dtype=numpy.float32).reshape(-1, x.shape[-1]), rate)


def _spans(series: Any, *intervals: tuple[int, int]) -> Intervals:  # noqa: ANN401
    return Intervals(
        start_ns=numpy.array([s for s, _ in intervals], dtype=numpy.int64),
        end_ns=numpy.array([e for _, e in intervals], dtype=numpy.int64),
        label=numpy.arange(len(intervals), dtype=numpy.int64),
        clock_id=series.anchor.clock_id,
        time_step_ns=series_helpers.step_ns(series.sampling_rate),
    )


def _whole(series: Any) -> Intervals:  # noqa: ANN401
    return _spans(series, (0, math.floor(series.frames * NS / series.sampling_rate)))


def _measure(run: Run, series: Any, spans: Intervals | None = None, **params: Any) -> Intervals:  # noqa: ANN401
    """Return the one `Intervals` of the windows, its value columns the measures, from one call of the task."""
    spans = _whole(series) if spans is None else spans
    out = run(spec, params, series=series, spans=spans)["measures"]
    assert isinstance(out, Intervals) and out.values is not None and out.clock_id == spans.clock_id
    numpy.testing.assert_array_equal(out.start_ns, spans.start_ns)
    numpy.testing.assert_array_equal(out.end_ns, spans.end_ns)
    assert out.time_step_ns == spans.time_step_ns and out.values.shape == (len(spans.start_ns), len(out.value_names))
    return out


def _columns(run: Run, series: Any, spans: Intervals | None = None, **params: Any) -> dict[str, numpy.ndarray]:  # noqa: ANN401
    """Return each value column by name, its value per window."""
    out = _measure(run, series, spans, **params)
    assert out.values is not None
    return {n: out.values[:, i] for i, n in enumerate(out.value_names)}


def _cos_tone(freq_hz: float, amplitude: float, rate: float, seconds: float) -> numpy.ndarray:
    return amplitude * numpy.cos(2 * numpy.pi * freq_hz * numpy.arange(round(seconds * rate)) / rate)


@pytest.mark.logic
def test_a_tone_on_a_bin_has_the_band_power_the_hann_window_gives_it(run: Run) -> None:
    """A tone on one bin has the band power the Hann window gives it.

    A cosine of amplitude A on a bin of an N-point periodic Hann transform has |X|^2 = (A N / 4)^2 in that bin: here
    (0.5 * 320 / 4)^2 = 1600. As a one-sided density, divided by rate * sum(w^2) = 16000 * 120 / 2, that is
    1.667e-3 units^2/Hz, -27.8 dB, which a band holding no other bin reads; far bins read less.
    """
    audio = _audio(_cos_tone(1000.0, 0.5, RATE, 1.0))
    out = _columns(run, audio, bands={"tone": [975.0, 1025.0], "far": [4975.0, 5025.0]})
    assert out["ch0.band_power.tone"][0] == pytest.approx(10 * math.log10(1600.0 * 2 / (RATE * 120.0)), abs=0.5)
    assert out["ch0.band_power.far"][0] < out["ch0.band_power.tone"][0] - 60


@pytest.mark.logic
def test_dominant_frequency_rolloff_and_entropy_of_a_tone(run: Run) -> None:
    """A 1 kHz tone is dominant at 1 kHz, rolls off within its main lobe and is far from spread: low entropy."""
    audio = _audio(_cos_tone(1000.0, 0.5, RATE, 1.0))
    out = _columns(run, audio, measures=["dominant_hz", "rolloff_hz", "spectral_entropy"])
    assert out["ch0.dominant_hz"][0] == 1000.0
    assert 1000.0 <= out["ch0.rolloff_hz"][0] <= 1100.0
    assert out["ch0.spectral_entropy"][0] < 0.2
    noise = _audio(numpy.random.default_rng(1).standard_normal(16000) * 0.1)
    assert _columns(run, noise, measures=["spectral_entropy"])["ch0.spectral_entropy"][0] > 0.9


@pytest.mark.logic
def test_spectrum_runs_unchanged_on_audio_and_accelerometry(run: Run) -> None:
    """One task object measures audio and accelerometry, each by the band table of its own channel type.

    A planted 1 kHz tone is the audio's loudest band, a planted 5 Hz tremor the accelerometry's.
    """
    audio = _columns(run, _audio(_cos_tone(1000.0, 0.5, RATE, 2.0)), measures=["band_power"])
    assert max(audio, key=lambda k: audio[k][0]) == "ch0.band_power.mid"
    accel = accelerometry(20.0, 100.0, tone_hz=5.0)
    out = _columns(run, accel, measures=["band_power", "dominant_hz"])
    assert out["x.dominant_hz"][0] == 5.0
    assert out["x.band_power.tremor"][0] > out["x.band_power.locomotion"][0] + 15
    expected = 10 * math.log10((25.0 + 2 * 6.25) / 16 * 2 / (100.0 * 75.0))
    assert out["x.band_power.tremor"][0] == pytest.approx(expected, abs=1.5)
    assert set(out) == {
        f"{axis}.{m}" for axis in "xyz" for m in ("band_power.locomotion", "band_power.tremor", "dominant_hz")
    }


@pytest.mark.logic
def test_gravity_is_not_a_frequency_of_the_accelerometer(run: Run) -> None:
    """Gravity does not set the roll-off of the vertical axis.

    The constant 1 g would put it at about 1 Hz; the frame mean is removed first, so the noisy z axis rolls off with
    the noisy y axis, near the top of the 50 Hz band.
    """
    out = _columns(run, accelerometry(20.0, 100.0, seed=1), measures=["rolloff_hz"])
    assert out["z.rolloff_hz"][0] > 40.0 and out["y.rolloff_hz"][0] > 40.0


@pytest.mark.logic
def test_value_columns_have_their_units_and_the_windows_labels(run: Run) -> None:
    """Band power is in dB, frequencies in Hz, entropy and continuity unitless; the windows' labels are kept."""
    audio = _audio(_cos_tone(1000.0, 0.5, RATE, 2.0))
    out = _measure(
        run,
        audio,
        _spans(audio, (0, NS), (NS, 2 * NS)),
        measures=["rolloff_hz", "spectral_entropy", "continuity", "dominant_hz", "band_power"],
    )
    units = dict(zip(out.value_names, out.value_units, strict=True))
    assert units["ch0.rolloff_hz"] == "Hz" and units["ch0.dominant_hz"] == "Hz" and units["ch0.band_power.mid"] == "dB"
    assert units["ch0.spectral_entropy"] == units["ch0.continuity"] == "1"
    assert out.label.tolist() == [0, 1]


@pytest.mark.logic
def test_each_window_is_measured_alone_and_in_order(run: Run) -> None:
    """A series of two tones, measured over two windows, reads each window's own tone; windows may overlap."""
    audio = _audio(numpy.concatenate([_cos_tone(500.0, 0.5, RATE, 1.0), _cos_tone(3000.0, 0.5, RATE, 1.0)]))
    spans = _spans(audio, (0, NS), (NS, 2 * NS), (500_000_000, 1_500_000_000))
    dominant = _columns(run, audio, spans, measures=["dominant_hz"])["ch0.dominant_hz"]
    assert dominant[:2].tolist() == [500.0, 3000.0] and dominant[2] in (500.0, 3000.0)


@pytest.mark.logic
def test_a_silent_window_reads_the_floor_and_zero_never_nan(run: Run) -> None:
    """No energy: the band reads `FLOOR_DBFS` and roll-off, dominant frequency and entropy read 0, all finite."""
    out = _columns(
        run, _audio(numpy.zeros(16000)), measures=["band_power", "rolloff_hz", "dominant_hz", "spectral_entropy"]
    )
    assert all(numpy.all(numpy.isfinite(v)) for v in out.values())
    assert out["ch0.band_power.mid"][0] == spec.FLOOR_DBFS
    assert [out[f"ch0.{m}"][0] for m in ("rolloff_hz", "dominant_hz", "spectral_entropy")] == [0.0, 0.0, 0.0]


@pytest.mark.logic
@SLOW
@given(seed=st.integers(0, 2**16), silent=st.floats(0.0, 1.0))
def test_every_measure_is_finite_and_in_range_for_sound_followed_by_silence(seed: int, silent: float) -> None:
    """Sound then zeros: entropy and continuity lie in `[0, 1]`, and no measure is NaN or infinite."""
    x = numpy.zeros(4000)
    n = round(4000 * (1 - silent))
    x[:n] = numpy.random.default_rng(seed).standard_normal(n) * 0.5
    power = spec.mean_power(x, 320, 80, False)
    assert 0.0 <= spec.spectral_entropy(power) <= 1.0
    assert 0.0 <= spec.rolloff_hz(power, 50.0, 0.95) <= 8000.0 and 0.0 <= spec.dominant_hz(power, 50.0) <= 8000.0
    continuity = spec.frame_continuity(x, 320, 80, False)
    assert numpy.all((continuity >= 0) & (continuity <= 1))


@pytest.mark.logic
def test_ltas_bands_are_log_spaced_from_the_low_edge_to_nyquist(run: Run) -> None:
    """`ltas` is 24 log-spaced bands of the channel type's table from 50 Hz to Nyquist (8 kHz); `bands` is refused."""
    out = _measure(run, _audio(_cos_tone(1000.0, 0.5, RATE, 1.0)), representation="ltas")
    names = out.value_names
    assert len(names) == 24 and names[0] == "ch0.band_power.ltas0" and names[-1] == "ch0.band_power.ltas23"
    assert set(out.value_units) == {"dB"}
    edges = spec.ltas_bands("audio", RATE)
    assert edges["ltas0"][0] == 50.0 and edges["ltas23"][1] == 8000.0
    ratios = [hi / lo for lo, hi in edges.values()]
    numpy.testing.assert_allclose(ratios, ratios[0])
    with pytest.raises(ValidationError, match="bands"):
        spec.SpectrumParams(representation="ltas", bands={"x": (1.0, 2.0)})


@pytest.mark.logic
def test_a_channel_type_without_a_table_is_refused_with_the_types_that_have_one(refused: Refused) -> None:
    """Frame length, hop and bands are the channel type's, in `data/spectrum.yaml`; none is made up for another."""
    group = RegularGroup(
        channels=(ChannelInfo(name="e", type="ecg", units="mV"),),
        sampling_rate=100.0,
        data=numpy.zeros((1, 1000), dtype=numpy.float32),
    )
    spans = Intervals(
        start_ns=[0], end_ns=[NS], label=[0], clock_id="elsewhere", time_step_ns=series_helpers.step_ns(100.0)
    )
    error = refused(spec, {"bands": {"b": [1.0, 5.0]}}, series=group, spans=spans)
    assert isinstance(error, UnsupportedInput) and "audio" in str(error) and "accel" in str(error)


@pytest.mark.logic
def test_a_window_shorter_than_the_transform_is_one_transform_of_its_own_length(run: Run, refused: Refused) -> None:
    """A window shorter than the transform is one transform of its own length; one sample is refused.

    A 10 ms window holds 160 samples, under the 320 of the 20 ms transform: it is one 160-point transform, bins
    100 Hz apart, so a 1 kHz tone is still dominant at 1 kHz. One sample has no spectrum.
    """
    audio = _audio(_cos_tone(1000.0, 0.5, RATE, 1.0))
    out = _columns(run, audio, _spans(audio, (0, 10_000_000)), measures=["dominant_hz"])
    assert out["ch0.dominant_hz"][0] == 1000.0
    one = _spans(audio, (0, 62_500))
    error = refused(spec, {}, series=audio, spans=one)
    assert isinstance(error, ContentFault) and "1 sample" in str(error)


@pytest.mark.logic
def test_windows_outside_the_series_or_on_another_clock_are_refused(refused: Refused) -> None:
    """A window past the series' end, or on a clock that is not the series', is a content fault."""
    audio = _audio(_cos_tone(1000.0, 0.5, RATE, 1.0))
    assert isinstance(refused(spec, {}, series=audio, spans=_spans(audio, (0, 2 * NS))), ContentFault)
    other = _spans(audio, (0, NS)).model_copy(update={"clock_id": "elsewhere"})
    assert isinstance(refused(spec, {}, series=audio, spans=other), ContentFault)


@pytest.mark.logic
def test_params_refuse_what_the_representation_cannot_measure() -> None:
    """The gammatone bank has no roll-off, entropy or named bands; measures repeat or are empty; bands are ascending."""
    bad_params: list[dict[str, Any]] = [
        {"representation": "gammatone", "measures": ["rolloff_hz"]},
        {"representation": "gammatone", "bands": {"a": [1.0, 2.0]}},
        {"measures": []},
        {"measures": ["band_power", "band_power"]},
        {"bands": {"a": [5.0, 5.0]}},
        {"bands": {"a": [-1.0, 5.0]}},
        {"bands": {}},
    ]
    for bad in bad_params:
        with pytest.raises(ValidationError):
            spec.SpectrumParams(**bad)


@pytest.mark.logic
def test_gammatone_is_for_audio_and_refuses_accelerometry(refused: Refused) -> None:
    """The auditory filterbank is the audio table's: a channel type without one is refused, not given audio's."""
    accel = accelerometry(10.0, 100.0)
    error = refused(spec, {"representation": "gammatone"}, series=accel, spans=_whole(accel))
    assert isinstance(error, UnsupportedInput) and "gammatone" in str(error)


def _member(name: str) -> Any:  # noqa: ANN401
    (member,) = [m for g in load_inventory(MEMBERS).groups for m in g.members if m.name == name]
    return member


def _golden_series() -> Audio:
    return _audio(_speech())


@pytest.mark.logic
def test_member_bin_power_parity(run: Run) -> None:
    """C-3's `bin_power` is the power of one bin: a band that holds only that bin, as a density in dB, for each bin.

    1.x gave the raw power; 2.x divides it by `rate * sum(w^2)` (`3 N / 8` for the periodic Hann window) and doubles
    every bin but DC and Nyquist.
    """
    member = _member("bin_power")
    assert (member.task, member.status) == ("signal.spectrum", "ported")
    bin_hz = GOLDEN["bin_hz"]
    power = _golden("bin_power")
    last = power.size - 1
    bands = {f"b{k}": [max(0.0, (k - 0.5) * bin_hz), (k + 0.5) * bin_hz] for k in range(last)}
    out = _columns(run, _golden_series(), bands=bands)
    got = numpy.array([out[f"ch0.band_power.b{k}"][0] for k in range(last)])
    numpy.testing.assert_allclose(got, 10 * numpy.log10(_density_1x(power))[:last], rtol=0, atol=1e-3)


@pytest.mark.logic
def test_member_rolloff_hz_parity(run: Run) -> None:
    """C-3's `rolloff_hz` at the 0.95 quantile of `data/spectrum.yaml`'s audio table is `measures=[rolloff_hz]`."""
    member = _member("rolloff_hz")
    assert (member.task, member.status) == ("signal.spectrum", "ported")
    out = _columns(run, _golden_series(), measures=["rolloff_hz"])
    assert out["ch0.rolloff_hz"][0] == GOLDEN["rolloff_hz"]


def _density_1x(power: numpy.ndarray) -> numpy.ndarray:
    """Return 1.x's raw bin power as a one-sided density at the golden's rate and transform length."""
    scale = numpy.full(power.size, 2.0 / (GOLDEN["rate"] * 3 * GOLDEN["n_fft"] / 8))
    scale[[0, -1]] /= 2.0
    return numpy.asarray(power * scale)


def _levels_1x(power: numpy.ndarray, edges: numpy.ndarray, scaled: bool = True) -> numpy.ndarray:
    """Return 1.x's mean power per band of `edges` in dB, a density if `scaled`; an empty band reads the floor."""
    values = _density_1x(power) if scaled else power
    freq = numpy.arange(power.size) * GOLDEN["bin_hz"]
    inside = [(freq >= lo) & (freq < hi) for lo, hi in zip(edges[:-1], edges[1:], strict=True)]
    return numpy.array([10 * numpy.log10(values[i].mean()) if i.any() else spec.FLOOR_DBFS for i in inside])


def _reproduces_1x_golden(golden_levels: numpy.ndarray) -> None:
    """The unscaled `_levels_1x` of the golden's bin power is the member's own 1.x golden, `-inf` for an empty band."""
    raw = _levels_1x(_golden("bin_power"), _golden("ltas_edges"), scaled=False)
    empty = numpy.isneginf(golden_levels)
    assert numpy.all(raw[empty] == spec.FLOOR_DBFS)
    numpy.testing.assert_allclose(raw[~empty], golden_levels[~empty], rtol=0, atol=1e-3)


def _ltas_levels(out: dict[str, numpy.ndarray]) -> numpy.ndarray:
    return numpy.array([out[f"ch0.band_power.ltas{k}"][0] for k in range(24)])


def _matches_1x_levels(got: numpy.ndarray, golden: numpy.ndarray) -> None:
    numpy.testing.assert_allclose(got, golden, rtol=0, atol=1e-3)


@pytest.mark.logic
def test_member_long_term_average_spectrum_parity(run: Run) -> None:
    """C-3's `long_term_average_spectrum` is `ltas` band power; 1.x's `-inf` for an empty band is `FLOOR_DBFS`."""
    member = _member("long_term_average_spectrum")
    assert (member.task, member.status) == ("signal.spectrum", "ported")
    out = _columns(run, _golden_series(), representation="ltas")
    _reproduces_1x_golden(_golden("ltas_level_db"))
    _matches_1x_levels(_ltas_levels(out), _levels_1x(_golden("bin_power"), _golden("ltas_edges")))
    edges = spec.ltas_bands("audio", RATE)
    numpy.testing.assert_allclose([lo for lo, _ in edges.values()], _golden("ltas_edges")[:-1])


@pytest.mark.logic
def test_member_band_profile_parity(run: Run) -> None:
    """C-3's `band_profile` is the `ltas` levels and the roll-off from one task call."""
    member = _member("band_profile")
    assert (member.task, member.status) == ("signal.spectrum", "ported")
    out = _columns(run, _golden_series(), representation="ltas", measures=["band_power", "rolloff_hz"])
    _reproduces_1x_golden(_golden("profile_level_db"))
    _matches_1x_levels(_ltas_levels(out), _levels_1x(_golden("bin_power"), _golden("ltas_edges")))
    assert out["ch0.rolloff_hz"][0] == GOLDEN["profile_rolloff_hz"]


@pytest.mark.logic
def test_member_gammatone_filterbank_parity(run: Run) -> None:
    """C-3's `gammatone_filterbank` is the `gammatone` band power, the frame levels averaged over the window.

    The window here is all of the 0.5 s. 1.x added 1e-10 before the log and 2.x floors, so only levels above -100 dB
    are compared.
    """
    member = _member("gammatone_filterbank")
    assert (member.task, member.status) == ("signal.spectrum", "ported")
    series = _audio(_speech()[:8000])
    out = _columns(run, series, representation="gammatone")
    centres = _golden("gammatone_centres")
    frames = _golden("gammatone_energy_db").reshape(GOLDEN["gammatone_shape"])
    assert len(out) == centres.size == 40
    for k, centre in enumerate(centres):
        (name,) = [n for n in out if n.endswith(f".{centre:.1f}Hz")]
        mean = frames[k].mean()
        if frames[k].min() > -100:
            assert out[name][0] == pytest.approx(mean, abs=GAMMATONE_BA_DB)


@pytest.mark.logic
def test_gammatone_levels_agree_across_hosts_within_the_value_rule(run: Run) -> None:
    """The mean gammatone levels taken on macOS are the levels of any host, by `intervals@3`'s `value` rule.

    `HOST["gammatone_mean_db"]` was taken on macOS; CI runs this on Linux, the second platform.
    """
    out = _columns(run, _audio(_speech()[:8000]), representation="gammatone")
    mine = numpy.array([v[0] for v in out.values()])
    taken = numpy.frombuffer(base64.b64decode(HOST["gammatone_mean_db"]), dtype="<f8")
    difference = numpy.abs(mine - taken)
    assert numpy.all(difference <= VALUE_ATOL + VALUE_RTOL * numpy.abs(taken)), difference.max()


@pytest.mark.logic
@pytest.mark.parametrize("rate", [16000.0, 8000.0, 3000.0])
def test_band_power_of_white_noise_is_its_density_whatever_the_window_and_the_rate(run: Run, rate: float) -> None:
    """White noise of one-sided density N0 reads `10 log10 N0` over windows of 2, 1 and 0.5 s and at 16, 8 and 3 kHz.

    The noise has variance `N0 * rate / 2`. Each reading is a mean over the band's bins and the window's frames; a
    periodogram bin has relative variance 1, and Hann frames at 75 % overlap carry about half the independent
    averages of their count, so the reading has `K = bins * frames / 2` averages and a spread of `4.34 / sqrt(K)` dB.
    The bound is four of those, from the window's own transform and hop.
    """
    n0 = 1e-4
    noise = numpy.random.default_rng(5).standard_normal(round(2 * rate)) * math.sqrt(n0 * rate / 2)
    audio = _audio(noise, rate)
    spans = _spans(audio, (0, 2 * NS), (0, NS), (0, NS // 2))
    out = _columns(run, audio, spans, bands={"flat": [100.0, 1000.0]})["ch0.band_power.flat"]
    for reading, seconds in zip(out, (2.0, 1.0, 0.5), strict=True):
        n_fft = round(0.02 * rate)
        hop = round(0.005 * rate)
        bins = len([f for f in numpy.arange(n_fft // 2 + 1) * rate / n_fft if 100.0 <= f < 1000.0])
        frames = 1 + round(seconds * rate) // hop
        bound = 4 * 4.343 / math.sqrt(bins * frames / 2)
        assert abs(reading - 10 * math.log10(n0)) < bound, (rate, seconds, reading, bound)


@pytest.mark.logic
@pytest.mark.parametrize(
    ("make", "params", "named"),
    [
        (lambda: _audio(numpy.zeros(8000), 8000.0), {}, ("high", "8000.0")),
        (lambda: _audio(numpy.zeros(3000), 3000.0), {}, ("high", "3000.0")),
        (lambda: _audio(numpy.zeros(16000)), {"bands": {"ultra": [9000.0, 12000.0]}}, ("ultra", "16000.0")),
        (lambda: accelerometry(10.0, 20.0), {}, ("tremor", "20.0")),
    ],
    ids=["audio-8k", "audio-3k", "user-band-at-16k", "accelerometry-20hz"],
)
def test_a_band_reaching_past_nyquist_is_refused_naming_the_band_and_the_rate(
    refused: Refused,
    make: Callable[[], Any],
    params: dict[str, Any],
    named: tuple[str, str],  # noqa: ANN401
) -> None:
    """A packaged or given band whose top edge is above Nyquist is no measurement of that band: it is refused."""
    series = make()
    error = refused(spec, params, series=series, spans=_whole(series))
    assert isinstance(error, UnsupportedInput) and all(word in str(error) for word in named)


@pytest.mark.logic
def test_a_band_ending_at_nyquist_is_measured(run: Run) -> None:
    """The packaged audio bands end at 8 kHz, which is Nyquist at 16 kHz: they fit and are measured."""
    out = _columns(run, _audio(_cos_tone(1000.0, 0.5, RATE, 1.0)), measures=["band_power"])
    assert set(out) == {"ch0.band_power.low", "ch0.band_power.mid", "ch0.band_power.high"}


@pytest.mark.logic
def test_each_value_column_holds_its_own_measure_for_each_window_whatever_the_order_of_measures(run: Run) -> None:
    """Two tones, two windows, two measures given unsorted: each named column reads its measure of each window.

    A column under another measure's name, or the windows and columns transposed, fails here.
    """
    audio = _audio(numpy.concatenate([_cos_tone(500.0, 0.5, RATE, 1.0), _cos_tone(3000.0, 0.5, RATE, 1.0)]))
    out = _measure(run, audio, _spans(audio, (0, NS), (NS, 2 * NS)), measures=["rolloff_hz", "dominant_hz"])
    assert out.value_names == ("ch0.rolloff_hz", "ch0.dominant_hz") and out.value_units == ("Hz", "Hz")
    assert out.values is not None and out.values.shape == (2, 2)
    assert out.values[:, 1].tolist() == [500.0, 3000.0]
    assert 500.0 <= out.values[0, 0] <= 600.0 and 3000.0 <= out.values[1, 0] <= 3100.0


class _Counting:
    """A series that counts the reads made of it."""

    def __init__(self, inner: Any) -> None:  # noqa: ANN401
        self.inner, self.reads = inner, 0
        self.channels, self.sampling_rate, self.frames = inner.channels, inner.sampling_rate, inner.frames

    def read(self, start_ns: int | None = None, end_ns: int | None = None, reader: Any = None) -> numpy.ndarray:  # noqa: ANN401
        """Return the inner series' samples and count the read."""
        self.reads += 1
        return numpy.asarray(self.inner.read(start_ns, end_ns, reader=reader))


@pytest.mark.logic
def test_each_window_is_read_once_whatever_the_number_of_channels() -> None:
    """Four windows of a three-channel series are four reads, not twelve: a read decodes every channel."""
    counted = _Counting(accelerometry(8.0, 100.0))
    windows_ = _spans(counted.inner, (0, 2 * NS), (2 * NS, 4 * NS), (4 * NS, 6 * NS), (6 * NS, 8 * NS))
    spec._work({"series": counted, "spans": windows_}, spec.SpectrumParams(measures=["dominant_hz"]))  # noqa: SLF001
    assert counted.reads == 4


@pytest.mark.logic
def test_member_spectral_continuity_parity(run: Run) -> None:
    """C-3's `spectral_continuity` is the frame-to-frame cosine similarity, and a window's value is its mean.

    The similarity of consecutive log-magnitude spectra is the 1.x trace at its frame centres; a spectral step lowers
    the mean.
    """
    member = _member("spectral_continuity")
    assert (member.task, member.status) == ("signal.spectrum", "ported")
    x = _shifting().astype(numpy.float64)
    frames = spec.frame_continuity(x, GOLDEN["n_fft"], GOLDEN["hop"], False)
    expected = _golden("continuity_frames")[1:]
    assert frames.shape == expected.shape == (GOLDEN["continuity_n_frames"] - 1,)
    numpy.testing.assert_allclose(frames, expected, rtol=0, atol=1e-5)
    out = _columns(run, _audio(x), measures=["continuity"])["ch0.continuity"][0]
    assert out == pytest.approx(expected.mean(), abs=1e-5)
    steady = _columns(run, _audio(_cos_tone(1000.0, 0.5, RATE, 1.0)), measures=["continuity"])["ch0.continuity"][0]
    assert steady > out


@pytest.mark.logic
def test_defaults_declared_per_member() -> None:
    """Every ported member's params are values of the task's params, and the audio table holds the 1.x settings."""
    for name in ("bin_power", "rolloff_hz", "long_term_average_spectrum", "band_profile", "gammatone_filterbank"):
        member = _member(name)
        spec.SpectrumParams.model_validate({k: v for k, v in member.params.items() if v is not None})
        assert member.former_defaults == {}
    table = spec.SETTINGS["audio"]
    assert (table["frame_s"], table["hop_s"], table["rolloff_quantile"]) == (0.02, 0.005, 0.95)
    assert (table["ltas_low_hz"], table["ltas_bands"]) == (50.0, 24)
    assert table["gammatone"] == {"n_channels": 40, "low_hz": 80.0, "high_hz": 7800.0, "hop_s": 0.005}
    defaults = spec.SpectrumParams()
    assert (defaults.representation, defaults.measures, defaults.bands) == ("welch", ("band_power",), None)


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("signal.spectrum::", "signal.spectrum/numpy::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()
