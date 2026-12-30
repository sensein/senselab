"""`signal.spectrogram` and `signal.mel_filter_bank`, against hand-derived values (no torchaudio in the test box)."""

import math
from pathlib import Path
from typing import Any

import numpy
import pytest
from pydantic import ValidationError
from senselab.signal.tasks import mel_filter_bank as bank_task
from senselab.signal.tasks import spectrogram as spec
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio, ChannelInfo, RegularGroup
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.consolidation import load_inventory
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.signal_samples import Refused, Run
from senselab_worker.faults import ContentFault, UnsupportedInput

LOCK_RECORDS = packaged_lock_records("senselab")
HERE = Path(__file__).resolve().parent
MEMBERS = HERE.parent / "consolidation" / "members.yaml"
RATE = 8000.0


def _audio(x: numpy.ndarray, rate: float = RATE) -> Audio:
    return Audio.from_array(numpy.asarray(x, dtype=numpy.float32).reshape(-1, x.shape[-1]), rate)


def _call(run: Run, series: Any, **params: Any) -> Intervals:  # noqa: ANN401
    out = run(spec, params, series=series)["spectrogram"]
    assert isinstance(out, Intervals) and out.values is not None
    assert out.clock_id == series.anchor.clock_id
    return out


def _column(out: Intervals, name: str) -> numpy.ndarray:
    assert out.values is not None
    return out.values[:, out.value_names.index(name)]


@pytest.mark.logic
def test_a_tone_on_a_bin_has_the_power_the_periodic_hann_window_gives_it() -> None:
    """A 1 kHz cosine of amplitude 0.5 on bin 40 of a 320-point periodic Hann transform has power (A N / 4)^2 there."""
    t = numpy.arange(16000) / RATE
    power = spec.stft_power(0.5 * numpy.cos(2 * numpy.pi * 1000.0 * t), 320, 320, 160)
    assert power.shape == (1 + 16000 // 160, 161)
    # Every frame centred inside the signal is a pure tone; the last centre is at sample 16000, past the end,
    # and reads reflected samples, so it is not one.
    numpy.testing.assert_allclose(power[:-1, 40], (0.5 * 320 / 4) ** 2, rtol=1e-9)
    numpy.testing.assert_allclose(power[:-1, 39], power[:-1, 41], rtol=1e-9, atol=1e-9)
    numpy.testing.assert_allclose(power[:-1, 39], (0.5 * 320 / 8) ** 2, rtol=1e-9)


@pytest.mark.logic
def test_a_tone_with_a_window_shorter_than_the_fft_keeps_the_window_peak() -> None:
    """A 1 kHz tone on bin 128 of a 1024-point transform with a 512-sample window has power (512 / 4)^2."""
    t = numpy.arange(8000) / RATE
    power = spec.stft_power(numpy.cos(2 * numpy.pi * 1000.0 * t), 1024, 512, 256)
    assert power.shape == (1 + 8000 // 256, 513)
    numpy.testing.assert_allclose(power[:-1, 128], (512 / 4) ** 2, rtol=1e-9)


@pytest.mark.logic
def test_frame_centres_are_hop_apart_when_the_window_is_shorter_than_the_fft() -> None:
    """The impulse at sample 512 is at Hann weight 1 only in the frame centred there, not in its neighbours."""
    x = numpy.zeros(1024)
    x[512] = 1.0
    power = spec.stft_power(x, 1024, 256, 256)
    assert power.shape == (1 + 1024 // 256, 513)
    numpy.testing.assert_array_equal(power[[0, 1, 3, 4]], numpy.zeros((4, 513)))
    numpy.testing.assert_allclose(power[2], numpy.ones(513), atol=1e-12)


@pytest.mark.logic
def test_an_impulse_at_a_frame_centre_has_unit_power_in_every_bin() -> None:
    """The impulse sits at Hann weight 1 in its frame, so every bin reads 1; the frame before it reads 0."""
    x = numpy.zeros(1024)
    x[512] = 1.0
    power = spec.stft_power(x, 1024, 1024, 512)
    numpy.testing.assert_array_equal(power[0], numpy.zeros(513))
    numpy.testing.assert_allclose(power[1], numpy.ones(513), atol=1e-12)


@pytest.mark.logic
def test_more_frames_than_one_block_are_all_filled() -> None:
    """5001 frames at hop 1, past the 4096-frame block, are all zero for silence."""
    power = spec.stft_power(numpy.zeros(5000), 4, 4, 1)
    assert power.shape == (5001, 3) and numpy.all(power == 0.0)


@pytest.mark.logic
def test_silence_gives_zero_power_in_every_frame() -> None:
    """No signal, no power, finite everywhere."""
    power = spec.stft_power(numpy.zeros(1000), 256, 256, 128)
    assert numpy.all(power == 0.0) and numpy.all(numpy.isfinite(power))


@pytest.mark.logic
def test_a_series_shorter_than_half_a_window_is_refused_with_the_numbers(refused: Refused) -> None:
    """Ten samples under a 256-sample window cannot be reflected; the fault names both counts."""
    t = numpy.arange(10) / RATE
    error = refused(spec, {"frame_s": 0.032, "hop_s": 0.016}, series=_audio(numpy.cos(2 * numpy.pi * 1000.0 * t)))
    assert isinstance(error, ContentFault) and "10" in str(error) and "256" in str(error)


@pytest.mark.logic
def test_frame_rows_are_hop_wide_cells_centred_on_the_frame_centre(run: Run) -> None:
    """Interior rows are centred on samples 0, 512, 1024, ... at 16 kHz; the first row starts at 0."""
    out = _call(run, _audio(numpy.zeros(4096), 16000.0), frame_s=0.064, hop_s=0.032)
    centres = [(int(a) + int(b)) // 2 for a, b in zip(out.start_ns, out.end_ns)]
    assert out.start_ns[0] == 0
    assert centres[1] == 32_000_000 and centres[2] == 64_000_000
    assert out.time_step_ns == 32_000_000
    assert out.value_names[0] == "ch0.bin0" and out.value_names[-1] == "ch0.bin512"
    assert set(out.value_units) == {"FS^2"}


@pytest.mark.logic
def test_mel_filter_bank_has_htk_edges_from_zero_to_nyquist() -> None:
    """Edges are uniform in 2595 log10(1 + f / 700) between 0 Hz and Nyquist, and each band peaks once."""
    edges = spec.mel_points(RATE, 4)
    assert edges[0] == 0.0 and edges[-1] == pytest.approx(RATE / 2)
    mel = 2595.0 * numpy.log10(1.0 + edges / 700.0)
    numpy.testing.assert_allclose(numpy.diff(mel), numpy.diff(mel)[0], rtol=1e-12)
    bank = spec.mel_filter_bank(RATE, 4, 1024)
    assert bank.shape == (4, 513) and numpy.all(bank >= 0)
    assert bank[0, -1] == 0.0 and bank[-1, 0] == 0.0
    for row in bank:
        assert row.max() > 0.0
        peak = int(numpy.argmax(row))
        assert numpy.all(numpy.diff(row[: peak + 1]) >= -1e-12) and numpy.all(numpy.diff(row[peak:]) <= 1e-12)


@pytest.mark.logic
def test_one_mel_filter_by_hand_at_an_odd_fft_length() -> None:
    """Band 1 is a triangle in Hz between mel edges, evaluated at linspace(0, 4000, 512) Hz for n_fft 1023."""
    n_mels, n_fft = 4, 1023
    edges = 700.0 * (
        10.0 ** (numpy.linspace(0.0, 2595.0 * math.log10(1.0 + 4000.0 / 700.0), n_mels + 2) / 2595.0) - 1.0
    )
    left, centre, right = edges[1:4]
    frequencies = numpy.linspace(0.0, 4000.0, n_fft // 2 + 1)
    expected = numpy.where(
        frequencies < centre,
        numpy.clip((frequencies - left) / (centre - left), 0.0, 1.0),
        numpy.clip((right - frequencies) / (right - centre), 0.0, 1.0),
    )
    numpy.testing.assert_allclose(spec.mel_filter_bank(RATE, n_mels, n_fft)[1], expected, rtol=1e-12, atol=1e-12)


@pytest.mark.logic
def test_mfcc_top_db_is_per_channel_not_across_channels(run: Run) -> None:
    """A silent channel beside a loud one floors at -100 dB, its own highest value, not the loud channel's."""
    t = numpy.arange(8000) / RATE
    x = numpy.stack([numpy.cos(2 * numpy.pi * 440.0 * t), numpy.zeros(8000)])
    out = _call(run, _audio(x), scale="mfcc", n_mels=32, n_mfcc=12)
    assert out.values is not None
    numpy.testing.assert_allclose(out.values[:, 12], -100.0 * math.sqrt(32), rtol=1e-12)
    numpy.testing.assert_allclose(out.values[:, 13:], 0.0, atol=1e-9)


@pytest.mark.logic
def test_mel_scale_of_a_tone_puts_the_power_in_the_band_holding_the_tone(run: Run) -> None:
    """A 1 kHz tone reads highest in the mel band whose centre is nearest 1 kHz, and the mel shape is as built."""
    t = numpy.arange(8000) / RATE
    audio = _audio(0.5 * numpy.cos(2 * numpy.pi * 1000.0 * t))
    out = _call(run, audio, scale="mel", frame_s=0.128, hop_s=0.064, n_mels=8)
    assert out.value_names == tuple(f"ch0.mel{k}" for k in range(8))
    centres = spec.mel_points(RATE, 8)[1:-1]
    nearest = int(numpy.argmin(numpy.abs(centres - 1000.0)))
    assert out.values is not None and int(numpy.argmax(out.values.mean(axis=0))) == nearest


@pytest.mark.logic
def test_more_mel_bands_than_bins_are_refused_and_a_band_without_a_bin_is_zeros() -> None:
    """600 bands of 513 bins are refused; of 400 bands some hold no bin, and are rows of zeros, as in torchaudio."""
    with pytest.raises(UnsupportedInput, match="n_mels 600"):
        spec.mel_filter_bank(RATE, 600, 1024)
    bank = spec.mel_filter_bank(RATE, 400, 1024)
    assert bank.shape == (400, 513) and not bank[0].any()


@pytest.mark.logic
@pytest.mark.parametrize("rate", [8000.0, 16000.0, 22050.0, 44100.0, 48000.0])
def test_the_default_settings_run_at_common_rates_and_count_the_empty_bands(run: Run, rate: float) -> None:
    """Every scale runs with its defaults; the note counts the mel bands that hold no bin, which read zero power."""
    audio = _audio(numpy.random.default_rng(0).standard_normal(int(rate / 4)) * 0.1, rate)
    for scale in ("linear", "mel", "mfcc"):
        values = _call(run, audio, scale=scale).values
        assert values is not None and numpy.all(numpy.isfinite(values))
    n_fft = 1024
    empty = int((~spec.mel_filter_bank(rate, 128, n_fft).any(axis=1)).sum())
    said = spec._notes({"series": audio}, spec.SpectrogramParams(scale="mel"))
    assert said == ([{"backend": "signal.spectrogram", "counts": {"empty_mel_bands": empty}}] if empty else [])
    assert spec._notes({"series": audio}, spec.SpectrogramParams()) == []
    if empty:
        values = _call(run, audio, scale="mel").values
        assert values is not None and numpy.all(values[:, ~spec.mel_filter_bank(rate, 128, n_fft).any(axis=1)] == 0)


@pytest.mark.logic
@pytest.mark.parametrize(
    ("win", "expected"),
    [
        (401, {(1, 80): 775.0092909212484, (2, 170): 775.0419971106254, (3, 250): 784.5300296482386}),
        (1023, {(1, 80): 783.8225673935652, (2, 170): 783.8849831350731, (3, 250): 832.9614155899611}),
    ],
)
def test_an_odd_window_is_placed_as_torchaudio_places_it(win: int, expected: dict[tuple[int, int], float]) -> None:
    """Powers of a chirp `sin(n^2 / 1000)` from torchaudio's `Spectrogram(1024, win, 256)` with a float64 window."""
    n = numpy.arange(1024)
    power = spec.stft_power(numpy.sin(0.001 * n * n), 1024, win, 256)
    for at, value in expected.items():
        assert power[at] == pytest.approx(value, rel=1e-9)


@pytest.mark.logic
def test_mfcc_of_silence_is_the_dct_of_minus_100_db_everywhere() -> None:
    """Silence floors at 1e-10, i.e. -100 dB; the orthonormal DCT-II of a constant is one coefficient."""
    mfcc = spec.mfcc_from_mel(numpy.zeros((2, 128)), 40)
    numpy.testing.assert_allclose(mfcc[0, 0], -100.0 * math.sqrt(128), rtol=1e-12)
    numpy.testing.assert_allclose(mfcc[:, 1:], 0.0, atol=1e-9)


@pytest.mark.logic
def test_mfcc_shape_and_finiteness_from_a_tone(run: Run) -> None:
    """MFCC gives n_mfcc finite coefficients per frame, in unit 1, and n_mfcc over n_mels is refused."""
    t = numpy.arange(8000) / RATE
    out = _call(run, _audio(numpy.cos(2 * numpy.pi * 440.0 * t)), scale="mfcc", n_mels=32, n_mfcc=12)
    assert out.values is not None and out.values.shape[1] == 12
    assert numpy.all(numpy.isfinite(out.values)) and set(out.value_units) == {"1"}
    with pytest.raises(ValidationError, match="n_mfcc"):
        spec.SpectrogramParams(scale="mfcc", n_mels=8, n_mfcc=9)


@pytest.mark.logic
def test_each_channel_has_its_own_columns_in_input_order(run: Run) -> None:
    """Two channels give their bins channel by channel, named as they were."""
    x = numpy.stack([numpy.zeros(2048), numpy.ones(2048)])
    out = _call(run, _audio(x), frame_s=0.032, hop_s=0.016)
    assert out.value_names[:129] == tuple(f"ch0.bin{k}" for k in range(129))
    assert out.value_names[129:] == tuple(f"ch1.bin{k}" for k in range(129))
    assert numpy.all(_column(out, "ch0.bin0") == 0.0) and numpy.all(_column(out, "ch1.bin0") > 0.0)


@pytest.mark.logic
def test_a_series_without_samples_is_a_content_fault(refused: Refused) -> None:
    """Nothing to transform is a content fault, naming the series."""
    empty = RegularGroup(
        channels=(ChannelInfo(name="c", type="audio", units="FS"),),
        sampling_rate=RATE,
        data=numpy.zeros((1, 0), dtype=numpy.float32),
    )
    assert isinstance(refused(spec, {}, series=empty), ContentFault)


@pytest.mark.logic
def test_params_refuse_a_window_longer_than_the_frame_and_bad_counts() -> None:
    """win_s over frame_s, and n_mels or n_mfcc under 1, are validation errors."""
    with pytest.raises(ValidationError, match="win_s"):
        spec.SpectrogramParams(frame_s=0.01, win_s=0.02)
    with pytest.raises(ValidationError):
        spec.SpectrogramParams(n_mels=0)
    with pytest.raises(ValidationError):
        spec.SpectrogramParams(n_mfcc=0)


@pytest.mark.logic
def test_mel_filter_bank_applies_the_bank_to_a_linear_spectrogram(run: Run) -> None:
    """The sibling takes the linear spectrogram this tool gave, with its rate, and keeps its frame cells."""
    t = numpy.arange(8000) / RATE
    linear = _call(run, _audio(numpy.cos(2 * numpy.pi * 1000.0 * t)), frame_s=0.128, hop_s=0.064)
    out = run(bank_task, {"n_mels": 8, "rate": RATE}, spectrogram=linear)["mel_spectrogram"]
    assert isinstance(out, Intervals) and out.values is not None
    assert out.value_names == tuple(f"ch0.mel{k}" for k in range(8))
    numpy.testing.assert_array_equal(out.start_ns, linear.start_ns)
    numpy.testing.assert_array_equal(out.end_ns, linear.end_ns)
    assert out.clock_id == linear.clock_id
    assert numpy.all(out.values >= 0.0) and out.values.max() > 0.0


@pytest.mark.logic
def test_mel_filter_bank_agrees_with_scale_mel_on_the_same_frames(run: Run) -> None:
    """Mel from the linear spectrogram is the same as scale='mel' on the same framing."""
    t = numpy.arange(8000) / RATE
    audio = _audio(0.5 * numpy.cos(2 * numpy.pi * 1000.0 * t))
    linear = _call(run, audio, frame_s=0.128, hop_s=0.064)
    direct = _call(run, audio, scale="mel", frame_s=0.128, hop_s=0.064, n_mels=8)
    via = run(bank_task, {"n_mels": 8, "rate": RATE}, spectrogram=linear)["mel_spectrogram"]
    assert direct.values is not None and via.values is not None
    numpy.testing.assert_allclose(via.values, direct.values, rtol=1e-12, atol=1e-12)


@pytest.mark.logic
def test_mel_filter_bank_refuses_columns_that_are_not_bins(refused: Refused) -> None:
    """A table with no `bin` columns is not a linear spectrogram."""
    rows = Intervals(
        start_ns=numpy.array([0, 100]),
        end_ns=numpy.array([100, 200]),
        label=numpy.array([0, 1]),
        clock_id="c",
        time_step_ns=100,
        value_names=("probe",),
        value_units=("1",),
        values=numpy.array([[0.0], [1.0]]),
    )
    error = refused(bank_task, {"rate": RATE}, spectrogram=rows)
    assert isinstance(error, ContentFault) and "bin" in str(error)


def _member(name: str) -> Any:  # noqa: ANN401
    (member,) = [m for g in load_inventory(MEMBERS).groups for m in g.members if m.name == name]
    return member


@pytest.mark.logic
def test_members_are_ported_to_the_new_tasks() -> None:
    """The five 1.x torchaudio members of C-45 are ported: four from audios, one from a spectrogram."""
    expected = {
        "torchaudio_spectrogram": ("signal.spectrogram", {"scale": "linear"}),
        "torchaudio_mel_spectrogram": ("signal.spectrogram", {"scale": "mel"}),
        "torchaudio_mfcc": ("signal.spectrogram", {"scale": "mfcc"}),
        "torchaudio_mel_filter_bank": ("signal.spectrogram", {"scale": "mel"}),
        "torchaudio_mel_filter_bank_from_spectrograms": ("signal.mel_filter_bank", {}),
    }
    for name, (task_name, params) in expected.items():
        member = _member(name)
        assert (member.task, member.status) == (task_name, "ported"), name
        if params:
            spec.SpectrogramParams.model_validate(params)
    assert _member("spectrogram_db").status == "open"


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(
            (
                "signal.spectrogram::",
                "signal.spectrogram/numpy::",
                "signal.mel_filter_bank::",
                "signal.mel_filter_bank/numpy::",
            )
        )
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()
