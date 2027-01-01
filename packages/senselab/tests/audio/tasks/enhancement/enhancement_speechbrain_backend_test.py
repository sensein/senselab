"""The `sepformer` backend of `audio.enhance`: its enhanced audio, segments, peak, faults, model and worker contract."""

import json
import platform
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy
import pytest
from pydantic import ValidationError
from senselab._api.packaged import CATALOGUE, PACKAGED
from senselab.audio.tasks.enhancement import speechbrain as sf
from senselab.audio.tasks.enhancement.data.sepformer_memory import SEPFORMER_MEMORY
from senselab.audio.tasks.enhancement.speechbrain_backend import SepformerParams
from senselab_core.kernel.declare import REGISTRY, call_identity
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime import request_reports
from senselab_core.runtime.hardware import HardwareInfo
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.runtime.profiles import ExecutionProfile, resolve_execution
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.workers import RealWorkers, fake_parameters
from senselab_worker.fake import FAULT_KEY
from senselab_worker.faults import ContentFault, FaultClass, ResourceFault

LOCK_RECORDS = packaged_lock_records("senselab")
HOST = HardwareInfo(cpu_count=1, memory_bytes=1, gpus=(), apple_silicon=False, platform="linux-x86_64")
RATE = 16_000
DEFAULTS: dict[str, Any] = {"segment_s": 10.0, "memory_budget_gb": None, "silence_peak": 1e-4}
FILLED: dict[str, Any] = {"segment_s": None, "memory_budget_gb": None, "silence_peak": 1e-4}
SILENCE_PEAK = 1e-4
PEAK_RUN_CAP_S = 1800
PARAMS: dict[str, Any] = {"backend_params": DEFAULTS}


def _signal(samples: int, seed: int = 0, gain: float = 0.3) -> numpy.ndarray:
    return (gain * numpy.random.default_rng(seed).uniform(-1, 1, samples)).astype(numpy.float32)


def _audio(samples: int | numpy.ndarray, rate: int = RATE, channels: int = 1, seed: int = 0) -> Audio:
    x = _signal(samples, seed) if isinstance(samples, int) else samples
    return Audio.from_array(numpy.tile(x, (channels, 1)), rate)


def _item(name: str, audio: Audio) -> dict[str, Any]:
    return {"id": name, "inputs": {"audio": wire_form(audio)}}


class Shorter:
    """A model that drops the last sample of every segment."""

    def separate(self, samples: numpy.ndarray) -> numpy.ndarray:
        """Return `samples` without the last one."""
        return samples[:-1]


def _run(  # noqa: PLR0913 - the items, the injected faults, the model and the backend params
    items: list[dict[str, Any]],
    faults: dict[str, Any] | None = None,
    model: object | None = None,
    with_residual: bool = False,
    **backend: Any,  # noqa: ANN401
) -> list[dict[str, Any]]:
    state = sf.load({"stub": True, "device": "cpu"}) if model is None else sf.State(model)
    params = {
        "with_residual": with_residual,
        "backend_params": {**DEFAULTS, **backend},
        **({FAULT_KEY: faults} if faults else {}),
    }
    results: list[dict[str, Any]] = sf.handle(state, items, params)
    return results


def _enhanced(result: dict[str, Any]) -> Audio:
    out = from_wire_form(result["outputs"]["enhanced"])
    assert isinstance(out, Audio)
    return out


def _stub(x: numpy.ndarray) -> numpy.ndarray:
    """What the stub model returns for one segment."""
    separated: numpy.ndarray = sf.StubModel().separate(x)
    return separated


@pytest.mark.contract
def test_output_is_audio_of_the_inputs_rate_length_and_clock() -> None:
    """The output round-trips as `audio@5.0`: the input's rate, channel layout, length and clock, held samples."""
    audio = _audio(5_001)
    out = _enhanced(_run([_item("a", audio)])[0])
    assert out.sampling_rate == audio.sampling_rate and out.frames == audio.frames
    assert out.channels == audio.channels and out.anchor == audio.anchor
    assert out.group.data is not None and out.group.data.dtype == numpy.float32


@pytest.mark.logic
def test_residual_is_absent_unless_asked_and_input_minus_enhanced_when_asked() -> None:
    """`residual` is `Absent` (`not-requested`) by default, and the input minus `enhanced` when `with_residual`."""
    audio = _audio(2_000, seed=5)
    [plain] = _run([_item("a", audio)])
    assert plain["outputs"]["residual"] == {
        "format": "absent@1.0",
        "cause_class": "content",
        "cause": "not-requested",
        "source": None,
    }
    [asked] = _run([_item("a", audio)], with_residual=True)
    residual = from_wire_form(asked["outputs"]["residual"])
    assert isinstance(residual, Audio)
    assert residual.sampling_rate == audio.sampling_rate and residual.frames == audio.frames
    assert residual.anchor == audio.anchor
    assert numpy.array_equal(residual.read()[0], audio.read()[0] - _enhanced(asked).read()[0])


@pytest.mark.logic
@pytest.mark.parametrize("samples", [16, 17, 23, 1_000, 15_999, 16_000, 16_001, 47_999])
def test_length_is_preserved_at_lengths_that_are_no_multiple_of_a_frame_or_segment(samples: int) -> None:
    """The enhanced audio has the input's length at the minimum, one past it and around the segment boundaries."""
    out = _enhanced(_run([_item("a", _audio(samples))], segment_s=1.0)[0])
    assert out.frames == samples


@pytest.mark.logic
def test_a_segment_is_enhanced_alone_and_the_segments_are_joined() -> None:
    """With `segment_s` 1 s a 2.5 s input is three segments (1 s, 1 s, 0.5 s) each through the model, then joined."""
    x = _signal(40_000)
    out = _enhanced(_run([_item("a", _audio(x))], segment_s=1.0)[0]).read()[0]
    joined = numpy.concatenate([_stub(x[s:e]) for s, e in ((0, 16_000), (16_000, 32_000), (32_000, 40_000))])
    peak_in, peak_out = float(numpy.abs(x).max()), float(numpy.abs(joined).max())
    assert numpy.array_equal(out, joined * numpy.float32(min(peak_in / peak_out, 1.0)))
    one_segment = _enhanced(_run([_item("a", _audio(x))], segment_s=3.0)[0]).read()[0]
    assert not numpy.array_equal(out, one_segment)


@pytest.mark.logic
@pytest.mark.parametrize("tail", [1, 15])
def test_a_tail_too_short_for_the_model_joins_the_segment_before_it(tail: int) -> None:
    """A last segment under the model's minimum is not passed through unenhanced: it is part of the one before."""
    x = _signal(16_000 + tail)
    out = _enhanced(_run([_item("a", _audio(x))], segment_s=1.0)[0]).read()[0]
    whole = _stub(x)
    assert numpy.array_equal(
        out, whole * numpy.float32(min(float(numpy.abs(x).max()) / float(numpy.abs(whole).max()), 1))
    )


@pytest.mark.logic
def test_a_tail_of_exactly_the_minimum_is_its_own_segment() -> None:
    """A last segment of the model's minimum length is enhanced as a segment of its own."""
    assert sf.segment_bounds(16_000 + sf.MIN_INPUT_SAMPLES, 16_000) == [(0, 16_000), (16_000, 16_000 + 16)]
    assert sf.segment_bounds(16_000 + sf.MIN_INPUT_SAMPLES - 1, 16_000) == [(0, 16_000 + 15)]


@pytest.mark.logic
@pytest.mark.parametrize("seg", [16, 17, 100, 16_000])
@pytest.mark.parametrize("frames", [16, 17, 31, 32, 33, 99, 100, 101, 15_999, 16_000, 16_001, 48_007])
def test_segments_cover_the_audio_in_order_each_at_least_the_minimum(frames: int, seg: int) -> None:
    """For any length and segment size: contiguous cover, every segment at least the minimum and under seg + minimum."""
    bounds = sf.segment_bounds(frames, seg)
    assert bounds[0][0] == 0 and bounds[-1][1] == frames
    assert all(a[1] == b[0] for a, b in zip(bounds, bounds[1:], strict=False))
    assert all(sf.MIN_INPUT_SAMPLES <= e - s < seg + sf.MIN_INPUT_SAMPLES for s, e in bounds)


@pytest.mark.logic
def test_the_output_never_exceeds_the_inputs_peak() -> None:
    """The enhanced peak is the input's when the model's output is louder: the stub doubles, the gain halves it."""
    x = _signal(8_000, gain=0.6)
    out = _enhanced(_run([_item("a", _audio(x))])[0]).read()
    assert numpy.abs(out).max() == pytest.approx(numpy.abs(x).max(), rel=1e-6)


@pytest.mark.logic
def test_a_quieter_output_is_not_amplified() -> None:
    """The gain only attenuates: a model output below the input's peak is returned as the model gave it."""
    x = _signal(8_000)
    out = _enhanced(_run([_item("a", _audio(x))], model=sf.StubModel(0.25))[0]).read()[0]
    assert numpy.array_equal(out, sf.StubModel(0.25).separate(x))


@pytest.mark.logic
def test_silent_input_gives_exact_silence_and_just_above_the_threshold_does_not() -> None:
    """An input whose peak is under `SILENCE_PEAK` is returned as zeros; a peak at it is enhanced."""
    peak = 2.0**-14
    quiet = numpy.full(1_000, peak / 2, dtype=numpy.float32)
    at = numpy.full(1_000, peak, dtype=numpy.float32)
    assert not _enhanced(_run([_item("q", _audio(quiet))], silence_peak=peak)[0]).read().any()
    assert _enhanced(_run([_item("t", _audio(at))], silence_peak=peak)[0]).read().any()
    assert _enhanced(_run([_item("n", _audio(quiet))], silence_peak=peak / 4)[0]).read().any()
    assert not _enhanced(_run([_item("z", _audio(numpy.zeros(1_000, dtype=numpy.float32)))])[0]).read().any()


@pytest.mark.logic
def test_an_output_of_zero_peak_is_returned_unscaled() -> None:
    """A model that returns silence for audible input is not divided by its zero peak."""
    out = _enhanced(_run([_item("a", _audio(2_000))], model=sf.StubModel(0.0))[0]).read()
    assert not out.any()


@pytest.mark.logic
def test_an_output_of_another_length_than_its_segment_is_a_fault() -> None:
    """A model that drops samples would shift every later one: it fails the item rather than return a shorter audio."""
    [result] = _run([_item("a", _audio(2_000))], model=Shorter())
    assert isinstance(result["error"], ValueError)
    assert "the model returned 1999 samples for a segment of 2000" in str(result["error"])


@pytest.mark.logic
def test_an_enhanced_audio_does_not_depend_on_its_batch_mates() -> None:
    """Items of different lengths, alone or together, give the same samples."""
    short, long = _item("s", _audio(900, seed=1)), _item("l", _audio(35_000, seed=2))
    together = _run([short, long], segment_s=1.0)
    assert numpy.array_equal(_enhanced(together[0]).read(), _enhanced(_run([short], segment_s=1.0)[0]).read())
    assert numpy.array_equal(_enhanced(together[1]).read(), _enhanced(_run([long], segment_s=1.0)[0]).read())
    assert not numpy.array_equal(_enhanced(together[0]).read()[0, :800], _enhanced(together[1]).read()[0, :800])


@pytest.mark.logic
@pytest.mark.parametrize(
    ("audio", "text"),
    [(_audio(2_000, channels=2), "mono"), (_audio(2_000, rate=8_000), "16000 Hz")],
    ids=["stereo", "rate"],
)
def test_unsupported_audio_is_a_content_fault(audio: Audio, text: str) -> None:
    """Stereo or a wrong rate fails that item as a typed content fault."""
    [result] = _run([_item("a", audio)])
    assert isinstance(result["error"], ContentFault) and text in str(result["error"])


@pytest.mark.logic
def test_input_shorter_than_the_encoder_kernel_is_a_content_fault() -> None:
    """One sample under the declared minimum fails as a content fault; the minimum itself is enhanced."""
    n = sf.MIN_INPUT_NS * RATE // 1_000_000_000
    short, ok = _run([_item("s", _audio(n - 1)), _item("o", _audio(n))])
    assert n == 16 and sf.MIN_INPUT_NS == 1_000_000 and isinstance(short["error"], ContentFault)
    assert _enhanced(ok).frames == n


@pytest.mark.logic
def test_faults_stay_with_their_item() -> None:
    """A content fault and an out of memory leave the third item unchanged, typed, never a gap."""
    items = [_item(i, _audio(1_000 + 100 * n, seed=n)) for n, i in enumerate("abc")]
    clean = _run(items)
    faulted = _run(items, faults={"fail_items": ["a"], "oom_items": ["b"]})
    assert isinstance(faulted[0]["error"], ContentFault) and isinstance(faulted[1]["error"], ResourceFault)
    assert numpy.array_equal(_enhanced(faulted[2]).read(), _enhanced(clean[2]).read())


@pytest.mark.logic
def test_unknown_backend_param_is_refused() -> None:
    """A backend param the backend does not declare is an error, not ignored."""
    with pytest.raises(ValueError, match="bogus"):
        _run([_item("a", _audio(1_000))], bogus=1)


@pytest.mark.logic
@pytest.mark.parametrize("segment_s", [0.0, -1.0, float("nan"), float("inf"), 15 / RATE, "1", True])
def test_a_segment_that_cannot_hold_the_minimum_or_is_no_number_is_refused(segment_s: Any) -> None:  # noqa: ANN401
    """`segment_s` is a finite length of at least the model's minimum input."""
    with pytest.raises(ValueError, match="segment_s"):
        _run([_item("a", _audio(1_000))], segment_s=segment_s)


@pytest.mark.logic
@pytest.mark.parametrize("silence_peak", [-1e-4, float("nan"), float("inf"), "1e-4", True])
def test_a_silence_peak_that_is_no_finite_amplitude_is_refused(silence_peak: Any) -> None:  # noqa: ANN401
    """`silence_peak` is a finite amplitude of at least 0, in the worker and at plan time."""
    with pytest.raises(ValueError, match="silence_peak"):
        _run([_item("a", _audio(1_000))], silence_peak=silence_peak)
    with pytest.raises(ValidationError, match="silence_peak"):
        SepformerParams(silence_peak=silence_peak)


@pytest.mark.logic
@pytest.mark.parametrize("segment_s", [0.0, -1.0, float("nan"), float("inf"), 15 / RATE])
def test_the_host_refuses_a_bad_segment_at_plan_time(segment_s: float) -> None:
    """The backend's params class applies the worker's rule for `segment_s`, so a bad one fails before any work."""
    with pytest.raises(ValidationError, match="segment_s"):
        SepformerParams(segment_s=segment_s)
    assert SepformerParams(segment_s=16 / RATE).segment_s == 16 / RATE


@pytest.mark.logic
def test_params_filled_with_their_defaults_give_the_result_of_none() -> None:
    """The host sends every declared backend param with its default; the worker's result is the same as with none."""
    spec = next(b for b in REGISTRY.backends("audio.enhance") if b.name == "sepformer")
    item = _item("a", _audio(61 * RATE, seed=3))
    state = sf.load({"stub": True, "device": "cpu"})
    filled = sf.handle(state, [item], {"backend_params": spec.params().model_dump()})
    absent = sf.handle(state, [item], {})
    assert spec.params().model_dump() == FILLED
    assert numpy.array_equal(_enhanced(filled[0]).read(), _enhanced(absent[0]).read())
    one_segment = _run([item], segment_s=100.0)
    assert not numpy.array_equal(_enhanced(filled[0]).read(), _enhanced(one_segment[0]).read())


class Recorder:
    """A model that records the length of every segment it is given and returns it unchanged."""

    def __init__(self) -> None:
        """Start with no segments seen."""
        self.lengths: list[int] = []

    def separate(self, samples: numpy.ndarray) -> numpy.ndarray:
        """Record `samples.size` and return `samples`."""
        self.lengths.append(int(samples.size))
        return samples


BUDGETS = [1e-3, 0.05, 0.17, 0.5, 1.0, 2.0, 2.5, 4.0, 10.0, 35.0]


@pytest.mark.logic
@pytest.mark.parametrize("budget", BUDGETS)
def test_a_budget_gives_the_largest_segment_whose_modelled_memory_fits_it(budget: float) -> None:
    """The segment's modelled memory is at most the budget, and one sample more would exceed it."""
    n = sf.budget_segment_samples(budget)
    assert sf.segment_memory_gb(n / RATE) <= budget
    assert sf.segment_memory_gb((n + 1) / RATE) > budget


@pytest.mark.logic
def test_the_modelled_memory_rises_with_the_segment_and_so_does_the_segment_with_the_budget() -> None:
    """A larger segment needs more memory and a larger budget allows a longer segment."""
    seconds = [0.5, 1, 2, 5, 10, 20, 30, 60]
    memory = [sf.segment_memory_gb(s) for s in seconds]
    assert memory == sorted(memory) and len(set(memory)) == len(memory)
    segments = [sf.budget_segment_samples(b) for b in BUDGETS]
    assert segments == sorted(segments) and len(set(segments)) == len(segments)


@pytest.mark.logic
def test_the_model_bounds_every_measured_peak_in_the_data_file() -> None:
    """The coefficients are the fit of the data file: an upper envelope of every peak recorded there."""
    for row in SEPFORMER_MEMORY["peaks"]:
        assert sf.segment_memory_gb(row["seconds"]) >= row["peak_gb"] * (1 - 1e-9), row
    assert (sf.MEMORY_GB_PER_SECOND, sf.MEMORY_GB_PER_SECOND_SQUARED) == sf.fit_envelope(
        [(row["seconds"], row["peak_gb"]) for row in SEPFORMER_MEMORY["peaks"]]
    )


@pytest.mark.logic
def test_the_fit_weighs_every_length_alike_so_short_segments_are_not_overestimated() -> None:
    """Relative slack keeps the model within 25 % of the CPU peaks up to 5 s, where an area fit is 60 % over."""
    short = [row for row in SEPFORMER_MEMORY["peaks"] if row["seconds"] <= 5]
    assert short
    for row in short:
        assert sf.segment_memory_gb(row["seconds"]) <= 1.25 * row["peak_gb"] or row["device"] == "cuda", row


@pytest.mark.logic
def test_the_data_file_states_its_unit_and_every_peak_its_device_host_and_source() -> None:
    """Each row names where it was measured; a figure is positive and finite; the unit is decimal GB."""
    assert SEPFORMER_MEMORY["unit"] == "GB = 1e9 bytes"
    assert SEPFORMER_MEMORY["default_budget_gb"] == sf.DEFAULT_MEMORY_BUDGET_GB
    for row in SEPFORMER_MEMORY["peaks"]:
        assert set(row) == {"device", "platform", "torch", "seconds", "peak_gb", "source"}, row
        assert row["device"] in {"cpu", "cuda"} and row["seconds"] > 0 and 0 < row["peak_gb"] < 1e3, row
    assert {row["device"] for row in SEPFORMER_MEMORY["peaks"]} == {"cpu", "cuda"}


@pytest.mark.logic
def test_the_fit_recovers_a_parabola_and_bounds_noisy_points_with_the_least_relative_slack() -> None:
    """Points on `a s + b s^2` give a and b; scattered points are bounded, and no feasible grid pair has less slack."""
    exact = [(s, 0.2 * s + 0.01 * s * s) for s in (1.0, 2.0, 5.0, 9.0)]
    assert sf.fit_envelope(exact) == pytest.approx((0.2, 0.01), rel=1e-9)
    assert sf.fit_envelope([(1.0, 0.0001), (10.0, 1.0)]) == pytest.approx((0.0, 0.01), rel=1e-9)
    concave = sf.fit_envelope([(1.0, 0.95), (2.0, 1.8), (4.0, 3.2)])
    assert min(concave) >= 0
    points = [(1.0, 0.3), (2.0, 0.5), (4.0, 1.4), (5.0, 1.5), (8.0, 4.0), (9.0, 5.5)]
    a, b = sf.fit_envelope(points)
    assert all(a * s + b * s * s >= y * (1 - 1e-9) for s, y in points)

    def slack(x: float, z: float) -> float:
        return sum((x * s + z * s * s - y) / y for s, y in points)

    for ga in (n / 100 for n in range(0, 200)):
        for gb in (n / 1000 for n in range(0, 200)):
            if all(ga * s + gb * s * s >= y for s, y in points):
                assert slack(a, b) <= slack(ga, gb) + 1e-9


@pytest.mark.logic
@pytest.mark.parametrize("points", [[], [(1.0, -1.0)], [(0.0, 1.0)], [(float("nan"), 1.0)], [(1.0, float("inf"))]])
def test_the_fit_refuses_no_points_and_figures_that_are_no_positive_finite_numbers(
    points: list[tuple[float, float]],
) -> None:
    """An empty table, a negative or zero length or peak and a non-finite figure are errors."""
    with pytest.raises(ValueError, match="peaks"):
        sf.fit_envelope(points)


@pytest.mark.logic
def test_a_budget_above_the_models_limit_gives_the_limit_and_one_under_the_minimum_is_refused() -> None:
    """A huge budget is clamped to the longest segment the model takes; a budget that fits no input is an error."""
    assert sf.budget_segment_samples(1e9) == sf.MAX_SEGMENT_SAMPLES
    smallest = sf.segment_memory_gb(sf.MIN_INPUT_SAMPLES / RATE)
    assert sf.budget_segment_samples(smallest) == sf.MIN_INPUT_SAMPLES
    with pytest.raises(ValueError, match="memory_budget_gb"):
        sf.budget_segment_samples(smallest / 2)


@pytest.mark.logic
def test_the_longest_segment_keeps_the_inter_chunk_sequence_within_the_models_position_table() -> None:
    """A segment, even with the tail joined to it, never has more inter-chunk positions than the model encodes."""
    joined = sf.MAX_SEGMENT_SAMPLES + sf.MIN_INPUT_SAMPLES - 1
    assert sf.inter_chunks(joined) <= sf.POSITION_LIMIT < sf.inter_chunks(joined + 1)


@pytest.mark.logic
@pytest.mark.parametrize(
    ("samples", "chunks"),
    [
        (16, 2),
        (17, 2),
        (1_000, 2),
        (1_008, 4),
        (2_008, 4),
        (3_000, 4),
        (3_008, 6),
        (16_000, 18),
        (160_000, 162),
        (2_000_000, 2_002),
        (2_499_007, 2_500),
        (2_499_008, 2_502),
    ],
)
def test_the_inter_chunk_count_is_what_the_models_segmentation_gives(samples: int, chunks: int) -> None:
    """The counts are those read from the model's own `_Segmentation` at these lengths (kernel 16, stride 8, K 250)."""
    assert sf.inter_chunks(samples) == chunks


@pytest.mark.logic
def test_the_limit_is_the_position_table_read_from_the_model() -> None:
    """`PositionalEncoding` of the model holds 2500 positions; the longest segment is then fixed."""
    assert sf.POSITION_LIMIT == 2_500 and sf.MAX_SEGMENT_SAMPLES == 2_499_007 - sf.MIN_INPUT_SAMPLES + 1


@pytest.mark.logic
def test_a_budget_of_zero_is_refused_as_no_positive_number() -> None:
    """Zero is no budget: refused for what it is, not for fitting no segment."""
    with pytest.raises(ValueError, match="above 0"):
        sf.check_memory_budget_gb(0.0)


def _separator(kernel: int = 16, stride: int = 8, chunk: int = 250) -> Any:  # noqa: ANN401 - a stand-in separator
    return SimpleNamespace(
        mods=SimpleNamespace(
            masknet=SimpleNamespace(K=chunk),
            encoder=SimpleNamespace(conv1d=SimpleNamespace(kernel_size=(kernel,), stride=(stride,))),
        )
    )


@pytest.mark.logic
@pytest.mark.parametrize("wrong", [{"kernel": 32}, {"stride": 4}, {"chunk": 100}])
def test_a_model_of_another_geometry_is_refused_at_load(wrong: dict[str, int]) -> None:
    """The limit is derived from the encoder's kernel and stride and the masknet's chunk length."""
    sf.check_geometry(_separator())
    with pytest.raises(ValueError, match="geometry"):
        sf.check_geometry(_separator(**wrong))


@pytest.mark.logic
def test_an_item_is_cut_at_the_segment_its_budget_allows() -> None:
    """A long item under a budget reaches the model in segments of exactly the budget's length, then the rest."""
    budget = sf.segment_memory_gb(1.0) * 1.001
    segment = sf.budget_segment_samples(budget)
    assert RATE - 20 < segment <= RATE + 20
    model = Recorder()
    [result] = _run([_item("a", _audio(3 * segment + 700))], model=model, segment_s=None, memory_budget_gb=budget)
    assert model.lengths == [segment, segment, segment, 700] and "outputs" in result


@pytest.mark.logic
def test_the_default_budget_sets_the_segment_when_neither_param_is_given() -> None:
    """With no `segment_s` and no budget the default budget decides the cuts."""
    segment = sf.budget_segment_samples(sf.DEFAULT_MEMORY_BUDGET_GB)
    model = Recorder()
    _run([_item("a", _audio(2 * segment + 100))], model=model, segment_s=None)
    assert model.lengths == [segment, segment, 100]
    assert sf.segment_samples(None, None) == segment
    assert sf.segment_memory_gb(segment / RATE) <= sf.DEFAULT_MEMORY_BUDGET_GB


@pytest.mark.logic
def test_segment_s_and_a_budget_together_are_refused_in_the_worker_and_at_plan_time() -> None:
    """Both set is ambiguous: no param is ignored, so it is an error naming both."""
    with pytest.raises(ValueError, match="segment_s.*memory_budget_gb"):
        _run([_item("a", _audio(1_000))], segment_s=5.0, memory_budget_gb=1.0)
    with pytest.raises(ValidationError, match="segment_s.*memory_budget_gb"):
        SepformerParams(segment_s=5.0, memory_budget_gb=1.0)
    assert SepformerParams(memory_budget_gb=1.0).segment_s is None
    assert SepformerParams(segment_s=5.0).memory_budget_gb is None


@pytest.mark.logic
@pytest.mark.parametrize("budget", [0.0, -1.0, float("nan"), float("inf"), "1", True])
def test_a_budget_that_is_no_positive_finite_number_is_refused(budget: Any) -> None:  # noqa: ANN401
    """`memory_budget_gb` is a finite number of gigabytes above zero, in the worker and at plan time."""
    with pytest.raises(ValueError, match="memory_budget_gb"):
        _run([_item("a", _audio(1_000))], segment_s=None, memory_budget_gb=budget)
    with pytest.raises(ValidationError, match="memory_budget_gb"):
        SepformerParams(memory_budget_gb=budget)


@pytest.mark.logic
def test_a_budget_that_fits_no_input_is_refused_at_plan_time() -> None:
    """A budget under the memory of the minimum segment fails when the params are built, not item by item."""
    with pytest.raises(ValidationError, match="memory_budget_gb"):
        SepformerParams(memory_budget_gb=1e-12)


@pytest.mark.logic
def test_segment_s_beyond_the_models_limit_is_refused_and_at_it_accepted() -> None:
    """The longest segment is the model's own limit; a `segment_s` over it fails before any work."""
    longest = sf.MAX_SEGMENT_SAMPLES / RATE
    assert SepformerParams(segment_s=longest).segment_s == longest
    with pytest.raises(ValidationError, match="segment_s"):
        SepformerParams(segment_s=longest + 1 / RATE)
    with pytest.raises(ValueError, match="segment_s"):
        _run([_item("a", _audio(1_000))], segment_s=longest + 1 / RATE)


@pytest.mark.logic
def test_a_recording_longer_than_the_limit_reaches_the_model_in_segments_within_it() -> None:
    """With a budget beyond any host's, every segment of a long item is within the model's position table."""
    model = Recorder()
    frames = 2 * sf.MAX_SEGMENT_SAMPLES + 7
    [result] = _run([_item("a", _audio(frames))], model=model, segment_s=None, memory_budget_gb=1e9)
    assert "outputs" in result and sum(model.lengths) == frames
    assert model.lengths == [sf.MAX_SEGMENT_SAMPLES, sf.MAX_SEGMENT_SAMPLES + 7]
    assert all(sf.inter_chunks(n) <= sf.POSITION_LIMIT for n in model.lengths)


@pytest.mark.logic
def test_the_same_budget_gives_the_same_audio_and_another_budget_another() -> None:
    """The enhancement is a function of the item and its budget: repeated it is equal, and the cuts decide it."""
    x = _signal(3 * RATE, seed=5)
    budget = sf.segment_memory_gb(1.0) * 1.001
    first = _enhanced(_run([_item("a", _audio(x))], segment_s=None, memory_budget_gb=budget)[0]).read()
    again = _enhanced(_run([_item("a", _audio(x))], segment_s=None, memory_budget_gb=budget)[0]).read()
    other = _enhanced(_run([_item("a", _audio(x))], segment_s=None, memory_budget_gb=budget * 3)[0]).read()
    assert numpy.array_equal(first, again) and not numpy.array_equal(first, other)


@pytest.mark.logic
def test_the_budget_and_segment_s_enter_the_call_identity() -> None:
    """Both change the result, so both are in the call identity: two budgets key differently, as do two segments."""
    task = REGISTRY.spec("audio.enhance")
    (backend,) = [b for b in REGISTRY.backends("audio.enhance") if b.name == "sepformer"]

    def digest(**params: Any) -> str:  # noqa: ANN401
        identity = call_identity(task, backend, params=task.params(), backend_params=backend.params(**params))
        return str(identity.digest())

    assert len({digest(memory_budget_gb=1.0), digest(memory_budget_gb=2.0), digest(segment_s=5.0), digest()}) == 4
    assert digest(memory_budget_gb=1.0) == digest(memory_budget_gb=1.0)


@pytest.mark.logic
def test_a_budget_cut_equals_the_same_segment_given_as_segment_s() -> None:
    """The budget only chooses the cut: its segment given as `segment_s` yields the same samples."""
    x = _signal(35_000, seed=9)
    budget = sf.segment_memory_gb(1.0) * 1.001
    segment = sf.budget_segment_samples(budget)
    by_budget = _enhanced(_run([_item("a", _audio(x))], segment_s=None, memory_budget_gb=budget)[0]).read()
    by_length = _enhanced(_run([_item("a", _audio(x))], segment_s=segment / RATE)[0]).read()
    assert numpy.array_equal(by_budget, by_length)


@pytest.mark.logic
def test_load_refuses_a_ref_an_unknown_key_and_both_stub_and_model() -> None:
    """A model loads by commit only; init takes its documented keys."""
    model = {"source": "hf", "id": sf.MODEL_ID, "identity": "main"}
    for init in ({"model": model}, {"stub": True, "bogus": 1}, {"stub": True, "model": model}, {}):
        with pytest.raises(ValueError):
            sf.load(init)


@pytest.mark.logic
def test_the_separator_loads_at_the_commit_from_the_snapshot_and_refuses_a_path_outside_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The load names the 40-hex commit, builds from the snapshot directory and refuses a path outside it."""
    snapshot, commit = "/cache/snap", "a" * 40
    seen: dict[str, Any] = {}

    class Separator:
        paths: dict[str, str] = {"encoder": f"{snapshot}/encoder.ckpt"}
        geometry = _separator().mods

        @classmethod
        def from_hparams(cls, **kwargs: Any) -> Any:  # noqa: ANN401 - the third-party signature
            seen["load"] = kwargs
            pretrainer = SimpleNamespace(paths=cls.paths)
            return SimpleNamespace(
                hparams=SimpleNamespace(pretrainer=pretrainer, num_spks=1),
                mods=cls.geometry,
                parameters=fake_parameters,
            )

    def snapshot_download(repo: str, revision: str) -> str:
        seen["download"] = (repo, revision)
        return snapshot

    for name, module in {
        "huggingface_hub": SimpleNamespace(snapshot_download=snapshot_download),
        "speechbrain": SimpleNamespace(),
        "speechbrain.inference": SimpleNamespace(),
        "speechbrain.inference.separation": SimpleNamespace(SepformerSeparation=Separator),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    model = {"source": "hf", "id": sf.MODEL_ID, "identity": commit}
    sf.Separator(model, "cpu", "float32")
    assert seen["download"] == (sf.MODEL_ID, commit)
    assert seen["load"]["source"] == snapshot and seen["load"]["run_opts"] == {"device": "cpu", "precision": "fp32"}
    assert "overrides" not in seen["load"]
    Separator.paths = {"encoder": f"{sf.MODEL_ID}/encoder.ckpt"}
    with pytest.raises(RuntimeError, match="outside the pinned snapshot"):
        sf.Separator(model, "cpu", "float32")
    Separator.paths = {"encoder": f"{snapshot}/encoder.ckpt"}
    Separator.geometry = _separator(stride=4).mods
    with pytest.raises(ValueError, match="geometry"):
        sf.Separator(model, "cpu", "float32")


@pytest.mark.logic
def test_a_separator_of_more_than_one_source_is_refused_at_load() -> None:
    """`audio.enhance` is one source: a separation checkpoint (two or three sources) is no enhancer."""
    with pytest.raises(ValueError, match="2 sources"):
        sf.check_sources(SimpleNamespace(hparams=SimpleNamespace(num_spks=2)))
    sf.check_sources(SimpleNamespace(hparams=SimpleNamespace(num_spks=1)))


@pytest.mark.logic
def test_the_separator_runs_its_model_once_per_segment_without_gradients() -> None:
    """One forward pass per segment on a `(1, n)` tensor; the one source axis is dropped."""
    torch = pytest.importorskip("torch")
    seen: list[tuple[int, ...]] = []

    class Inner:
        def separate_batch(self, mix: Any) -> Any:  # noqa: ANN401
            seen.append(tuple(mix.shape))
            assert not torch.is_grad_enabled()
            return (mix * 2).unsqueeze(-1)

    separator = sf.Separator.__new__(sf.Separator)
    separator.device, separator.separator = "cpu", Inner()
    out = separator.separate(_signal(100))
    assert seen == [(1, 100)] and out.shape == (100,) and out.dtype == numpy.float32


@pytest.mark.contract
def test_task_maps_audio_to_enhanced_and_residual() -> None:
    """`audio.enhance` reads one `Audio` and returns `enhanced` and, when asked, `residual`."""
    spec = REGISTRY.spec("audio.enhance")
    assert dict(spec.inputs) == {"audio": "Audio"}
    assert dict(spec.outputs) == {"enhanced": "Audio", "residual": "Audio"}
    assert list(spec.params.model_fields) == ["with_residual"]
    assert spec.params.model_fields["with_residual"].default is False


@pytest.mark.contract
def test_backend_serves_the_sepformer_model_and_declares_its_isolated_env() -> None:
    """One isolated backend `sepformer` over the catalogue's default `audio.enhance` model."""
    (spec,) = [b for b in REGISTRY.backends("audio.enhance") if b.name == "sepformer"]
    assert spec.version == "3"
    assert spec.models == (sf.MODEL_ID,) and spec.batch_invariant and spec.min_input_ns == sf.MIN_INPUT_NS
    assert spec.env.kind == "isolated" and spec.env.name == "speechbrain" and spec.worker in spec.worker_sources
    assert spec.devices == ("cuda", "cpu")
    entry = CATALOGUE.entry(sf.MODEL_ID)
    assert list(entry.backends) == ["sepformer"] and list(entry.stacks) == [spec.stack]
    assert CATALOGUE.default("audio.enhance").id == sf.MODEL_ID
    placed = resolve_execution(
        REGISTRY.spec("audio.enhance"), entry, ExecutionProfile.load(), HOST, REGISTRY, CATALOGUE
    )
    assert placed.backend.name == "sepformer"


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("audio.enhance::", "sepformer::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract, the worker running on its load stub."""
    case()


@pytest.mark.env
@pytest.mark.model
def test_content_fault_isolated_with_real_weights(real_worker: RealWorkers) -> None:
    """On the pinned model, in its env, a content fault leaves batch-mates' audio unchanged."""
    items = [_item(i, _audio(16_000 + 1_000 * n, seed=n)) for n, i in enumerate("abc")]
    worker = real_worker("audio.enhance", "sepformer")
    clean = worker.run(items, PARAMS)
    faulted = worker.run(items, {**PARAMS, FAULT_KEY: {"fail_items": ["b"]}})
    assert all("outputs" in r for r in clean) and faulted[1]["error"]["fault"] is FaultClass.CONTENT
    assert numpy.array_equal(_enhanced(faulted[0]).read(), _enhanced(clean[0]).read())
    assert numpy.array_equal(_enhanced(faulted[2]).read(), _enhanced(clean[2]).read())


@pytest.mark.limits
@pytest.mark.model
def test_edge_inputs_with_real_weights(real_worker: RealWorkers) -> None:
    """The minimum, one past it, silence, clipping and an item in three segments give audio of the input's length."""
    worker = real_worker("audio.enhance", "sepformer")
    cases = {
        "minimum": _audio(sf.MIN_INPUT_SAMPLES),
        "one-past": _audio(sf.MIN_INPUT_SAMPLES + 1),
        "silence": _audio(numpy.zeros(RATE, dtype=numpy.float32)),
        "clipping": _audio(_signal(2 * RATE, gain=40.0)),
        "segments": _audio(25 * RATE),
    }
    params = {"backend_params": {**DEFAULTS, "segment_s": 10.0}}
    for name, audio in cases.items():
        [result] = worker.run([_item(name, audio)], params)
        assert "outputs" in result, (name, result.get("error"))
        out = _enhanced(result)
        samples = out.read()
        assert out.frames == audio.frames and numpy.isfinite(samples).all(), name
        assert numpy.abs(samples).max() <= numpy.abs(audio.read()).max() * (1 + 1e-6), name
    assert not _enhanced(worker.run([_item("s", cases["silence"])], params)[0]).read().any()


@pytest.mark.limits
@pytest.mark.gpu
@pytest.mark.model
def test_cuda_peak_of_one_segment_with_real_weights(
    real_worker: RealWorkers, record_property: Callable[[str, object], None]
) -> None:
    """One segment of 5 to 60 s reports its device peak and the bytes allocated after it, the loaded model.

    The peak above the loaded model never exceeds the modelled memory of the segment.
    """
    worker = real_worker("audio.enhance", "sepformer")
    peaks = []
    for seconds in (5, 10, 15, 16, 20, 30, 45, 60):
        params = {"backend_params": {**DEFAULTS, "segment_s": float(seconds)}}
        with request_reports.collected() as reports:
            [result] = worker.run([_item(f"{seconds}s", _audio(seconds * RATE))], params)
        assert "outputs" in result, result.get("error")
        assert reports[-1].device is not None, "the worker reported no device peak"
        peak, allocated = reports[-1].device
        record_property(f"peak_bytes_{seconds}s", peak)
        record_property(f"allocated_bytes_{seconds}s", allocated)
        assert peak - allocated <= sf.segment_memory_gb(seconds) * 1e9, seconds
        peaks.append(peak)
    assert peaks == sorted(peaks)


@pytest.mark.limits
@pytest.mark.model
@pytest.mark.parametrize("seconds", [5, 10, 20, 30, 45, 60])
def test_cpu_peak_of_one_segment_with_real_weights(
    seconds: int, site_profile: Callable[..., Any], record_property: Callable[[str, object], None]
) -> None:
    """One CPU `separate()` call in the env interpreter peaks, above the loaded model, within the modelled memory."""
    (spec,) = [b for b in REGISTRY.backends("audio.enhance") if b.name == "sepformer"]
    interpreter = PACKAGED.open_env(spec, site_profile(), "cpu").python
    script = Path(__file__).parents[6] / "benchmarks" / "sepformer_peak.py"
    revision = CATALOGUE.entry(sf.MODEL_ID).revision
    run = subprocess.run(
        [str(interpreter), str(script), sf.MODEL_ID, revision, str(seconds)],
        capture_output=True,
        text=True,
        timeout=PEAK_RUN_CAP_S,
        check=False,
    )
    assert run.returncode == 0, run.stderr[-2000:]
    peak_gb = json.loads(run.stdout.splitlines()[-1])["above_bytes"] / 1e9
    record_property(f"cpu_peak_gb_{seconds}s", peak_gb)
    assert peak_gb <= sf.segment_memory_gb(seconds), (seconds, peak_gb, platform.platform())


@pytest.mark.limits
@pytest.mark.model
def test_a_budget_cuts_a_long_item_with_real_weights(real_worker: RealWorkers) -> None:
    """On the pinned model a 12 s item under a 0.5 GB budget (segments of about 2.7 s) keeps its length and peak."""
    worker = real_worker("audio.enhance", "sepformer")
    audio = _audio(12 * RATE)
    [result] = worker.run(
        [_item("a", audio)], {"backend_params": {**DEFAULTS, "segment_s": None, "memory_budget_gb": 0.5}}
    )
    assert "outputs" in result, result.get("error")
    out = _enhanced(result).read()
    assert out.shape == audio.read().shape and numpy.isfinite(out).all()
    assert numpy.abs(out).max() <= numpy.abs(audio.read()).max() * (1 + 1e-6)
