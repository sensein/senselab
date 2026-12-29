"""`signal.mix`: recordings of one channel each, times their gains, summed into one channel and never scaled down."""

from pathlib import Path
from typing import Any

import numpy
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from senselab._api.call import task_spec
from senselab.signal.tasks import mix as mx
from senselab_core.kernel.content import input_identity
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Accelerometry, Audio, RegularGroup
from senselab_core.runtime.execution.ancestry import EntryNode, SourceNode
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.signal_samples import Refused, Run
from senselab_core.testing.synth import accelerometry
from senselab_worker.faults import ContentFault, UnsupportedInput

import senselab as sl

LOCK_RECORDS = packaged_lock_records("senselab")
RATE = 1000.0


def _audio(*channels: list[float]) -> Audio:
    return Audio.from_array(numpy.array(channels, dtype=numpy.float32), RATE)


def _one_axis(axis: int) -> Accelerometry:
    whole = accelerometry(0.1, 50.0)
    group = RegularGroup(
        channels=(whole.channels[axis],), sampling_rate=whole.sampling_rate, data=whole.read()[axis : axis + 1]
    )
    return Accelerometry.from_group(group)


@pytest.mark.logic
def test_each_series_counts_times_its_gain(run: Run) -> None:
    """0.5 and 0.25 with the gains 1 and -2 give 0, in one channel that names what it was made from."""
    given = [_audio([0.5, 0.25]), _audio([0.25, 0.25])]
    out = run(mx, {"gains": [1.0, -2.0]}, series=given)["mixed"]
    assert out.read().tolist() == [[0.0, -0.25]]
    [channel] = out.channels
    assert (channel.name, channel.type, channel.units, channel.reference) == ("mix", "audio", "FS", "mix(0:ch0,1:ch0)")
    assert isinstance(out, Audio) and out.anchor == given[0].anchor


@pytest.mark.logic
def test_a_sum_above_full_scale_is_kept(run: Run) -> None:
    """Without gains each counts once: 0.75 and 0.75 are 1.5."""
    assert run(mx, {}, series=[_audio([0.75]), _audio([0.75])])["mixed"].read().tolist() == [[1.5]]


@pytest.mark.contract
def test_a_sum_above_full_scale_is_measured_and_not_written_unseen(tmp_path: Path) -> None:
    """The store keeps 1.5, `signal.qc` gives the share above full scale, and a file is refused until told how."""
    with sl.use(store=tmp_path / "store"):
        mixed = sl.signal.mix([_audio([0.75, 0.25] * 500)] * 2).outputs["mixed"]
        assert isinstance(mixed, Audio) and mixed.read()[0, :2].tolist() == [1.5, 0.5]
        measures = sl.signal.qc(mixed).outputs["measures"]
        assert isinstance(measures, Intervals) and measures.values is not None
        assert dict(zip(measures.value_names, measures.values[0], strict=True))["mix.out_of_range_fraction"] == 0.5
        with pytest.raises(ValueError, match="50% of the samples .* above full scale"):
            sl.write_audio(mixed, tmp_path / "mix.flac")
        assert sl.write_audio(mixed, tmp_path / "mix.flac", out_of_range="normalize").gain == pytest.approx(1 / 1.5)


@pytest.mark.logic
def test_other_signals_than_sound_are_mixed(run: Run) -> None:
    """One axis of an accelerometer keeps its class, type and units."""
    axis = _one_axis(0)
    out = run(mx, {"gains": [1.0, 1.0]}, series=[axis, axis])["mixed"]
    assert isinstance(out, Accelerometry) and out.channels[0].units == axis.channels[0].units
    numpy.testing.assert_allclose(out.read(), 2 * axis.read(), rtol=1e-6)


@pytest.mark.logic
@pytest.mark.parametrize(
    ("series", "gains", "kind", "said"),
    [
        ([_audio([1]), _audio([1], [1])], None, UnsupportedInput, "series 1 has 2; take their mean, or one of them"),
        ([_audio([1]), _audio([1])], [1.0], ContentFault, "gains has 1 value for 2 series"),
        ([_audio([1])], [], ContentFault, "gains has 0 values for 1 series"),
        ([_audio([1]), _audio([1, 2])], None, ContentFault, "signal.pad"),
        ([], None, ContentFault, "no series"),
    ],
    ids=["stereo", "gains", "no-gain", "length", "none"],
)
def test_what_cannot_be_summed_is_refused(
    refused: Refused, series: list[Any], gains: list[float] | None, kind: type, said: str
) -> None:
    """The refusal names the setting or the position in the list."""
    error = refused(mx, {"gains": gains}, series=series)
    assert isinstance(error, kind) and said in str(error), error


@pytest.mark.logic
def test_series_of_other_units_are_refused(refused: Refused) -> None:
    """Sound and acceleration have no sum."""
    axis = _one_axis(0)
    sound = Audio.from_array(numpy.zeros((1, axis.frames), numpy.float32), axis.sampling_rate)
    assert "series 1 is accel" in str(refused(mx, {}, series=[sound, axis]))


@pytest.mark.logic
@pytest.mark.parametrize("gain", [float("inf"), float("nan")])
def test_a_gain_that_is_no_number_is_refused_by_name(gain: float) -> None:
    """The error names `gains`."""
    with pytest.raises(ValidationError, match="gains"):
        mx.MixParams.model_validate({"gains": [gain]})


@pytest.mark.logic
@settings(max_examples=40)
@given(seed=st.integers(0, 2**16), gains=st.lists(st.floats(-2, 2), min_size=1, max_size=4))
def test_the_sum_is_the_float64_sum_to_the_nearest_float32(seed: int, gains: list[float]) -> None:
    """The order of the sum changes no sample by more than its last bit."""
    parts = numpy.random.default_rng(seed).uniform(-1, 1, (len(gains), 12)).astype(numpy.float32)
    mixed = mx.mix([_audio(p.tolist()) for p in parts], gains)
    numpy.testing.assert_allclose(mixed.read()[0], numpy.asarray(gains) @ parts.astype(float), rtol=2e-7, atol=1e-15)


@pytest.mark.contract
def test_the_lineage_names_every_recording_in_the_order_given(tmp_path: Path) -> None:
    """The mix was made from both, by position."""
    given = [_audio([0.1] * 100), _audio([0.2] * 100)]
    with sl.use(store=tmp_path / "store"):
        top, *sources = sl.signal.mix(given, gains=(1.0, 0.5)).lineage().nodes
    assert isinstance(top, EntryNode) and [(e.port, e.position) for e in top.inputs] == [("series", 0), ("series", 1)]
    assert [s.identity for s in sources if isinstance(s, SourceNode)] == [input_identity(one) for one in given]


@pytest.mark.logic
def test_an_absent_recording_cannot_be_dropped_before_it() -> None:
    """The gains are given by position, which a dropped recording would shift."""
    assert "by position" in (task_spec("signal.mix").drop_refusal("series") or "")


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("signal.mix::", "signal.mix/numpy::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()
