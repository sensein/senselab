"""`signal.regularize`: an irregularly timed recording on a regular grid, and the gaps its samples never covered."""

from typing import Any

import numpy
import pytest
from pydantic import ValidationError
from senselab.signal.tasks import regularize
from senselab.signal.tasks import series as series_helpers
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Accelerometry, ChannelInfo, IrregularGroup, Recording, RegularGroup
from senselab_core.kernel.time import TimeAnchor, TimeMap
from senselab_core.kernel.wire import wire_form
from senselab_core.runtime.execution.outputs import presented
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.clock_samples import stored_clocks
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.signal_samples import Refused, Run
from senselab_worker.faults import ContentFault, UnsupportedInput

LOCK_RECORDS = packaged_lock_records("senselab")
NS = 1_000_000_000


ABSOLUTE_NS = 1_700_000_000_000_000_000


def _recording(times_s: Any, data: Any, absolute_start_ns: int | None = None, kind: str = "accel") -> Recording:  # noqa: ANN401
    """Return a recording on clock `device` of one irregular group of `data` `(channels, samples)` at `times_s`."""
    values = numpy.atleast_2d(numpy.asarray(data, dtype=numpy.float64))
    units = "g" if kind == "accel" else "bpm"
    channels = tuple(ChannelInfo(name=f"c{i}", type=kind, units=units) for i in range(values.shape[0]))
    group = IrregularGroup(
        channels=channels, timestamps_ns=numpy.round(numpy.asarray(times_s) * NS).astype(numpy.int64), data=values
    )
    return Recording(
        groups={"motion": group}, anchor=TimeAnchor(clock_id="device", absolute_start_ns=absolute_start_ns)
    )


def _regularize(run: Run, recording: Recording, **params: Any) -> tuple[Accelerometry, Intervals]:  # noqa: ANN401
    out = run(regularize, {"rate": 10.0, "max_gap_s": 0.5, **params}, recording=recording)
    assert isinstance(out["regular"], Accelerometry) and isinstance(out["gaps"], Intervals)
    return out["regular"], out["gaps"]


def _rows(found: Intervals) -> list[tuple[int, int]]:
    return list(zip(found.start_ns.tolist(), found.end_ns.tolist(), strict=True))


@pytest.mark.logic
def test_samples_are_linear_on_a_grid_that_starts_at_the_first_timestamp(run: Run) -> None:
    """A ramp sampled unevenly lands on the 10 Hz grid from its first timestamp, at its own values."""
    times = numpy.array([2.00, 2.03, 2.21, 2.30, 2.52, 2.71, 3.00])
    regular, gaps = _regularize(run, _recording(times, 10 * (times - 2.0)))
    assert regular.sampling_rate == 10.0 and len(regular.channels) == 1
    assert regular.read()[0].tolist() == pytest.approx([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], abs=1e-5)
    assert len(gaps.start_ns) == 0


@pytest.mark.logic
def test_regularize_never_zero_fills(run: Run) -> None:
    """A stretch with no samples reads the line across it and is named in `gaps`; no sample of it reads 0."""
    times = numpy.concatenate([numpy.arange(0, 2, 0.1), numpy.arange(5, 8, 0.1)])
    data = numpy.full(times.size, 1.0)
    regular, gaps = _regularize(run, _recording(times, data), rate=10.0, max_gap_s=0.5)
    samples = regular.read()[0]
    assert samples.shape == (80,) and (samples == 1.0).all()
    assert _rows(gaps) == [(1_900_000_000, 5_000_000_000)] and gaps.label.tolist() == [0]
    assert gaps.clock_id == series_helpers.clock_of(regular)


@pytest.mark.logic
def test_a_stretch_within_max_gap_is_interpolated_and_not_recorded(run: Run) -> None:
    """A stretch of 0.5 s is no gap under `max_gap_s` 0.5, and is one under 0.3."""
    times = numpy.concatenate([numpy.arange(0, 1, 0.1), numpy.arange(1.4, 3, 0.1)])
    _, short = _regularize(run, _recording(times, numpy.ones(times.size)), max_gap_s=0.5)
    assert len(short.start_ns) == 0
    _, long = _regularize(run, _recording(times, numpy.ones(times.size)), max_gap_s=0.3)
    assert _rows(long) == [(900_000_000, 1_400_000_000)]


@pytest.mark.logic
def test_a_nan_is_a_missing_sample_of_its_channel_only(run: Run) -> None:
    """A channel's NaN stretch is that channel's gap, labelled by its index, and the other channel is whole."""
    times = numpy.arange(0, 6, 0.1)
    data = numpy.vstack([numpy.ones(times.size), numpy.full(times.size, 2.0), numpy.full(times.size, 3.0)])
    data[1, 20:40] = numpy.nan
    regular, gaps = _regularize(run, _recording(times, data), max_gap_s=0.5)
    assert numpy.allclose(regular.read(), numpy.vstack([numpy.ones(60), numpy.full(60, 2.0), numpy.full(60, 3.0)]))
    assert _rows(gaps) == [(1_900_000_000, 4_000_000_000)] and gaps.label.tolist() == [1]


@pytest.mark.logic
def test_the_gaps_at_the_ends_of_one_channel_are_recorded(run: Run) -> None:
    """A channel whose first and last samples are missing has a gap to the grid's start and one to its end."""
    times = numpy.arange(0, 6, 0.1)
    data = numpy.vstack([numpy.ones(times.size), numpy.full(times.size, 2.0), numpy.full(times.size, 3.0)])
    data[1, :10] = numpy.nan
    data[1, 50:] = numpy.nan
    regular, gaps = _regularize(run, _recording(times, data), max_gap_s=0.5)
    assert regular.read()[1].tolist() == pytest.approx([2.0] * 60)
    assert _rows(gaps) == [(0, 1_000_000_000), (4_900_000_000, 5_900_000_000)] and gaps.label.tolist() == [1, 1]


@pytest.mark.logic
def test_the_regular_series_keeps_the_recordings_origin_and_its_map_to_the_clock(run: Run) -> None:
    """A recording on clock `device` whose first sample is at 3600 s gives a series whose zero is 3600 s on."""
    times = 3600.0 + numpy.arange(0, 5, 0.1)
    out = run(
        regularize, {"rate": 10.0, "max_gap_s": 0.5}, recording=_recording(times, numpy.ones(times.size), ABSOLUTE_NS)
    )
    regular, gaps, timemap = out["regular"], out["gaps"], out["timemap"]
    assert isinstance(regular, Accelerometry) and isinstance(timemap, TimeMap)
    assert regular.anchor.absolute_start_ns == ABSOLUTE_NS + 3600 * NS
    assert (timemap.source, timemap.target) == (regular.anchor.clock_id, "device")
    assert timemap.map(0) == 3600 * NS and timemap.map(2 * NS) == 3602 * NS and timemap.uncertainty_ns == 0
    assert gaps.clock_id == regular.anchor.clock_id


@pytest.mark.logic
def test_an_unknown_absolute_start_stays_unknown(run: Run) -> None:
    """A recording with no absolute start gives a series with none, and the map still relates its clock to `device`."""
    times = 3600.0 + numpy.arange(0, 5, 0.1)
    out = run(regularize, {"rate": 10.0, "max_gap_s": 0.5}, recording=_recording(times, numpy.ones(times.size)))
    assert out["regular"].anchor.absolute_start_ns is None and out["timemap"].offset_ns == 3600 * NS


@pytest.mark.logic
def test_channels_no_regular_recording_type_holds_are_refused(refused: Refused) -> None:
    """Heart-rate channels have no regular recording type yet: the output could not keep its clock, so it is refused."""
    times = numpy.arange(0, 5, 0.1)
    error = refused(
        regularize,
        {"rate": 10.0, "max_gap_s": 0.5},
        recording=_recording(times, numpy.ones(times.size), kind="hr"),
    )
    assert isinstance(error, UnsupportedInput) and "hr" in str(error)


@pytest.mark.logic
def test_a_channel_with_no_sample_at_all_is_refused(refused: Refused) -> None:
    """A channel that is NaN throughout has nothing to put on a grid."""
    times = numpy.arange(0, 3, 0.1)
    data = numpy.vstack([numpy.ones(times.size), numpy.full(times.size, numpy.nan), numpy.ones(times.size)])
    error = refused(regularize, {"rate": 10.0, "max_gap_s": 0.5}, recording=_recording(times, data))
    assert isinstance(error, ContentFault) and "c1" in str(error)


@pytest.mark.logic
def test_a_recording_without_one_irregular_group_is_refused(refused: Refused) -> None:
    """A regular recording is already regular, and several groups are not one series."""
    regular = Recording(
        groups={
            "a": RegularGroup(
                channels=(ChannelInfo(name="x", type="accel", units="g"),),
                sampling_rate=10.0,
                data=numpy.zeros((1, 20), dtype=numpy.float32),
            )
        },
        anchor=TimeAnchor(clock_id="device", absolute_start_ns=None),
    )
    assert isinstance(refused(regularize, {"rate": 10.0, "max_gap_s": 0.5}, recording=regular), UnsupportedInput)


@pytest.mark.logic
def test_params_name_a_rate_and_a_longest_gap() -> None:
    """The rate is positive and the longest gap non-negative; neither has a default."""
    for bad in ({"max_gap_s": 0.5}, {"rate": 10.0}, {"rate": 0.0, "max_gap_s": 0.5}, {"rate": 10.0, "max_gap_s": -1.0}):
        with pytest.raises(ValidationError):
            regularize.RegularizeParams.model_validate(bad)


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("signal.regularize::", "signal.regularize/numpy::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()


@pytest.mark.logic
def test_a_stored_regularized_series_holds_no_absolute_start_and_records_its_offset() -> None:
    """The series starts at the first timestamp: stored with no start, that offset recorded as a fact."""
    recording = _recording([3600.0, 3600.5, 3601.0], [1.0, 2.0, 3.0], absolute_start_ns=7)
    seen = presented(recording, {})
    assert isinstance(seen, Recording)
    item = {"id": "a", "inputs": {"recording": wire_form(seen)}}
    [result] = regularize.handle(None, [item], {"rate": 10.0, "max_gap_s": 0.5, "backend_params": {}})
    starts, clocks = stored_clocks(REGISTRY.spec("signal.regularize"), result["outputs"], recording.identity)
    assert starts == [] and clocks["regular"][0].origin == (recording.identity, 3600 * NS)
