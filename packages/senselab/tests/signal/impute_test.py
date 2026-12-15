"""`signal.impute`: the samples of a series inside its gaps, filled from their neighbours, and a record of what was."""

from typing import Any

import numpy
import pytest
from pydantic import ValidationError
from senselab.signal.tasks import impute
from senselab.signal.tasks import series as series_helpers
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Accelerometry, ChannelInfo, RegularGroup
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.signal_samples import Refused, Run
from senselab_worker.faults import ContentFault

LOCK_RECORDS = packaged_lock_records("senselab")
RATE = 10.0
STEP_NS = 100_000_000
PARAMS = {"method": "linear", "max_gap_s": 1.0}


def _group(values: Any, channels: int = 1) -> RegularGroup:  # noqa: ANN401
    data = numpy.asarray(values, dtype=numpy.float32).reshape(channels, -1)
    info = tuple(ChannelInfo(name=f"c{i}", type="accel", units="g") for i in range(channels))
    return RegularGroup(channels=info, sampling_rate=RATE, data=data)


def _gaps(
    source: Any,  # noqa: ANN401 - a series
    spans: list[tuple[int, int]],
    labels: list[int] | None = None,
    clock: str | None = None,
) -> Intervals:
    """Return `spans`, in samples of `source`, as intervals on its clock."""
    return Intervals(
        start_ns=[a * STEP_NS for a, _ in spans],
        end_ns=[b * STEP_NS for _, b in spans],
        label=labels if labels is not None else list(range(len(spans))),
        clock_id=clock or series_helpers.clock_of(source),
        time_step_ns=STEP_NS,
    )


def _impute(run: Run, source: Any, gaps: Intervals, **params: Any) -> tuple[Any, Intervals]:  # noqa: ANN401
    out = run(impute, {**PARAMS, **params}, series=source, gaps=gaps)
    assert isinstance(out["filled"], Intervals)
    return out["imputed"], out["filled"]


def _rows(found: Intervals) -> list[tuple[int, int]]:
    return list(zip(found.start_ns.tolist(), found.end_ns.tolist(), strict=True))


@pytest.mark.logic
def test_impute_records_what_was_imputed(run: Run) -> None:
    """Two gaps, one within `max_gap_s` and one past it: only the first is filled, and the record names exactly it."""
    values = numpy.arange(40, dtype=numpy.float32)
    values[5:8] = 0.0
    values[15:30] = 0.0
    source = _group(values)
    filled_series, filled = _impute(run, source, _gaps(source, [(5, 8), (15, 30)]), max_gap_s=0.5)
    assert _rows(filled) == [(5 * STEP_NS, 8 * STEP_NS)]
    assert filled.clock_id == series_helpers.clock_of(source) and filled.time_step_ns == STEP_NS
    out = filled_series.read()[0]
    assert out[5:8].tolist() == [5.0, 6.0, 7.0] and (out[15:30] == 0.0).all()


@pytest.mark.logic
def test_linear_joins_the_neighbours_and_hold_repeats_the_last(run: Run) -> None:
    """The samples either side of a gap are 2 and 10: linear steps between them, hold keeps 2."""
    source = _group([1, 2, -9, -9, -9, 10, 11])
    gaps = _gaps(source, [(2, 5)])
    linear, _ = _impute(run, source, gaps, method="linear")
    held, _ = _impute(run, source, gaps, method="hold")
    assert linear.read()[0].tolist() == [1, 2, 4, 6, 8, 10, 11]
    assert held.read()[0].tolist() == [1, 2, 2, 2, 2, 10, 11]


@pytest.mark.logic
def test_a_gap_without_the_neighbours_its_method_reads_is_not_filled(run: Run) -> None:
    """A gap at the start has nothing before it, one at the end nothing after: linear fills neither, hold the end."""
    values = [-9, -9, 3, 4, 5, -9]
    source = _group(values)
    gaps = _gaps(source, [(0, 2), (5, 6)])
    linear, linear_filled = _impute(run, source, gaps, method="linear")
    held, held_filled = _impute(run, source, gaps, method="hold")
    assert linear.read()[0].tolist() == values and len(linear_filled.start_ns) == 0
    assert held.read()[0].tolist() == [-9, -9, 3, 4, 5, 5] and _rows(held_filled) == [(5 * STEP_NS, 6 * STEP_NS)]


@pytest.mark.logic
@pytest.mark.parametrize("spans", [[(2, 4), (4, 6)], [(2, 5), (3, 6)], [(2, 4), (4, 6), (3, 5)]])
def test_touching_and_overlapping_gaps_are_one_gap(run: Run, spans: list[tuple[int, int]]) -> None:
    """Gaps that touch or overlap are filled as one, and the one's length is what `max_gap_s` bounds."""
    source = _group([0, 1, -9, -9, -9, -9, 6, 7])
    out, filled = _impute(run, source, _gaps(source, spans), max_gap_s=0.4)
    assert _rows(filled) == [(2 * STEP_NS, 6 * STEP_NS)]
    assert out.read()[0].tolist() == [0, 1, 2, 3, 4, 5, 6, 7]


@pytest.mark.logic
def test_without_by_channel_the_filled_intervals_are_numbered_in_order(run: Run) -> None:
    """Gaps in every channel have no channel to label: the intervals of `filled` are numbered, not all 0."""
    source = _group([0, -9, 2, 3, -9, 5, 6, -9, 8])
    _, filled = _impute(run, source, _gaps(source, [(1, 2), (4, 5), (7, 8)]))
    assert filled.label.tolist() == [0, 1, 2]


@pytest.mark.logic
def test_by_channel_a_gap_belongs_to_the_channel_its_label_names(run: Run) -> None:
    """With `by_channel` a label is a channel index and the others keep their samples; without, all are filled."""
    source = _group([[0, 1, -9, 3, 4], [0, 10, -9, 30, 40]], channels=2)
    gaps = _gaps(source, [(2, 3)], labels=[1])
    one, filled = _impute(run, source, gaps, by_channel=True)
    assert one.read().tolist() == [[0, 1, -9, 3, 4], [0, 10, 20, 30, 40]] and filled.label.tolist() == [1]
    both, _ = _impute(run, source, gaps)
    assert both.read().tolist() == [[0, 1, 2, 3, 4], [0, 10, 20, 30, 40]]


@pytest.mark.logic
def test_a_label_that_is_no_channel_is_refused_by_channel(refused: Refused) -> None:
    """A gap labelled 3 on a two-channel series has no channel to fill."""
    source = _group(numpy.zeros((2, 8)), channels=2)
    error = refused(impute, {**PARAMS, "by_channel": True}, series=source, gaps=_gaps(source, [(2, 3)], labels=[3]))
    assert isinstance(error, ContentFault) and "channel" in str(error)


@pytest.mark.logic
def test_gaps_on_another_clock_or_past_the_series_are_refused(refused: Refused) -> None:
    """A recording's gaps are on its clock; a gap on another, or ending after the last sample, is a content fault."""
    recording = Accelerometry.from_group(_group(numpy.arange(8)))
    elsewhere = _gaps(recording, [(2, 4)], clock="elsewhere")
    assert isinstance(refused(impute, PARAMS, series=recording, gaps=elsewhere), ContentFault)
    beyond = _gaps(recording, [(2, 12)])
    assert isinstance(refused(impute, PARAMS, series=recording, gaps=beyond), ContentFault)


@pytest.mark.logic
def test_the_result_keeps_the_class_of_its_series(run: Run) -> None:
    """An accelerometry recording comes back as accelerometry, on its own clock."""
    source = Accelerometry.from_group(_group(numpy.arange(24)))
    out, _ = _impute(run, source, _gaps(source, [(3, 5)]), method="hold")
    assert type(out) is type(source) and out.anchor == source.anchor


@pytest.mark.logic
def test_params_name_a_method_and_a_longest_gap() -> None:
    """The method is `linear` or `hold` and the longest gap a non-negative duration; neither has a default."""
    for bad in ({"method": "spline", "max_gap_s": 1.0}, {"method": "linear"}, {"method": "linear", "max_gap_s": -1.0}):
        with pytest.raises(ValidationError):
            impute.ImputeParams.model_validate(bad)


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("signal.impute::", "signal.impute/numpy::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()
