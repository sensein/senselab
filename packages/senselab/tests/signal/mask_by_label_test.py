"""`signal.mask_by_label`: one channel per label of a series, under a smooth mask of the label's spans."""

from typing import Any

import numpy
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from senselab.signal.tasks import mask_by_label as mask
from senselab.signal.tasks import series
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.signal_samples import Refused, Run
from senselab_core.testing.synth import accelerometry
from senselab_worker.faults import ContentFault, UnsupportedInput

RATE = 1000
RAMP_S = 0.01
RAMP = 10
Row = tuple[Any, float, float]


def _ones(channels: int = 1, frames: int = 1000) -> Audio:
    """Return a recording of ones, whose masked channels are the masks themselves."""
    return Audio.from_array(numpy.ones((channels, frames), dtype=numpy.float32), RATE)


def _spans(source: Any, *rows: Row) -> Intervals:  # noqa: ANN401 - a recording
    """Return spans on the clock of `source` from rows `(label, start_s, end_s)`."""
    return Intervals(
        start_ns=numpy.array([round(r[1] * 1e9) for r in rows], dtype=numpy.int64),
        end_ns=numpy.array([round(r[2] * 1e9) for r in rows], dtype=numpy.int64),
        label=numpy.array([r[0] for r in rows], dtype=None if rows else str),
        clock_id=source.anchor.clock_id,
        time_step_ns=1,
    )


def _masks(run: Run, *rows: Row, **params: Any) -> tuple[tuple[str, ...], numpy.ndarray]:  # noqa: ANN401
    """Return the channel names and samples of a recording of ones masked by `rows`."""
    source = _ones()
    out = run(mask, {"ramp_s": RAMP_S, **params}, series=source, spans=_spans(source, *rows))["masked"]
    assert type(out) is Audio and out.anchor == source.anchor and out.sampling_rate == RATE
    return tuple(c.name for c in out.channels), numpy.asarray(out.read())


@pytest.mark.logic
def test_each_channel_is_the_series_inside_its_label_s_spans_and_ramps_out_of_them(run: Run) -> None:
    """A mask is 1 in a span, falls by a raised cosine over the ramp on both sides and is 0 beyond it."""
    names, x = _masks(run, ("a", 0.1, 0.3), ("b", 0.5, 0.8))
    assert names == ("a", "b") and x.shape == (2, 1000)
    ramp = 0.5 - 0.5 * numpy.cos(numpy.pi * numpy.arange(1, RAMP + 1) / (RAMP + 1))
    for channel, (first, stop) in enumerate(((100, 300), (500, 800))):
        assert (x[channel, first:stop] == 1).all()
        assert numpy.allclose(x[channel, first - RAMP : first], ramp, atol=1e-6)
        assert numpy.allclose(x[channel, stop : stop + RAMP], ramp[::-1], atol=1e-6)
        assert not x[channel, : first - RAMP].any() and not x[channel, stop + RAMP :].any()


@pytest.mark.logic
@pytest.mark.parametrize("speakers", [1, 3, 5])
def test_every_label_has_a_channel_in_order_of_its_first_span(run: Run, speakers: int) -> None:
    """Any number of labels is masked: each channel is its own label's spans, whatever order the rows come in."""
    rows: list[Row] = [(f"s{speakers - k}", 0.15 * k, 0.15 * k + 0.1) for k in range(speakers)]
    names, x = _masks(run, *reversed(rows), ramp_s=0)
    assert names == tuple(label for label, _, _ in rows)
    at = numpy.arange(1000)
    want = [(at >= round(start * RATE)) & (at < round(end * RATE)) for _, start, end in rows]
    assert numpy.array_equal(x, numpy.array(want, dtype=numpy.float32))


@pytest.mark.logic
def test_overlapped_spans_keep_the_series_in_every_channel(run: Run) -> None:
    """Where three labels overlap each channel holds the whole series: a mask separates nothing inside a span."""
    _, x = _masks(run, ("a", 0.1, 0.4), ("b", 0.3, 0.6), ("c", 0.2, 0.5))
    assert (x[:, 300:400] == 1).all()


@pytest.mark.logic
def test_top_k_keeps_the_labels_with_the_longest_spans_in_order_of_their_first(run: Run) -> None:
    """A label with less time than the `top_k` longest is left out; more than there are keeps them all."""
    rows: list[Row] = [("late", 0.5, 0.95), ("short", 0.0, 0.05), ("early", 0.1, 0.3)]
    assert _masks(run, *rows, top_k=2)[0] == ("early", "late")
    assert _masks(run, *rows, top_k=9)[0] == ("short", "early", "late")


@pytest.mark.logic
def test_given_labels_choose_the_channels_and_their_order(run: Run) -> None:
    """`labels` names the channels in the order given."""
    names, x = _masks(run, ("a", 0.0, 0.4), ("b", 0.4, 0.8), ("c", 0.8, 0.9), labels=["c", "a"])
    assert names == ("c", "a") and x[0, 850] == 1 and x[1, 200] == 1


@pytest.mark.logic
def test_integer_labels_name_channels_by_their_digits(run: Run) -> None:
    """Spans labelled by integers give channels named by the same digits."""
    assert _masks(run, (0, 0.0, 0.4), (1, 0.4, 0.8))[0] == ("0", "1")


@pytest.mark.logic
def test_a_span_past_the_series_is_cut_at_its_end(run: Run) -> None:
    """A span running past the end fills the channel to its last sample; one wholly past it adds nothing."""
    _, x = _masks(run, ("a", 0.0, 0.4), ("b", 0.9, 1.4), ("a", 1.0, 2.0))
    assert (x[1, 900:] == 1).all() and not x[0, 400 + RAMP :].any()


@pytest.mark.logic
@pytest.mark.parametrize(
    ("channels", "rows", "params", "text"),
    [
        (1, [], {}, "no labelled span"),
        (1, [("a", 0.0, 0.4)], {"labels": ["a", "z"]}, r"\['z'\] have no span"),
        (2, [("a", 0.0, 0.4)], {}, "signal.channels"),
    ],
    ids=["no span", "unknown label", "two channels"],
)
def test_what_cannot_be_masked_is_a_content_fault(  # noqa: PLR0913 - the fixture and the case
    refused: Refused, channels: int, rows: list[Row], params: dict[str, Any], text: str
) -> None:
    """No span, a named label with none, or a series of several channels fails the item, saying why."""
    source = _ones(channels)
    error = refused(mask, params, series=source, spans=_spans(source, *rows))
    assert isinstance(error, ContentFault)
    with pytest.raises(ContentFault, match=text):
        raise error


@pytest.mark.logic
def test_a_class_that_holds_no_channel_per_label_is_unsupported(run: Run, refused: Refused) -> None:
    """Accelerometry has one or three channels: three labels keep its class, two are refused by name."""
    whole = accelerometry(1.0, 100.0)
    source = whole.model_copy() if len(whole.channels) == 1 else _first_axis(whole)
    rows: list[Row] = [("a", 0.0, 0.2), ("b", 0.3, 0.5), ("c", 0.6, 0.9)]
    out = run(mask, {}, series=source, spans=_spans(source, *rows))["masked"]
    assert type(out) is type(source) and [c.name for c in out.channels] == ["a", "b", "c"]
    error = refused(mask, {}, series=source, spans=_spans(source, *rows[:2]))
    assert isinstance(error, UnsupportedInput) and "2 labels" in str(error)


def _first_axis(source: Any) -> Any:  # noqa: ANN401 - an accelerometry recording
    return series.like_series(source, source.channels[:1], source.sampling_rate, source.read()[:1])


@pytest.mark.logic
@pytest.mark.parametrize(
    "params", [{"labels": []}, {"labels": ["a", "a"]}, {"labels": ["a"], "top_k": 1}, {"top_k": 0}]
)
def test_labels_are_distinct_and_exclude_top_k(params: dict[str, Any]) -> None:
    """`labels` that are empty or repeated, or given with `top_k`, are refused before anything runs."""
    with pytest.raises(ValueError, match="labels|top_k"):
        mask.MaskByLabelParams.model_validate(params)


@pytest.mark.logic
@settings(deadline=None)
@given(
    spans=st.lists(st.tuples(st.integers(0, 199), st.integers(1, 80)), min_size=1, max_size=8),
    ramp=st.integers(0, 60),
)
def test_a_mask_is_the_largest_gain_any_span_gives_a_sample(spans: list[tuple[int, int]], ramp: int) -> None:
    """The gain of a sample is that of its distance to the nearest span, whatever spans overlap or touch."""
    starts = numpy.array([a for a, _ in spans])
    stops = numpy.minimum(starts + numpy.array([n for _, n in spans]), 200)
    found = mask.gain(starts, stops, 200, ramp)
    at = numpy.arange(200)
    away = numpy.min(
        [numpy.maximum(numpy.maximum(a - at, at - b + 1), 0) for a, b in zip(starts, stops, strict=True)], axis=0
    )
    want = numpy.where(away > ramp, 0.0, 0.5 + 0.5 * numpy.cos(numpy.pi * away / (ramp + 1)))
    assert found.dtype == numpy.float32 and numpy.allclose(found, want, atol=1e-6)


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(case, id=name)
        for name, case in contract_cases(REGISTRY, lock_records=packaged_lock_records("senselab"))
        if name.startswith("signal.mask_by_label")
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()
