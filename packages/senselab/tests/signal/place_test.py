"""`signal.place`: results computed on cropped elements, put back on the parent clock at their span's start."""

from typing import Any

import numpy
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from senselab.signal.tasks import crop as cr
from senselab.signal.tasks import place as pl
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Events, Intervals, Metric, Transcript, TranscriptNode
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.time import Span
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.signal_samples import Refused, Run
from senselab_worker.faults import ContentFault
from senselab_worker.units import NS_PER_S

LOCK_RECORDS = packaged_lock_records("senselab")
PARENT = "parent-clock"
STEP = 1_000_000
SLOW = settings(max_examples=25, deadline=None)


def _spans(starts: list[int], ends: list[int]) -> Intervals:
    label = numpy.array(["s"] * len(starts))
    return Intervals(
        start_ns=numpy.array(starts, dtype=numpy.int64),
        end_ns=numpy.array(ends, dtype=numpy.int64),
        label=label,
        clock_id=PARENT,
        time_step_ns=STEP,
    )


def _intervals(
    clock: str, pairs: list[tuple[int, int]], step: int = STEP, values: list[float] | None = None, name: str = "power"
) -> Intervals:
    measured = (
        {}
        if values is None
        else {"values": numpy.array(values)[:, None], "value_names": (name,), "value_units": ("dB",)}
    )
    return Intervals(
        **measured,
        start_ns=numpy.array([a for a, _ in pairs], dtype=numpy.int64),
        end_ns=numpy.array([b for _, b in pairs], dtype=numpy.int64),
        label=numpy.array(["x"] * len(pairs)),
        clock_id=clock,
        time_step_ns=step,
    )


def _placed(run: Run, elements: list[Any], spans: Intervals) -> Any:  # noqa: ANN401
    return run(pl, {}, elements=elements, spans=spans)["placed"]


def _absent(out: dict[str, Any]) -> list[tuple[int, int, str]]:
    found = out["absent"]
    return list(zip(found.start_ns.tolist(), found.end_ns.tolist(), found.label.tolist(), strict=True))


@pytest.mark.logic
def test_place_rebases_by_span(run: Run) -> None:
    """Each element's times move by its span's start onto the span's clock, and the elements are joined in order."""
    spans = _spans([5 * NS_PER_S, 9 * NS_PER_S], [6 * NS_PER_S, 10 * NS_PER_S])
    first = _intervals("e0", [(0, 100), (200, 300)])
    second = _intervals("e1", [(50, 60)])
    placed = _placed(run, [first, second], spans)
    assert isinstance(placed, Intervals) and placed.clock_id == PARENT
    assert placed.start_ns.tolist() == [5 * NS_PER_S, 5 * NS_PER_S + 200, 9 * NS_PER_S + 50]
    assert placed.end_ns.tolist() == [5 * NS_PER_S + 100, 5 * NS_PER_S + 300, 9 * NS_PER_S + 60]
    assert placed.label.tolist() == ["x", "x", "x"]


@pytest.mark.logic
def test_an_absent_element_is_named_by_its_span_and_cause_and_all_absent_is_the_first_absence(run: Run) -> None:
    """The elements around an `Absent` one keep their own spans; with none present the result is the first absence.

    `absent` holds the absent elements' spans on the spans' clock, each labelled with its class and cause.
    """
    spans = _spans([0, 100, 200], [10, 110, 210])
    refused_reply = Absent(cause_class="content", cause="invalid-reply")
    late = Absent(cause_class="content", cause="too-long")
    present = _intervals("e0", [(0, 5)]), _intervals("e2", [(1, 5)])
    out = run(pl, {}, elements=[present[0], refused_reply, present[1]], spans=spans)
    assert isinstance(out["placed"], Intervals) and out["placed"].start_ns.tolist() == [0, 201]
    assert _absent(out) == [(100, 110, "content:invalid-reply")]
    assert (out["absent"].clock_id, out["absent"].time_step_ns) == (PARENT, STEP)
    every = run(pl, {}, elements=[refused_reply, late, late], spans=spans)
    assert every["placed"] == refused_reply
    causes = ["content:invalid-reply", "content:too-long", "content:too-long"]
    assert _absent(every) == [(0, 10, causes[0]), (100, 110, causes[1]), (200, 210, causes[2])]
    assert _absent(run(pl, {}, elements=[*present, present[0]], spans=spans)) == []


@pytest.mark.logic
def test_place_joins_value_columns_in_element_order_and_refuses_differing_columns(run: Run, refused: Refused) -> None:
    """Value columns of the intervals are joined with their rows; elements with other columns are not joined."""
    spans = _spans([0, NS_PER_S], [NS_PER_S, 2 * NS_PER_S])
    first = _intervals("e0", [(0, 100), (200, 300)], values=[1.0, 2.0])
    second = _intervals("e1", [(50, 60)], values=[3.0])
    placed = _placed(run, [first, second], spans)
    assert placed.values.tolist() == [[1.0], [2.0], [3.0]] and placed.value_names == ("power",)
    assert placed.value_units == ("dB",)
    other = _intervals("e1", [(50, 60)], values=[3.0], name="level")
    error = refused(pl, {}, elements=[first, other], spans=spans)
    assert isinstance(error, ContentFault) and "value columns" in str(error)


@pytest.mark.logic
def test_place_refuses_value_columns_of_the_same_names_in_other_units(refused: Refused) -> None:
    """A column named the same but in another unit is another measurement: its elements are not joined."""
    spans = _spans([0, NS_PER_S], [NS_PER_S, 2 * NS_PER_S])
    first = _intervals("e0", [(0, 100)], values=[1.0])
    second = _intervals("e1", [(50, 60)], values=[3.0]).model_copy(update={"value_units": ("Hz",)})
    error = refused(pl, {}, elements=[first, second], spans=spans)
    assert isinstance(error, ContentFault) and "value columns" in str(error)


@pytest.mark.logic
def test_place_keeps_the_coarser_time_step(run: Run) -> None:
    """The joined result is on the coarsest grid of its elements: a finer grid would claim more than was measured."""
    spans = _spans([0, NS_PER_S], [NS_PER_S, 2 * NS_PER_S])
    placed = _placed(run, [_intervals("e0", [(0, 1)], step=10), _intervals("e1", [(0, 1)], step=40)], spans)
    assert placed.time_step_ns == 40


@pytest.mark.logic
def test_place_events_with_values(run: Run) -> None:
    """Events are shifted and joined with their values; values present on some elements only are refused."""
    spans = _spans([NS_PER_S, 3 * NS_PER_S], [2 * NS_PER_S, 4 * NS_PER_S])

    def events(clock: str, times: list[int], value: list[float] | None) -> Events:
        return Events(
            time_ns=numpy.array(times, dtype=numpy.int64),
            label=numpy.array(["e"] * len(times)),
            value=None if value is None else numpy.array(value),
            clock_id=clock,
            time_step_ns=STEP,
        )

    placed = _placed(run, [events("e0", [10, 20], [1.0, 2.0]), events("e1", [5], [3.0])], spans)
    assert placed.time_ns.tolist() == [NS_PER_S + 10, NS_PER_S + 20, 3 * NS_PER_S + 5]
    assert placed.value.tolist() == [1.0, 2.0, 3.0]


@pytest.mark.logic
def test_values_on_some_elements_only_are_a_content_fault(refused: Refused) -> None:
    """Joining events where one element has values and another has none would invent the missing ones."""
    spans = _spans([0, NS_PER_S], [NS_PER_S, 2 * NS_PER_S])

    def events(value: list[float] | None) -> Events:
        return Events(
            time_ns=numpy.array([1], dtype=numpy.int64),
            label=numpy.array(["e"]),
            value=None if value is None else numpy.array(value),
            clock_id="e",
            time_step_ns=STEP,
        )

    error = refused(pl, {}, elements=[events([1.0]), events(None)], spans=spans)
    assert isinstance(error, ContentFault) and "value" in str(error)


def _transcript(  # noqa: PLR0913 - what a test varies
    clock: str, text: str, start: int, end: int, step: int = STEP, language: str | None = None
) -> Transcript:
    span = Span(start_ns=start, end_ns=end, clock_id=clock)
    return Transcript(
        segments=(TranscriptNode(text=text, span=span),), extent=span, time_step_ns=step, language=language
    )


@pytest.mark.logic
def test_place_transcripts_shifts_every_span_and_joins_the_extent(run: Run) -> None:
    """Segments keep their text and order, move by their element's span start, and the extent covers them all."""
    spans = _spans([2 * NS_PER_S, 7 * NS_PER_S], [3 * NS_PER_S, 8 * NS_PER_S])
    placed = _placed(run, [_transcript("e0", "one", 0, 900), _transcript("e1", "two", 100, 500, step=2 * STEP)], spans)
    assert isinstance(placed, Transcript) and placed.time_step_ns == 2 * STEP
    assert [s.text for s in placed.segments] == ["one", "two"]
    spans_ns = [(s.span.start_ns, s.span.end_ns, s.span.clock_id) for s in placed.segments if s.span]
    assert spans_ns == [(2 * NS_PER_S, 2 * NS_PER_S + 900, PARENT), (7 * NS_PER_S + 100, 7 * NS_PER_S + 500, PARENT)]
    assert placed.extent is not None
    assert (placed.extent.start_ns, placed.extent.end_ns) == (2 * NS_PER_S, 7 * NS_PER_S + 500)


@pytest.mark.logic
def test_an_untimed_transcript_is_joined_as_it_is(run: Run) -> None:
    """An element with no spans has no times to move; its text is joined in place."""
    spans = _spans([0, NS_PER_S], [NS_PER_S, 2 * NS_PER_S])
    placed = _placed(
        run, [Transcript(segments=(TranscriptNode(text="quiet"),)), _transcript("e1", "two", 0, 10)], spans
    )
    assert [s.text for s in placed.segments] == ["quiet", "two"] and placed.extent is not None


@pytest.mark.logic
@pytest.mark.parametrize(
    ("elements", "message"),
    [
        ([], "no element"),
        ([_intervals("e", [(0, 1)])], "1 element"),
        (
            [
                _intervals("e", [(0, 1)]),
                Events(time_ns=numpy.array([0]), label=numpy.array(["e"]), value=None, clock_id="e", time_step_ns=1),
            ],
            "one type",
        ),
        ([Metric(name="m", value=1.0, unit="u", items=1), Metric(name="m", value=1.0, unit="u", items=1)], "no times"),
    ],
)
def test_elements_that_cannot_be_placed_are_a_content_fault(
    refused: Refused, elements: list[Any], message: str
) -> None:
    """An empty list, a count that is not the spans', a mix of types or a result with no times fails the item."""
    spans = _spans([0, NS_PER_S], [NS_PER_S, 2 * NS_PER_S])
    error = refused(pl, {}, elements=elements, spans=spans)
    assert isinstance(error, ContentFault) and message in str(error)


@pytest.mark.logic
def test_crop_then_place_round_trips_times(run: Run) -> None:
    """Times found on each cropped element come back, placed, at the instants they have in the whole recording."""
    audio = Audio.from_array((numpy.arange(2000) % 7).astype(numpy.float32).reshape(1, -1), 1000.0)
    spans = Intervals(
        start_ns=numpy.array([100_000_000, 700_000_000]),
        end_ns=numpy.array([400_000_000, 1_200_000_000]),
        label=numpy.array(["a", "b"]),
        clock_id=audio.anchor.clock_id,
        time_step_ns=STEP,
    )
    clips, extents = cr.crop_series(audio, spans, 0.0)
    absolute = [(150_000_000, 250_000_000), (800_000_000, 900_000_000)]
    found = [
        _intervals(clip.anchor.clock_id, [(a - int(s), b - int(s))])
        for clip, (a, b), s in zip(clips, absolute, spans.start_ns, strict=True)
    ]
    placed = run(pl, {}, elements=found, spans=Intervals(**{**extents.model_dump(), "clock_id": PARENT}))["placed"]
    assert list(zip(placed.start_ns.tolist(), placed.end_ns.tolist(), strict=True)) == absolute
    assert placed.clock_id == PARENT


@pytest.mark.logic
@SLOW
@given(
    starts=st.lists(st.integers(0, 10**12), min_size=1, max_size=6),
    offsets=st.lists(st.integers(0, 10**6), min_size=6, max_size=6),
)
def test_place_adds_each_span_start_to_each_time(starts: list[int], offsets: list[int]) -> None:
    """Whatever the spans and times, a placed time is its element time plus its span's start."""
    ends = [s + 10**6 for s in starts]
    found = [_intervals(f"e{i}", [(offsets[i], offsets[i] + 1)]) for i in range(len(starts))]
    placed = pl.place(found, _spans(starts, ends))
    assert placed.start_ns.tolist() == [s + o for s, o in zip(starts, offsets, strict=False)]


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("signal.place::", "signal.place/numpy::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()


@pytest.mark.logic
@pytest.mark.parametrize(
    ("languages", "joined"),
    [(("fr", "fr"), "fr"), (("fr", "en"), "und"), (("fr", None), None), ((None, None), None)],
)
def test_joined_transcripts_keep_the_language_they_agree_on(
    run: Run, languages: tuple[str | None, str | None], joined: str | None
) -> None:
    """Two languages are undetermined; one that is not known leaves the whole unknown."""
    spans = _spans([0, NS_PER_S], [NS_PER_S, 2 * NS_PER_S])
    pieces = [_transcript(f"e{i}", "one", 0, 900, language=code) for i, code in enumerate(languages)]
    placed = _placed(run, pieces, spans)
    assert isinstance(placed, Transcript) and placed.language == joined
