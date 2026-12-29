"""A job's clocks in one run: the frame its references carry, agreement checked by reference, refusals at formation."""

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from senselab_core.kernel.declare import InconsistentInputs, InputsAgree, TaskParams, TaskSpec
from senselab_core.kernel.identity import EXACT_SLICE
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.time import AmbiguousClock, ClockFrame, TimeAnchor
from senselab_core.runtime.execution import reads
from senselab_core.runtime.execution.events import Event
from senselab_core.runtime.execution.executor import (
    ElementRef,
    EntryAddress,
    JobRef,
    PlanFragment,
    PortRef,
    ResultRef,
    UpstreamRef,
    ValueClocks,
)
from senselab_core.runtime.execution.hashing import register_identity_digests
from senselab_core.runtime.execution.outputs import InputClocks, job_clocks, presented, value_frames
from senselab_core.testing.execution_samples import _placement
from senselab_core.testing.synth import tone

AUDIO = tone(440.0, duration_s=0.01)
SESSION = TimeAnchor(clock_id="session", absolute_start_ns=2**53 + 1)
RATED = "content:" + "1" * 64
"""The clock a stored value derived from `AUDIO` (a resampled copy's windows) is named by."""


class _None(TaskParams):
    pass


def _spec(*agree: tuple[str, str]) -> TaskSpec:
    return TaskSpec(
        name="t.cut",
        version="1",
        kind="transform",
        inputs={"series": "Audio", "spans": "Intervals", "more": "list[Intervals]"},
        outputs={"out": "Intervals"},
        params=_None,
        constraints=tuple(InputsAgree(ports=p, property="clock_id") for p in agree),
    )


def _windows(clock: str) -> Intervals:
    return Intervals(start_ns=[0], end_ns=[5], label=["w"], clock_id=clock, time_step_ns=1)


def _read(clock: str, live: TimeAnchor | None) -> InputClocks:
    """Return a stored value on `clock` read by reference, its producer binding `clock` to `live` when given."""
    return InputClocks(ValueClocks(names=(clock,)), ClockFrame() if live is None else ClockFrame.of({clock: live}))


@pytest.mark.logic
def test_co_timed_spans_are_relabelled_onto_the_recordings_identity() -> None:
    """Spans stored on a derived copy's clock, on the recording's live clock in this run, reach the worker on its."""
    clocks = job_clocks(
        _spec(("series", "spans")), {"series": [InputClocks.held(AUDIO)], "spans": [_read(RATED, AUDIO.anchor)]}
    )
    assert clocks.relabel == {"spans": {RATED: AUDIO.identity}}
    assert clocks.frame == ClockFrame.of({AUDIO.identity: AUDIO.anchor, RATED: AUDIO.anchor})
    assert presented(_windows(RATED), clocks.relabel["spans"]) == _windows(AUDIO.identity)


def _envelope(unbound: bool = False) -> InputClocks:
    """Return a stored copy of the recording on `RATED`, a clip of unknown start, read by reference."""
    clocks = ValueClocks(names=(RATED,), recording=AUDIO.identity)
    return InputClocks(clocks, unbound=frozenset({RATED}) if unbound else frozenset())


@pytest.mark.logic
def test_a_copy_of_a_clip_of_unknown_start_stays_on_the_clips_clock() -> None:
    """The worker sees the copy on its identity; what it finds there agrees with the clip, and with no other."""
    clip = InputClocks(ValueClocks(names=(RATED,), recording=RATED))
    found = job_clocks(_spec(), {"series": [_envelope()]})
    assert found.frame.live_clock(AUDIO.identity) == RATED and not found.unbound
    spans = InputClocks(ValueClocks(names=(AUDIO.identity,)), found.frame)
    spec = _spec(("series", "spans"))
    assert job_clocks(spec, {"series": [clip], "spans": [spans]}).relabel == {"spans": {AUDIO.identity: RATED}}
    other = InputClocks(ValueClocks(names=("content:" + "2" * 64,), recording="content:" + "2" * 64))
    with pytest.raises(InconsistentInputs):
        job_clocks(spec, {"series": [other], "spans": [spans]})


@pytest.mark.logic
def test_a_copy_on_a_clock_left_unbound_is_left_unbound() -> None:
    """A clock its givers bound to two anchors names no one timeline."""
    found = job_clocks(_spec(), {"series": [_envelope(unbound=True)]})
    assert found.frame == ClockFrame() and found.unbound == {RATED, AUDIO.identity}


@pytest.mark.logic
def test_an_agreeing_pair_on_two_live_clocks_is_refused_by_reference() -> None:
    """Stored inputs alike, but the spans independent of the recording in this run: refused before any lookup."""
    with pytest.raises(InconsistentInputs, match="different clocks"):
        job_clocks(_spec(("series", "spans")), {"series": [InputClocks.held(AUDIO)], "spans": [_read(RATED, None)]})


@pytest.mark.logic
def test_undeclared_clocked_inputs_pass_on_their_stored_names() -> None:
    """With no declared agreement the worker sees each value on its stored names, co-timed or not."""
    for live in (AUDIO.anchor, None):
        clocks = job_clocks(_spec(), {"series": [InputClocks.held(AUDIO)], "spans": [_read(RATED, live)]})
        assert clocks.relabel == {}


@pytest.mark.logic
def test_one_list_port_named_twice_agrees_among_its_members() -> None:
    """Members of one list port on one live clock agree onto the first's name; on two they are refused."""
    spec = _spec(("more", "more"))
    clocks = job_clocks(spec, {"more": [_read("a", SESSION), _read("b", SESSION)]})
    assert clocks.relabel == {"more": {"b": "a"}}
    with pytest.raises(InconsistentInputs):
        job_clocks(spec, {"more": [_read("a", SESSION), _read("b", None)]})


@pytest.mark.logic
@pytest.mark.parametrize("start", [2**53 + 2, None])
def test_one_clock_name_with_two_starts_is_two_recordings(start: int | None) -> None:
    """Recordings a caller put on one clock at two starts, or at one that is not known, share no time."""
    other = TimeAnchor(clock_id="session", absolute_start_ns=start)
    for pair in ((SESSION, other), (other, SESSION)):
        members = [_read(name, anchor) for name, anchor in zip("ab", pair, strict=True)]
        with pytest.raises(InconsistentInputs, match="different clocks") as refused:
            job_clocks(_spec(("more", "more")), {"more": members})
        assert f"session from {SESSION.absolute_start_ns} ns" in str(refused.value)
        assert ("session from an unknown start" in str(refused.value)) == (start is None)


@pytest.mark.logic
def test_spans_that_name_only_a_clock_agree_with_a_recording_on_it() -> None:
    """Spans a caller gives hold a clock and no start, so their clock is all there is to compare."""
    held = AUDIO.model_copy(update={"anchor": SESSION})
    spans = InputClocks.held(_windows("session"))
    clocks = job_clocks(_spec(("series", "spans")), {"series": [InputClocks.held(held)], "spans": [spans]})
    assert clocks.relabel == {"spans": {"session": AUDIO.identity}}


@pytest.mark.logic
def test_a_refusal_says_what_to_do_and_names_place_only_for_what_can_be_placed() -> None:
    """Times found in a clip can be placed on their recording, a recording cannot; a content clock is cut short."""
    twins = [_read(RATED, SESSION), _read(RATED, TimeAnchor(clock_id="session", absolute_start_ns=5))]
    with pytest.raises(AmbiguousClock, match="signal.place") as refused:
        job_clocks(_spec(("more", "more")), {"more": twins})
    assert "one recording at a time" in str(refused.value)
    apart = [InputClocks.held(AUDIO), InputClocks.held(tone(660.0, duration_s=0.01))]
    with pytest.raises(InconsistentInputs, match="one recording at a time") as two:
        job_clocks(_spec(("series", "spans")), {"series": apart[:1], "spans": apart[1:]})
    assert "signal.place" not in str(two.value) and AUDIO.identity not in str(two.value)
    assert AUDIO.identity[:16] in str(two.value)


@pytest.mark.logic
def test_an_agreement_group_binding_one_clock_to_two_anchors_is_refused() -> None:
    """Values the task says share a clock must: one canonical clock on two live anchors is refused at formation."""
    spec = _spec(("series", "spans"))
    with pytest.raises(AmbiguousClock):
        job_clocks(spec, {"series": [InputClocks.held(AUDIO)], "spans": [_read(AUDIO.identity, SESSION)]})


@pytest.mark.logic
def test_undeclared_values_binding_one_clock_to_two_anchors_leave_it_unbound() -> None:
    """Outside an agreement the clock is dropped from the frame and named unbound, never resolved by order."""
    moved = AUDIO.model_copy(update={"anchor": SESSION})
    for order in (
        [InputClocks.held(AUDIO), InputClocks.held(moved)],
        [InputClocks.held(moved), InputClocks.held(AUDIO)],
    ):
        clocks = job_clocks(_spec(), {"more": order})
        assert clocks.frame == ClockFrame() and clocks.unbound == {AUDIO.identity}


@pytest.mark.logic
def test_a_clock_bound_by_an_agreement_and_otherwise_elsewhere_is_refused() -> None:
    """A declared placement and an undeclared one of one clock would mix in the output: refused."""
    spec = _spec(("series", "spans"))
    inputs = {
        "series": [InputClocks.held(AUDIO)],
        "spans": [_read(RATED, AUDIO.anchor)],
        "more": [_read(RATED, SESSION)],
    }
    with pytest.raises(AmbiguousClock):
        job_clocks(spec, inputs)


@pytest.mark.logic
def test_downstream_of_an_unbound_clock_an_agreement_holds_only_with_that_content() -> None:
    """Spans on content c's clock, unbound upstream, agree with a recording of c and with no other recording."""
    spec = _spec(("series", "spans"))
    other = tone(660.0, duration_s=0.01).model_copy(update={"anchor": SESSION})
    on_audio = AUDIO.model_copy(update={"anchor": SESSION})
    job_clocks(spec, {"series": [InputClocks.held(on_audio)], "spans": [_read(AUDIO.identity, None)]})
    with pytest.raises(InconsistentInputs):
        job_clocks(spec, {"series": [InputClocks.held(other)], "spans": [_read(AUDIO.identity, None)]})


ANCHORS = st.sampled_from(
    [SESSION, TimeAnchor(clock_id="t", absolute_start_ns=None), TimeAnchor(clock_id="x", absolute_start_ns=3)]
)
MEMBERS = st.lists(st.dictionaries(st.sampled_from(["a", "b", "c"]), ANCHORS, max_size=3), min_size=1, max_size=4)


@pytest.mark.logic
@settings(max_examples=200)
@given(MEMBERS)
def test_undeclared_members_never_refuse_and_bind_only_what_every_binder_agrees_on(
    members: list[dict[str, TimeAnchor]],
) -> None:
    """Outside agreement formation never raises, and a bound clock is bound alike by every member that binds it."""
    reads = [InputClocks(ValueClocks(names=tuple(sorted(m)) or ("z",)), ClockFrame.of(m)) for m in members]
    clocks = job_clocks(_spec(), {"more": reads})
    for clock, anchor in clocks.frame.pairs:
        assert all(m[clock] == anchor for m in members if clock in m)
    assert clocks.unbound == {c for m in members for c in m if any(n.get(c, m[c]) != m[c] for n in members)}


@pytest.mark.logic
def test_two_identical_clips_each_keep_their_own_absolute_start() -> None:
    """Items of one identity at two offsets are each bound to their parent's live start plus their own offset."""
    clip = "content:" + "7" * 64
    items = [ValueClocks(names=(clip,), recording=clip, origin=(AUDIO.identity, off)) for off in (0, 10**9)]
    frame = ClockFrame.of({AUDIO.identity: SESSION})
    ports, elements = value_frames(frame, {"clips": ValueClocks(names=(clip,))}, {"clips": items})
    start = SESSION.absolute_start_ns
    assert start is not None
    assert [f.anchors[clip] for f in elements["clips"]] == [
        TimeAnchor(clock_id=clip, absolute_start_ns=start + off) for off in (0, 10**9)
    ]
    assert ports["clips"] == ClockFrame()
    unknown = ClockFrame.of({AUDIO.identity: AUDIO.anchor})
    assert value_frames(unknown, {}, {"clips": items})[1]["clips"] == (ClockFrame(), ClockFrame())


@pytest.mark.logic
def test_a_worker_reads_a_recording_at_time_zero_on_its_identity() -> None:
    """No live clock and no live absolute start reaches a worker."""
    seen = presented(AUDIO.model_copy(update={"anchor": SESSION}), {})
    assert isinstance(seen, type(AUDIO)) and seen.anchor == TimeAnchor(clock_id=AUDIO.identity, absolute_start_ns=0)


@pytest.mark.logic
def test_a_frame_leaves_every_registered_digest_as_it_was() -> None:
    """A port or element reference digests by its identity alone, whatever frame it carries."""
    digest = pytest.importorskip("senselab_core.vendor.pydra.utils.digest").digest
    register_identity_digests()
    entry = EntryAddress(checksum="python-" + "2" * 64, fingerprint="3" * 64)
    frame = ClockFrame.of({AUDIO.identity: SESSION})
    port = PortRef(entry=entry, port="p", port_identity=AUDIO.identity, port_hasher=EXACT_SLICE)
    element = ElementRef(entry=entry, port="p", index=0, element_identity=AUDIO.identity, element_hasher=EXACT_SLICE)
    assert digest(port) == digest(port.model_copy(update={"clocks": frame}))
    assert digest(element) == digest(element.model_copy(update={"clocks": frame}))


@pytest.mark.logic
def test_fragments_and_events_keep_an_absolute_start_beyond_two_to_the_53() -> None:
    """A frame's absolute start crosses the fragment and the event encodings exactly."""
    frame = ClockFrame.of({AUDIO.identity: SESSION})
    entry = EntryAddress(checksum="python-" + "2" * 64, fingerprint="3" * 64)
    read = UpstreamRef(
        entry=entry,
        outputs="output:" + "4" * 64,
        lineage="9" * 64,
        port="p",
        port_identity=AUDIO.identity,
        port_hasher=EXACT_SLICE,
        clocks=ValueClocks(names=(AUDIO.identity,)),
        frame=frame,
    )
    job = JobRef(plan_hash="5" * 64, node="n")
    fragment = PlanFragment(
        plan_hash="5" * 64,
        node="n",
        jobs=(job,),
        inputs=({"x": AUDIO.identity},),
        reads=({"x": (read,)},),
        placement=_placement(),
    )
    event = Event(
        kind="finished",
        node="n",
        job=job,
        key=entry.checksum,
        attempt="a",
        ordinal=1,
        writer="w",
        seq=0,
        t_ns=1,
        output="output:" + "4" * 64,
        entry=entry,
        port_frames={"p": frame},
        element_frames={"q": (frame, ClockFrame())},
        unbound_clocks=("c",),
    )
    assert PlanFragment.model_validate_json(fragment.model_dump_json()) == fragment
    read_back = Event.model_validate_json(event.model_dump_json())
    assert (read_back.port_frames, read_back.element_frames) == ({"p": frame}, {"q": (frame, ClockFrame())})


@pytest.mark.logic
def test_a_read_of_one_entry_given_by_several_jobs_merges_their_frames() -> None:
    """Jobs of two records gave one entry and bind its clock differently: a read leaves it unbound, never one's."""
    entry = EntryAddress(checksum="python-" + "2" * 64, fingerprint="3" * 64)
    other = TimeAnchor(clock_id="other", absolute_start_ns=None)

    def given(record: int, live: TimeAnchor) -> ResultRef:
        return ResultRef(
            job=JobRef(plan_hash="5" * 64, node="n", element=(record,)),
            key_digest=entry.checksum,
            entry=entry,
            output_identity="output:" + "4" * 64,
            lineage="9" * 64,
            port_identities={"p": RATED},
            port_hashers={"p": EXACT_SLICE},
            port_clocks={"p": ValueClocks(names=(RATED,))},
            port_frames={"p": ClockFrame.of({RATED: live})},
        )

    for order in ((given(0, SESSION), given(1, other)), (given(1, other), given(0, SESSION))):
        read = reads.read_given({r.job: r for r in order}, "p", None)
        assert read.frame == ClockFrame() and read.unbound == (RATED,)
    alone = reads.read_given({given(1, other).job: given(1, other)}, "p", None)
    assert alone.frame == ClockFrame.of({RATED: other}) and alone.unbound == ()
    clocks = job_clocks(_spec(), {"spans": [InputClocks(read.clocks, read.frame, frozenset(read.unbound))]})
    assert clocks.unbound == {RATED}


@pytest.mark.logic
def test_a_list_given_by_several_jobs_keeps_the_start_its_members_have_in_all_of_them() -> None:
    """The first clip starts at one time in both jobs; the second does not, so its start is not known."""
    entry = EntryAddress(checksum="python-" + "2" * 64, fingerprint="3" * 64)
    clips = ("content:" + "6" * 64, "content:" + "7" * 64)

    def given(record: int, *starts: int) -> ResultRef:
        anchors = [TimeAnchor(clock_id=c, absolute_start_ns=s) for c, s in zip(clips, starts, strict=True)]
        return ResultRef(
            job=JobRef(plan_hash="5" * 64, node="n", element=(record,)),
            key_digest=entry.checksum,
            entry=entry,
            output_identity="output:" + "4" * 64,
            lineage="9" * 64,
            port_identities={"p": RATED},
            port_hashers={"p": EXACT_SLICE},
            element_clocks={"p": tuple(ValueClocks(names=(c,), recording=c) for c in clips)},
            element_frames={"p": tuple(ClockFrame.of({a.clock_id: a}) for a in anchors)},
        )

    read = reads.read_given({r.job: r for r in (given(0, 5, 7), given(1, 5, 9))}, "p", None)
    assert [c.recording for c in read.item_clocks] == list(clips)
    first = TimeAnchor(clock_id=clips[0], absolute_start_ns=5)
    assert read.item_frames == (ClockFrame.of({clips[0]: first}), ClockFrame()) and read.unbound == (clips[1],)


STEP = 62_500
"""One sample at 16 kHz, in ns."""


def _started(start: int | None, step: int | None = STEP) -> InputClocks:
    """Return a stored recording by reference, from `start` in the run."""
    clocks = ValueClocks(names=(RATED,), recording=RATED, step_ns=step)
    return InputClocks(clocks, ClockFrame.of({RATED: TimeAnchor(clock_id="device", absolute_start_ns=start)}))


@pytest.mark.logic
@pytest.mark.parametrize(
    ("starts", "step", "late"),
    [
        ((0, STEP // 2), STEP, None),
        ((0, STEP // 2 + 1), STEP, 1),
        ((0, 1), None, 1),
        ((7, 7), None, None),
        ((None, 5, None, 5 + STEP), STEP, 3),
        ((None, 5), STEP, None),
        ((STEP, 0), STEP, 0),
    ],
)
def test_known_starts_more_than_half_a_sample_apart_are_refused(
    starts: tuple[int | None, ...], step: int | None, late: int | None
) -> None:
    """The later one is named; without a known step, as in an entry stored before it was held, any time apart is."""
    spec = _spec().model_copy(update={"constraints": (InputsAgree(ports=("series", "series"), property="start"),)})
    given = {"series": [_started(start, step) for start in starts]}
    if late is None:
        assert not job_clocks(spec, given).relabel
        return
    with pytest.raises(InconsistentInputs, match=f"but value {late} of input 'series' starts"):
        job_clocks(spec, given)
