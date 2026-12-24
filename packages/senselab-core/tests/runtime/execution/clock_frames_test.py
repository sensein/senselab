"""A job's clocks in one run: the frame its references carry, agreement checked by reference, refusals at formation."""

import pytest
from senselab_core.kernel.declare import InconsistentInputs, InputsAgree, TaskParams, TaskSpec
from senselab_core.kernel.identity import EXACT_SLICE
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.time import AmbiguousClock, ClockFrame, TimeAnchor
from senselab_core.runtime.execution.events import Event
from senselab_core.runtime.execution.executor import (
    ElementRef,
    EntryAddress,
    JobRef,
    PlanFragment,
    PortRef,
    UpstreamRef,
    ValueClocks,
)
from senselab_core.runtime.execution.hashing import register_identity_digests
from senselab_core.runtime.execution.outputs import InputClocks, job_clocks, presented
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
    assert presented(_windows(RATED), clocks.frame, clocks.relabel["spans"]) == _windows(AUDIO.identity)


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
def test_one_content_on_two_anchors_in_one_job_is_refused() -> None:
    """Two inputs binding one canonical clock to two live anchors have no one clock to be served on."""
    moved = AUDIO.model_copy(update={"anchor": SESSION})
    with pytest.raises(AmbiguousClock):
        job_clocks(_spec(), {"series": [InputClocks.held(AUDIO)], "spans": [_read(AUDIO.identity, SESSION)]})
    with pytest.raises(AmbiguousClock):
        job_clocks(_spec(), {"series": [InputClocks.held(AUDIO), InputClocks.held(moved)]})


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
        frame=frame,
    )
    assert PlanFragment.model_validate_json(fragment.model_dump_json()) == fragment
    assert Event.model_validate_json(event.model_dump_json()).frame == frame
