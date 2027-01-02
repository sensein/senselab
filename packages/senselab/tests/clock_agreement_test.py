"""A task whose backend compares its inputs' clocks declares it; the runtime then puts co-timed inputs on one clock."""

from collections.abc import Mapping

import pytest
from senselab_core.kernel.declare import InputsAgree, TaskSpec
from senselab_core.kernel.media import Video
from senselab_core.kernel.signals import Audio, Recording
from senselab_core.kernel.time import ClockFrame, TimeAnchor, clocks_in
from senselab_core.kernel.wire import from_wire_form
from senselab_core.runtime.call import packaged
from senselab_core.runtime.execution.executor import ValueClocks
from senselab_core.runtime.execution.outputs import InputClocks, job_clocks, value_clocks
from senselab_core.testing.wire_inputs import WIRE_INPUTS

CLOCK_AGNOSTIC = {
    "audio.convert_voice": "the references are other recordings; only the source's clock is kept",
    "audio.reverberate": "an impulse response is of a room or a device, not of the recording's time",
    "labels.check_rules": "reads each measure's rows alone; its evidence is untimed",
    "signal.activity": "takes one level from the floor track, whose times it does not read",
    "signal.place": "maps each element's own clock onto the spans'",
    "signal.merge_windows": "maps each window's elements from their own clocks onto the windows'",
    "video.localize_events": "cuts the audio by the clip's span from the source's zero; that the audio is the clip's "
    "source's is the caller's wiring (the pipeline's demux), not a clock",
    "signal.synchronize": "relates two clocks that are not one",
    "metrics.wer": "compares text",
    "metrics.mer": "compares text",
    "metrics.wil": "compares text",
    "metrics.wip": "compares text",
    "metrics.cer": "compares text",
    "metrics.resample_error": "compares samples by position",
}
"""Tasks that take two or more clocked values, in as many ports or in one list, and compare no clock across them."""
RECORDINGS = ("RegularSeries", "Sequenced", "Recording")
"""Port types a recording is read through."""
LIVE = TimeAnchor(clock_id="session", absolute_start_ns=None)


def _value(kind: str, port: str) -> object:
    """Return the generated value of a port of type `kind`; a series is a recording, which carries a clock."""
    held = WIRE_INPUTS["Audio" if kind in RECORDINGS else kind]("a", port)
    return [_read(f) for f in held] if isinstance(held, list) else _read(held)


def _read(form: object) -> object:
    return from_wire_form(form) if isinstance(form, Mapping) else form


def _clocked(spec: TaskSpec) -> dict[str, object]:
    """Return each input of `spec` whose generated value carries a clock."""
    values = {port: _value(kind, port) for port, kind in spec.inputs.items() if kind in WIRE_INPUTS}
    return {port: v for port, v in values.items() if clocks_in(v)}


def _co_timed(port: str, value: object) -> list[InputClocks]:
    """Return `value` read by reference, every member on the one live clock `LIVE` under a name of its port's."""
    members = value if isinstance(value, list) else [value]
    found = []
    for i, member in enumerate(members):
        if isinstance(member, Recording | Video):
            found.append(InputClocks(InputClocks.held(member).clocks, ClockFrame.of({member.identity: LIVE})))
        else:
            name = f"{port}-{i}"
            found.append(InputClocks(ValueClocks(names=(name,)), ClockFrame.of({name: LIVE})))
    return found


def _agreeing(spec: TaskSpec) -> set[str]:
    return {p for c in spec.constraints if isinstance(c, InputsAgree) and c.property == "clock_id" for p in c.ports}


def _takes_several(spec: TaskSpec) -> bool:
    """Return whether a call of `spec` can hold two clocked values: two clocked ports, or a list of them."""
    clocked = _clocked(spec)
    return len(clocked) >= 2 or any(isinstance(v, list) for v in clocked.values())


TASKS = sorted((s for s in packaged().registry.tasks() if _takes_several(s)), key=lambda s: s.name)


@pytest.mark.contract
@pytest.mark.parametrize("spec", TASKS, ids=[s.name for s in TASKS])
def test_a_task_of_clocked_inputs_declares_their_agreement_or_compares_no_clock(spec: TaskSpec) -> None:
    """Co-timed inputs under different stored names reach the worker on one clock exactly when the task declares it."""
    agreeing = _agreeing(spec)
    assert bool(agreeing) != (spec.name in CLOCK_AGNOSTIC), spec.name
    reads = {port: _co_timed(port, value) for port, value in _clocked(spec).items()}
    clocks = job_clocks(spec, reads)
    seen = {
        port: {
            n
            for read in found
            for n in ((read.clocks.recording,) if read.clocks.recording else read.clocks.names)
            for n in (clocks.relabel.get(port, {}).get(n, n),)
        }
        for port, found in reads.items()
    }
    named = set().union(*(seen[p] for p in (agreeing or seen)))
    if agreeing:  # recordings keep their own names; the runtime checks that their live clock is one
        recorded = {found.clocks.recording for values in reads.values() for found in values} - {None}
        named = {"recording" if n in recorded else n for n in named}
    assert (len(named) == 1) == bool(agreeing), (spec.name, named)


@pytest.mark.logic
def test_value_clocks_of_a_generated_recording_name_its_anchor() -> None:
    """The clocks a stored recording carries are its anchor's, and its identity is named beside them."""
    audio = _value("Audio", "audio")
    assert isinstance(audio, Audio)
    assert value_clocks(audio) == ValueClocks(
        names=(audio.anchor.clock_id,), recording=audio.identity, step_ns=round(1_000_000_000 / audio.sampling_rate)
    )
