"""The sound a job gives is rounded once, before its identity is taken; what is on its clock follows."""

from typing import Any

import numpy
import pytest
from senselab_core.kernel.declare import TaskParams, TaskSpec
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio, RegularRecording
from senselab_core.kernel.time import TimeAnchor, TimeMap
from senselab_core.kernel.wire import from_wire_form
from senselab_core.runtime import pcm
from senselab_core.runtime.execution.executor import Rounding
from senselab_core.runtime.execution.outputs import as_stored, as_wire

pytestmark = pytest.mark.logic

RATE = 8000.0


def _spec(**outputs: str) -> TaskSpec:
    return TaskSpec(
        name="signal.probe",
        version="1",
        kind="transform",
        inputs={"audio": "Audio"},
        outputs=outputs,
        params=TaskParams,
    )


def _sound(seed: int, peak: float = 0.3) -> Audio:
    noise = numpy.random.default_rng(seed).uniform(-1, 1, (1, 200)) * peak
    return Audio.from_array(noise.astype(numpy.float32), RATE)


def _on(sound: Audio, clock: str, start: int | None = None) -> Audio:
    return Audio(groups=sound.groups, anchor=TimeAnchor(clock_id=clock, absolute_start_ns=start))


def _spans(clock: str) -> Intervals:
    return Intervals(start_ns=[0], end_ns=[5], label=["a"], clock_id=clock, time_step_ns=1)


def _read(stored: Any) -> Any:  # noqa: ANN401 - a wire form, or a list of them
    return [from_wire_form(s) for s in stored] if isinstance(stored, list) else from_wire_form(stored)


def test_a_sound_is_stored_as_the_next_step_reads_it() -> None:
    """The decoded value and the stored one are the rounded sound, on the source's clock."""
    source, given = _sound(0), _on(_sound(1), "content:" + "1" * 64)
    clock = given.anchor.clock_id
    read, stored, roundings = as_stored(_spec(audio="Audio"), as_wire({"audio": given}), frozenset({clock}))
    held = pcm.held(given.read())
    kept = read["audio"]
    assert isinstance(kept, Audio) and kept.identity == _read(stored["audio"]).identity != given.identity
    numpy.testing.assert_array_equal(kept.read(), held.samples)
    numpy.testing.assert_array_equal(_read(stored["audio"]).read(), held.samples)
    assert kept.anchor == given.anchor and clock != source.identity
    assert roundings == [Rounding(port="audio", exponents=(held.exponent,), moved=held.moved)] and held.moved > 0


def test_a_clip_stays_on_the_clock_its_identity_names_and_what_is_on_it_follows() -> None:
    """The clip keeps its start in its source; spans, a series, and a time map on its clock name the new one."""
    clips = [_sound(2), _sound(3, peak=1e-4)]
    clips = [_on(c, c.identity, 7 * i) for i, c in enumerate(clips)]
    old = clips[0].identity
    series = RegularRecording.from_group(clips[0].group).model_copy(update={"anchor": clips[0].anchor})
    given = {
        "spans": _spans(old),
        "clips": clips,
        "level": series,
        "other": _on(_sound(4), old, 0),
        "map": TimeMap(source=old, target="t", offset_ns=3),
        "elsewhere": _spans("t"),
    }
    spec = _spec(
        spans="Intervals", clips="list[Audio]", level="RegularRecording", other="Audio", map="TimeMap",
        elsewhere="Intervals",
    )  # fmt: skip
    read, stored, roundings = as_stored(spec, as_wire(given), frozenset({"content:" + "0" * 64}))
    kept: Any = read["clips"]
    new = kept[0].identity
    assert new != old and [c.anchor for c in kept] == [
        TimeAnchor(clock_id=c.identity, absolute_start_ns=7 * i) for i, c in enumerate(kept)
    ]
    for values in (read, {p: _read(v) for p, v in stored.items()}):
        found: Any = values
        assert found["spans"].clock_id == found["level"].anchor.clock_id == found["other"].anchor.clock_id == new
        assert (found["map"].source, found["map"].target, found["elsewhere"].clock_id) == (new, "t", "t")
    numpy.testing.assert_array_equal(read["level"].read(), series.read())  # type: ignore[attr-defined]
    assert [(r.port, len(r.exponents)) for r in roundings] == [("clips", 2), ("other", 1)]
    assert roundings[0].exponents[0] > roundings[0].exponents[1] and roundings[0].moved < 2.0**-24


def test_a_sound_that_is_its_source_stays_on_the_clock_of_the_source() -> None:
    """A step that changes nothing gives the source on its own clock; the rounded sound is still on that clock."""
    source = _sound(5)
    read, _, _ = as_stored(
        _spec(audio="Audio", spans="Intervals"),
        as_wire({"audio": source, "spans": _spans(source.identity)}),
        frozenset({source.identity}),
    )
    kept: Any = read
    assert kept["audio"].identity != source.identity
    assert kept["audio"].anchor.clock_id == kept["spans"].clock_id == source.identity


def test_a_sound_of_whole_numbers_keeps_its_identity() -> None:
    """The sound of a 16-bit file is stored as it is, and the entry says that no sample moved."""
    given = Audio.from_array(numpy.array([[-32768, 5, 32767]], dtype=numpy.int16), RATE)
    read, stored, [rounding] = as_stored(_spec(audio="Audio"), as_wire({"audio": given}), frozenset())
    assert read["audio"].identity == _read(stored["audio"]).identity == given.identity  # type: ignore[attr-defined]
    assert rounding == Rounding(port="audio", exponents=(0,), moved=0.0)


def test_no_other_series_is_rounded() -> None:
    """A level or another series is stored as it is, also when its channels are named audio."""
    given = RegularRecording.from_group(_sound(6).group)
    read, _, roundings = as_stored(_spec(level="RegularRecording"), as_wire({"level": given}), frozenset())
    assert read["level"].identity == given.identity and not roundings  # type: ignore[attr-defined]
