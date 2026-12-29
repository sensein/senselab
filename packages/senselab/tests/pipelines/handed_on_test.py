"""A value one call gave and the next was given: the lineage of the second goes on behind the first."""

import copy
import gc
import os
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import canned_cut_off_fixture
import numpy
import pytest
import soundfile
from senselab_core.kernel.content import input_identity
from senselab_core.kernel.results import Transcript
from senselab_core.runtime.call import Result
from senselab_core.runtime.execution.ancestry import NOT_KNOWN, EntryNode, Lineage, SourceNode
from senselab_core.runtime.execution.handed_on import HANDED
from senselab_core.runtime.execution.portable import EXTERNAL_ATTRIBUTE
from senselab_core.runtime.execution.provenance_check import check_provenance
from stubbed_fixture import stubbed

import senselab as sl

pytestmark = pytest.mark.contract


@pytest.fixture
def sound(tmp_path: Path) -> Iterator[Path]:
    """A sound file, on a store of its own."""
    path = tmp_path / "a.wav"
    soundfile.write(path, numpy.linspace(-0.5, 0.5, 1600), 16000, subtype="PCM_16")
    with sl.use(store=tmp_path / "store"):
        yield path


def _slower(given: Any) -> Result:  # noqa: ANN401 - a path or a sound
    made: Result = sl.signal.resample(given, target_rate=8000)
    return made


def _filtered(given: Any) -> Result:  # noqa: ANN401 - as above
    made: Result = sl.signal.filter(given, kind="lowpass", cutoff_hz=(1000.0,))
    return made


def _tasks(made: Result) -> list[str]:
    return [n.call.task for n in _entries(made.lineage())]


def _entries(lineage: Lineage) -> list[EntryNode]:
    return [n for n in lineage.nodes if isinstance(n, EntryNode)]


def _read(made: Result) -> dict[str, str | None]:
    """Return, by input port, the task whose result the call read, or what it says of a source."""
    top, *_ = nodes = made.lineage().nodes
    assert isinstance(top, EntryNode)
    found = {e.port: nodes[e.node] for e in top.inputs}
    return {p: n.call.task if isinstance(n, EntryNode) else getattr(n, "name", None) for p, n in found.items()}


def _sources(lineage: Lineage) -> list[str | None]:
    return [n.name for n in lineage.nodes if isinstance(n, SourceNode)]


def test_a_value_handed_on_names_the_result_it_came_from(sound: Path) -> None:
    """Over three calls the lineage goes back to the file, and each step is what its own call read."""
    first = _slower(sound)
    second = _filtered(first.outputs["series"])
    third = _slower(second.outputs["filtered"])
    lineage = third.lineage()
    entries = _entries(lineage)
    assert [n.stored.entry for n in entries] == [third.entry, second.entry, first.entry]
    assert all(n.first_inputs is None for n in entries)
    assert lineage.complete and _sources(lineage) == [NOT_KNOWN]


def test_a_value_handed_on_has_the_key_of_an_equal_one(sound: Path) -> None:
    """Served from the store when an equal value of no known source came first, the call says both."""
    value = _slower(sound).outputs["series"]
    plain = _filtered(copy.deepcopy(value))
    linked = _filtered(value)
    assert linked.entry == plain.entry and linked.reused is not None
    assert _tasks(plain) == ["signal.filter"]
    top = _entries(linked.lineage())[0]
    assert top.first_inputs is not None and _tasks(linked) == ["signal.filter", "signal.resample"]


def test_the_activity_says_what_the_call_read(sound: Path) -> None:
    """The provenance of the second call's run names the first entry as one of another run, and passes the check."""
    first = _slower(sound)
    second = _filtered(first.outputs["series"])
    runs = [p.parent for p in second.store.rglob("plan.json")]
    assert len(runs) == 2 and all(check_provenance(run).problems == () for run in runs)
    texts = [p.read_text() for run in runs for p in (run / "prov").rglob("*") if p.is_file()]
    assert any(EXTERNAL_ATTRIBUTE in t and first.checksum in t for t in texts)


@pytest.mark.parametrize(
    "copied", [copy.copy, copy.deepcopy, lambda v: v.model_copy()], ids=["copy", "deepcopy", "model_copy"]
)
def test_a_copy_is_not_known(sound: Path, copied: Callable[[object], object]) -> None:
    """An equal value that is another object names no result."""
    made = _filtered(copied(_slower(sound).outputs["series"]))
    assert _tasks(made) == ["signal.filter"] and _sources(made.lineage()) == [NOT_KNOWN]


def test_a_value_changed_in_place_is_not_known(sound: Path) -> None:
    """The object is the one that was given out, and it no longer holds what the entry records."""
    value, other = _slower(sound).outputs["series"], _filtered(sound).outputs["filtered"]
    vars(value).update(vars(other))
    assert _tasks(_filtered(value)) == ["signal.filter"]


def _transcribed(given: Any) -> Result:  # noqa: ANN401 - as above
    made: Result = sl.audio.speech_to_text(given, language="en")
    return made


def _scored(said: Any) -> Result:  # noqa: ANN401 - as above
    made: Result = sl.metrics.wer(said, said)
    return made


@pytest.fixture
def recognizer(sound: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """The stub of a recognizer in place of the default model's backend."""
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(p for p in sys.path if p))
    with stubbed({("audio.speech_to_text", "transformers"): canned_cut_off_fixture.__name__}, tmp_path, monkeypatch):
        yield sound


@pytest.mark.parametrize("before", [_slower, _filtered])
def test_times_made_from_processed_sound_name_their_source(sound: Path, before: Callable[[Any], Result]) -> None:
    """Spans of a resampled or filtered sound are stored on another clock than they are given out on."""
    series: Any = next(iter(before(sound).outputs.values()))
    spans: Any = sl.signal.windows(series, length_s=0.02).outputs["windows"]
    made = sl.signal.mask_by_label(series, spans)
    assert _read(made)["spans"] == "signal.windows" and _sources(made.lineage()) == [NOT_KNOWN]
    assert made.entry == sl.signal.mask_by_label(copy.deepcopy(series), copy.deepcopy(spans)).entry
    moved = spans.start_ns.copy()
    moved[0] += 1
    vars(spans)["start_ns"] = moved
    changed = sl.signal.mask_by_label(series, spans)
    assert _read(changed) == {**_read(made), "spans": NOT_KNOWN}


def test_a_transcript_of_processed_sound_names_its_source(recognizer: Path) -> None:
    """Its times are in the segments, each on the clock; one moved in place is no longer what was given out."""
    said = _transcribed(_filtered(recognizer).outputs["filtered"]).outputs["transcript"]
    assert isinstance(said, Transcript)
    assert _read(_scored(said)) == dict.fromkeys(("reference", "hypothesis"), "audio.speech_to_text")
    segment = said.segments[0]
    assert segment.span is not None
    span = segment.span.model_copy(update={"end_ns": segment.span.end_ns - 1})
    vars(said)["segments"] = (segment.model_copy(update={"span": span}), *said.segments[1:])
    assert _read(_scored(said)) == dict.fromkeys(("reference", "hypothesis"), NOT_KNOWN)


def test_equal_values_of_two_results_each_name_their_own(sound: Path) -> None:
    """Two results of one content are not mixed up."""
    once = _slower(sound)
    twice = _slower(once.outputs["series"])
    values = [once.outputs["series"], twice.outputs["series"]]
    assert len({input_identity(v) for v in values}) == 1 and once.entry != twice.entry
    of_once, of_twice = map(_filtered, values)
    assert of_once.entry == of_twice.entry
    for made, given in ((of_once, once), (of_twice, twice)):
        top, behind, *_ = made.lineage().nodes
        assert isinstance(top, EntryNode) and isinstance(behind, EntryNode)
        assert [e.node for e in top.inputs] == [1] and behind.stored.entry == given.entry


def test_a_result_served_from_the_store_is_named_too(sound: Path) -> None:
    """After a restart the first call computes nothing, and what it gives out still names it."""
    _slower(sound)
    HANDED.clear()
    again = _slower(sound)
    assert again.reused is not None
    assert _tasks(_filtered(again.outputs["series"])) == ["signal.filter", "signal.resample"]


def test_a_result_of_another_store_is_not_known(sound: Path, tmp_path: Path) -> None:
    """Its entry is not in the store of the second call, which reads the value and names no result."""
    value = _slower(sound).outputs["series"]
    with sl.use(store=tmp_path / "other"):
        assert _tasks(_filtered(value)) == ["signal.filter"]


def test_what_was_given_out_is_forgotten_with_the_value(sound: Path) -> None:
    """The link keeps no value in memory."""
    gc.collect()
    before = len(HANDED)
    made = _slower(sound)
    assert len(HANDED) == before + 1
    del made
    gc.collect()
    assert len(HANDED) == before
