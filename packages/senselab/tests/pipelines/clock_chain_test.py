"""Times found on a derived copy of a recording place on the recording itself when the copy keeps its clock.

Each job runs on canonical clocks and its results are served on the clocks its inputs carry in that run.
"""

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy
import pytest
import soundfile
from senselab._api.facade import session
from senselab_core.kernel._base import Frozen
from senselab_core.kernel.content import input_identity
from senselab_core.kernel.dataset import Record
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.time import TimeAnchor
from senselab_core.runtime.audio_io import open_audio
from senselab_core.runtime.execution.executor import FaultRecord
from senselab_core.runtime.execution.results import Output, ResultSet
from senselab_core.runtime.execution.run import start
from senselab_core.runtime.profiles import ExecutionProfile

import senselab as sl

RATE = 44_100
SECONDS = 3
SESSION = TimeAnchor(clock_id="session", absolute_start_ns=10**15)
"""A caller's clock for a recording: a session's, with a known absolute start inside the I-JSON range."""
OTHER = TimeAnchor(clock_id="other-session", absolute_start_ns=2 * 10**15)
SITE_PROFILE = "SENSELAB_TEST_PROFILE"
"""A site profile to run these pipelines on (its pool, across nodes); unset, the packaged laptop profile."""
PRESENT = 1_700_000_000 * 10**9
"""A present-day absolute start in ns since the epoch, past 2**53."""


def _wav(path: Path, swap: bool = False) -> Path:
    """Write a stereo recording of two tones and return its path; `swap` exchanges its channels (one mono mix)."""
    t = numpy.arange(RATE * SECONDS) / RATE
    left, right = (0.3 * numpy.sin(2 * numpy.pi * f * t) for f in (440, 660))
    pair = [right, left] if swap else [left, right]
    soundfile.write(path, numpy.stack(pair, axis=1).astype(numpy.float32), RATE, subtype="FLOAT")
    return path


def _chain(series: Any, *, crop: bool = True) -> sl.Pipeline:  # noqa: ANN401 - a pipeline input
    """Return mono, resampled, windows of it, their union, and a crop of `series` at the windows."""
    pipeline = sl.Pipeline("copy_then_original")
    audio = series(pipeline)
    mono = pipeline.add(sl.signal.Channels(op="mean"), series=audio)
    rated = pipeline.add(sl.signal.Resample(target_rate=16_000), series=mono.out.channels)
    windows = pipeline.add(sl.signal.Windows(length_s=1.0, hop_s=1.0), series=rated.out.series)
    union = pipeline.add(sl.signal.Spans(op="union", label="w"), spans=[windows.out.windows])
    outputs = {
        "mono": mono.out.channels,
        "rated": rated.out.series,
        "windows": windows.out.windows,
        "union": union.out.spans,
    }
    if crop:
        clips = pipeline.add(sl.signal.Crop(), series=audio, spans=windows.out.windows)
        outputs |= {"clips": clips.out.clips, "extents": clips.out.extents}
    pipeline.output(**outputs)
    return pipeline


def _mapped(pipeline: sl.Pipeline) -> Any:  # noqa: ANN401 - a pipeline input
    return pipeline.map(pipeline.input("audio", "list[Audio]"))


def _run(pipeline: sl.Pipeline, store: Path, rows: list[dict[str, Any]], *held: object, **inputs: object) -> ResultSet:
    """Run `pipeline` over `rows` and the broadcast `inputs`, each file of `held` read on the anchor it holds."""
    site = os.environ.get(SITE_PROFILE)
    execution = ExecutionProfile.load(Path(site) if site else "laptop", {"devices": ["cpu"]})
    with sl.use(execution=execution, store=store):
        placed = sl.plan(pipeline, sl.Dataset.from_records(rows), inputs=inputs)
        values = {**placed.live, **{input_identity(v): v for v in held}} if held else None
        started = start(placed, session().pool, store=session().store, values=values)
        started.wait()
        return started.results()


def _ran(pipeline: sl.Pipeline, store: Path, rows: list[dict[str, Any]], *held: object) -> ResultSet:
    results = _run(pipeline, store, rows, *held)
    assert not results.failures, results.failures
    return results


def _on(audio: Path, anchor: TimeAnchor) -> object:
    """Return the recording of `audio` on `anchor`, as a caller holds it."""
    return open_audio(str(audio)).model_copy(update={"anchor": anchor})


def _one(wav: Path) -> list[dict[str, Any]]:
    return [{"id": "a", "inputs": {"audio": str(wav)}}]


def _outputs(results: ResultSet, record: str = "a") -> Mapping[str, Any]:
    found = next(o for r, o in results if r.id == record)
    assert isinstance(found, Output)
    return found.outputs


def _kinds(results: ResultSet, node: str) -> list[str]:
    """Return the terminal kind (`finished`, `cache_hit`) of each job of `node` in the run's last attempt."""
    assert results.run is not None
    events = results.run.events()
    last = max(e.ordinal for e in events)
    return [e.kind for e in events if e.ordinal == last and e.node == node and e.kind in {"finished", "cache_hit"}]


def _stored(results: ResultSet) -> list[dict[str, object]]:
    """Return every stored output form of the run's entries, as the store holds them."""
    assert results.run is not None
    found: list[dict[str, object]] = []
    for event in results.run.events():
        if event.entry is not None and event.output is not None:
            held = results.run.entry(event.entry, event.output)
            assert held is not None
            found.append(held[0])
    return found


def _clocks(form: object) -> set[str]:
    """Return every `clock_id` a stored form or a value names."""
    form = form.model_dump() if isinstance(form, Frozen) else form
    if isinstance(form, Mapping):
        own = {form["clock_id"]} if isinstance(form.get("clock_id"), str) else set()
        return own.union(*(_clocks(v) for v in form.values()))
    if isinstance(form, list | tuple):
        return set().union(*(_clocks(v) for v in form))
    return set()


def _absolute(form: object) -> list[int]:
    """Return every known absolute start the anchors of a stored form or a value name."""
    form = form.model_dump() if isinstance(form, Frozen) else form
    if isinstance(form, Mapping):
        own = [form["absolute_start_ns"]] if form.get("absolute_start_ns") is not None else []
        return own + [s for v in form.values() for s in _absolute(v)]
    if isinstance(form, list | tuple):
        return [s for v in form for s in _absolute(v)]
    return []


@pytest.mark.logic
def test_windows_of_a_mono_resampled_copy_crop_the_recording_it_was_made_from(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The copy is made by `signal.channels` and `signal.resample`, which keep the recording's clock."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    wav = _wav(tmp_path / "a.wav")
    results = _ran(_chain(_mapped), tmp_path / "store", _one(wav))
    identity = open_audio(str(wav)).identity
    out = _outputs(results)
    assert len(out["clips"]) == SECONDS
    assert _clocks(out["extents"]) == _clocks(out["windows"]) == _clocks(out["union"]) == {identity}


@pytest.mark.logic
def test_every_output_of_a_chain_is_served_on_the_callers_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A recording on a session's clock: every output is served on it, and no entry holds the session or its time.

    A clip is on its own clock, with its absolute start the session's plus its start.
    """
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    wav = _wav(tmp_path / "a.wav")
    results = _ran(_chain(_mapped), tmp_path / "store", _one(wav), _on(wav, SESSION))
    out = _outputs(results)
    for port in ("mono", "rated"):
        assert out[port].anchor == SESSION
    for port in ("windows", "union", "extents"):
        assert _clocks(out[port]) == {"session"}
    assert SESSION.absolute_start_ns is not None
    starts = sorted(_absolute(out["clips"]))
    assert starts == [SESSION.absolute_start_ns + s * 10**9 for s in range(SECONDS)]
    stored = _stored(results)
    assert stored and not any("session" in _clocks(s) for s in stored)
    assert not [s for s in _absolute([s for s in stored if "clips" not in s]) if s is not None]


@pytest.mark.logic
def test_one_content_under_a_session_anchor_then_standalone_is_one_computation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The second run is served every node from the first's entries, each output on its own run's clock."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    wav = _wav(tmp_path / "a.wav")
    pipeline = _chain(_mapped, crop=False)
    first = _ran(pipeline, tmp_path / "store", _one(wav), _on(wav, SESSION))
    assert all(_kinds(first, n) == ["finished"] for n in ("channels", "resample", "windows", "spans"))
    alone = open_audio(str(wav))
    second = _ran(pipeline, tmp_path / "store", _one(wav))
    assert all(_kinds(second, n) == ["cache_hit"] for n in ("channels", "resample", "windows", "spans"))
    assert _clocks(_outputs(first)["union"]) == {"session"}
    assert _clocks(_outputs(second)["union"]) == {alone.identity}
    assert _outputs(second)["rated"].anchor == alone.anchor


@pytest.mark.logic
def test_twins_of_two_lineages_are_each_served_on_their_own_recordings_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two files with one mono mix: their `resample` jobs share one entry, and each record's windows its own clock."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    a, b = _wav(tmp_path / "a.wav"), _wav(tmp_path / "b.wav", swap=True)
    rows = [{"id": "a", "inputs": {"audio": str(a)}}, {"id": "b", "inputs": {"audio": str(b)}}]
    results = _ran(_chain(_mapped, crop=False), tmp_path / "store", rows)
    assert sorted(_kinds(results, "resample")) == ["cache_hit", "finished"]
    for record, wav in (("a", a), ("b", b)):
        identity = open_audio(str(wav)).identity
        assert _clocks(_outputs(results, record)["windows"]) == {identity}
        assert _outputs(results, record)["rated"].anchor.clock_id == identity


@pytest.mark.logic
def test_a_second_lineage_after_a_first_run_is_served_on_its_own_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A later run over another recording of one mono mix is served every node after the mix, on its own clock."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    a, b = _wav(tmp_path / "a.wav"), _wav(tmp_path / "b.wav", swap=True)
    pipeline = _chain(_mapped, crop=False)
    _ran(pipeline, tmp_path / "store", _one(a))
    second = _ran(pipeline, tmp_path / "store", [{"id": "b", "inputs": {"audio": str(b)}}])
    assert all(_kinds(second, n) == ["cache_hit"] for n in ("resample", "windows", "spans"))
    assert _clocks(_outputs(second, "b")["union"]) == {open_audio(str(b)).identity}


def _cut() -> sl.Pipeline:
    pipeline = sl.Pipeline("cut")
    clips = pipeline.add(sl.signal.Crop(), series=_mapped(pipeline), spans=pipeline.input("spans", "Intervals"))
    pipeline.output(extents=clips.out.extents)
    return pipeline


@pytest.mark.logic
@pytest.mark.parametrize("order", [("co-timed", "independent"), ("independent", "co-timed")])
def test_one_key_co_timed_in_one_run_and_independent_in_another_is_refused_only_there(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, order: tuple[str, str]
) -> None:
    """Spans on a session's clock and a recording: co-timed when it is on that clock, refused when it is not.

    Both runs key the job alike; the refusal is made before the store is read, so it holds whichever ran first.
    """
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    wav = _wav(tmp_path / "a.wav")
    spans = Intervals(start_ns=[0], end_ns=[10**9], label=["w"], clock_id="session", time_step_ns=1)
    held = {"co-timed": (_on(wav, SESSION),), "independent": ()}
    for case in order:
        results = _run(_cut(), tmp_path / "store", _one(wav), *held[case], spans=spans)
        if case == "co-timed":
            assert not results.failures and _clocks(_outputs(results)["extents"]) == {"session"}
        else:
            [(_, failure)] = results.failures
            assert failure.type == "InconsistentInputs" and _kinds(results, "crop") == []


@pytest.mark.logic
def test_a_clip_of_one_content_in_a_second_session_has_that_sessions_absolute_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same recording on two sessions' clocks: each run's clips start at its own session's absolute time."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    wav = _wav(tmp_path / "a.wav")
    pipeline = _chain(_mapped)
    first = _ran(pipeline, tmp_path / "store", _one(wav), _on(wav, SESSION))
    second = _ran(pipeline, tmp_path / "store", _one(wav), _on(wav, OTHER))
    assert _kinds(second, "crop") == ["cache_hit"]
    assert sorted(_absolute(_outputs(first)["clips"]))[0] == SESSION.absolute_start_ns
    assert sorted(_absolute(_outputs(second)["clips"]))[0] == OTHER.absolute_start_ns
    assert not [s for s in _absolute(_stored(second)) if s is not None]


@pytest.mark.logic
def test_a_crop_of_a_recording_with_a_present_day_absolute_start_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A recording anchored at a present-day absolute time is cropped like any other."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    wav = _wav(tmp_path / "a.wav")
    present = TimeAnchor(clock_id="session", absolute_start_ns=PRESENT)
    out = _outputs(_ran(_chain(_mapped), tmp_path / "store", _one(wav), _on(wav, present)))
    assert sorted(_absolute(out["clips"])) == [PRESENT + s * 10**9 for s in range(SECONDS)]


def _tiled(path: Path) -> Path:
    """Write a stereo recording of one second of a tone repeated `SECONDS` times: its one-second clips are one value."""
    t = numpy.arange(RATE) / RATE
    block = numpy.stack([0.3 * numpy.sin(2 * numpy.pi * 440 * t), 0.2 * numpy.sin(2 * numpy.pi * 660 * t)], axis=1)
    soundfile.write(path, numpy.tile(block, (SECONDS, 1)).astype(numpy.float32), RATE, subtype="FLOAT")
    return path


def _union(pipeline: sl.Pipeline, windows: Any) -> None:  # noqa: ANN401 - a node's output
    union = pipeline.add(sl.signal.Spans(op="union", label="w"), spans=pipeline.gather(windows))
    pipeline.output(union=union.out.spans)


def _counted(pipeline: sl.Pipeline, windows: Any, measures: int) -> None:  # noqa: ANN401 - a node's output
    """Add a rule read from each of `measures` gathered values alone, by a task that compares no clock across them."""
    names = tuple(f"m{i}" for i in range(measures))
    rule = {"measure": names[-1], "column": None, "statistic": "count", "op": ">", "value": 0.0}
    rules: Any = [{**rule, "if_missing": False, "reason": "some"}]
    read = pipeline.add(sl.labels.CheckRules(names=names, rules=rules), measures=pipeline.gather(windows))
    pipeline.output(evidence=read.out.evidence)


def _refused_union(results: ResultSet) -> None:
    """Check that `signal.spans`, which reads times across its inputs, refused two starts under one clock."""
    [(_, failure)] = results.failures
    assert isinstance(failure, FaultRecord) and failure.type == "AmbiguousClock"
    assert "`signal.place`" in failure.message
    assert _kinds(results, "spans") == []


def _gathered(*, union: bool) -> sl.Pipeline:
    """Return mono, resampled, windows per record, and the union of two records' windows or a rule over them."""
    pipeline = sl.Pipeline("gathered")
    mono = pipeline.add(sl.signal.Channels(op="mean"), series=_mapped(pipeline))
    rated = pipeline.add(sl.signal.Resample(target_rate=16_000), series=mono.out.channels)
    windows = pipeline.add(sl.signal.Windows(length_s=1.0, hop_s=1.0), series=rated.out.series)
    pipeline.output(rated=rated.out.series)
    if union:
        _union(pipeline, windows.out.windows)
    else:
        _counted(pipeline, windows.out.windows, 2)
    return pipeline


def _clips(*, union: bool) -> sl.Pipeline:
    """Return a clip per second, windows of each clip, and the union of the windows or a rule over them."""
    pipeline = sl.Pipeline("clips")
    audio = _mapped(pipeline)
    windows = pipeline.add(sl.signal.Windows(length_s=1.0, hop_s=1.0), series=audio)
    clips = pipeline.add(sl.signal.Crop(), series=audio, spans=windows.out.windows)
    each = pipeline.add(sl.signal.Windows(length_s=0.5, hop_s=0.5), series=pipeline.map(clips.out.clips))
    pipeline.output(clips=clips.out.clips)
    if union:
        _union(pipeline, each.out.windows)
    else:
        _counted(pipeline, each.out.windows, SECONDS)
    return pipeline


def _shared(results: ResultSet, name: str) -> Mapping[str, Any]:
    found = results.shared[name]
    assert isinstance(found, Output), found
    return found.outputs


def _unbound(results: ResultSet, node: str) -> set[str]:
    assert results.run is not None
    return {c for e in results.run.events() if e.node == node for c in e.unbound_clocks}


@pytest.mark.logic
def test_a_reader_of_a_nested_pipelines_twins_never_takes_one_twins_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two files with one mono mix: outside the pipeline holding the twins, their reader's clock is left unbound.

    pydra names no producer for a value resolved through a nested pipeline, so the twins' frames are merged; with one
    record the reader is on that record's recording.
    """
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    inner = sl.Pipeline("inner")
    mono = inner.add(sl.signal.Channels(op="mean"), series=inner.input("audio", "Audio"))
    rated = inner.add(sl.signal.Resample(target_rate=16_000), series=mono.out.channels)
    inner.output(rated=rated.out.series)
    outer = sl.Pipeline("outer")
    nested = outer.add(inner, audio=_mapped(outer))
    windows = outer.add(sl.signal.Windows(length_s=1.0, hop_s=1.0), series=nested.out.rated)
    outer.output(windows=windows.out.windows)
    a, b = _wav(tmp_path / "a.wav"), _wav(tmp_path / "b.wav", swap=True)
    rows = [{"id": "a", "inputs": {"audio": str(a)}}, {"id": "b", "inputs": {"audio": str(b)}}]
    results = _ran(outer, tmp_path / "store", rows)
    served = [_clocks(_outputs(results, record)["windows"]) for record in ("a", "b")]
    assert served[0] == served[1] and served[0] <= _unbound(results, "windows")
    assert not served[0] & {open_audio(str(a)).identity, open_audio(str(b)).identity}
    alone = _ran(outer, tmp_path / "alone", rows[:1])
    assert _clocks(_outputs(alone, "a")["windows"]) == {open_audio(str(a)).identity}


@pytest.mark.logic
def test_a_gather_of_twins_on_two_sessions_leaves_their_shared_clock_unbound_on_any_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One mono mix on two sessions' clocks: a task that compares no clock runs, and the union of both is refused."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    a, b = _wav(tmp_path / "a.wav"), _wav(tmp_path / "b.wav", swap=True)
    rows = [{"id": "a", "inputs": {"audio": str(a)}}, {"id": "b", "inputs": {"audio": str(b)}}]
    served = []
    for store in ("one", "one", "two"):
        results = _ran(_gathered(union=False), tmp_path / store, rows, _on(a, SESSION), _on(b, OTHER))
        canonical = _outputs(results, "a")["rated"].identity
        assert _outputs(results, "b")["rated"].identity == canonical
        assert _unbound(results, "check_rules") == {canonical}
        served.append(list(_shared(results, "evidence")["evidence"].label))
    assert served[0] == served[1] == served[2]
    _refused_union(_run(_gathered(union=True), tmp_path / "one", rows, _on(a, SESSION), _on(b, OTHER)))


@pytest.mark.logic
def test_a_gather_of_one_file_twice_under_one_anchor_is_served_live(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two records of one file on one session's clock bind its clocks alike: the union is on it, store or none."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    a = _wav(tmp_path / "a.wav")
    rows = [{"id": "a", "inputs": {"audio": str(a)}}, {"id": "b", "inputs": {"audio": str(a)}}]
    served = []
    for store in ("one", "one", "two"):
        results = _ran(_gathered(union=True), tmp_path / store, rows, _on(a, SESSION))
        served.append(_shared(results, "union")["union"])
        assert _clocks(served[-1]) == {"session"} and _unbound(results, "spans") == set()
    assert len({(*s.start_ns, *s.end_ns) for s in served}) == 1


@pytest.mark.logic
def test_identical_clips_each_keep_their_own_absolute_start_through_a_map_and_a_gather(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Clips of one value at three starts of a present-day recording are each served at their own start.

    So is each element job's result; the entry holds no start; a gather of per-clip results leaves the clip unbound,
    and their union is refused.
    """
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    wav = _tiled(tmp_path / "a.wav")
    present = TimeAnchor(clock_id="session", absolute_start_ns=PRESENT)
    _refused_union(_run(_clips(union=True), tmp_path / "store", _one(wav), _on(wav, present)))
    results = _ran(_clips(union=False), tmp_path / "store", _one(wav), _on(wav, present))
    out = _outputs(results)
    assert len({c.identity for c in out["clips"]}) == 1
    starts = [PRESENT + s * 10**9 for s in range(SECONDS)]
    assert [c.anchor.absolute_start_ns for c in out["clips"]] == starts
    assert not [s for s in _absolute(_stored(results)) if s is not None]
    assert results.run is not None
    framed = sorted(
        (e.job.element, a.absolute_start_ns)
        for e in results.run.events()
        if e.node == "windows_2" and e.job is not None and e.kind in {"finished", "cache_hit"}
        for f in e.port_frames.values()
        for _, a in f.pairs
    )
    assert [s for _, s in framed] == starts
    assert _unbound(results, "check_rules") == {out["clips"][0].identity}


@pytest.mark.logic
def test_a_twin_refused_by_clock_agreement_fails_its_own_record_and_no_other(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One mono mix: record a on the spans' session, b on its own clock. b's crop and its reader fail; a is served."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    pipeline = sl.Pipeline("refused")
    mono = pipeline.add(sl.signal.Channels(op="mean"), series=_mapped(pipeline))
    rated = pipeline.add(sl.signal.Resample(target_rate=16_000), series=mono.out.channels)
    clips = pipeline.add(sl.signal.Crop(), series=rated.out.series, spans=pipeline.input("spans", "Intervals"))
    union = pipeline.add(sl.signal.Spans(op="union", label="u"), spans=[clips.out.extents])
    pipeline.output(union=union.out.spans)
    a, b = _wav(tmp_path / "a.wav"), _wav(tmp_path / "b.wav", swap=True)
    rows = [{"id": "a", "inputs": {"audio": str(a)}}, {"id": "b", "inputs": {"audio": str(b)}}]
    spans = Intervals(start_ns=[0], end_ns=[10**9], label=["w"], clock_id="session", time_step_ns=1)
    results = _run(pipeline, tmp_path / "store", rows, _on(a, SESSION), open_audio(str(b)), spans=spans)
    assert _clocks(_outputs(results, "a")["union"]) == {"session"}
    [(record, failure)] = results.failures
    assert isinstance(record, Record) and record.id == "b"
    assert isinstance(failure, FaultRecord) and failure.type == "InconsistentInputs"
