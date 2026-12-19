"""`pipelines.voice_activity` against 1.x `detect_human_voice_activity_in_audios` on LibriSpeech recordings."""

import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy
import pytest
import soundfile
from senselab._api.facade import session
from senselab._api.packaged import CATALOGUE
from senselab.audio.tasks.speaker_diarization.pyannote import EXPECTED_RATE, MODEL_ID, SEGMENTATION_STEP_SAMPLES
from senselab.audio.tasks.speaker_diarization.turns import frame_step_ns
from senselab.pipelines import voice_activity
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.wire import from_wire_form
from senselab_core.runtime.compare import RunConfigFile, Threshold
from senselab_core.runtime.fetch import DataManifest, default_cache_root, fetch
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.consolidation import load_inventory
from senselab_core.testing.golden import check_reference, check_resolved, reference_python, run_golden

import senselab as sl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
MEMBERS = HERE.parent / "consolidation" / "members.yaml"
LIBRISPEECH = ROOT / "benchmarks" / "manifests" / "librispeech-test-clean.yaml"
GENERATOR = ROOT / "benchmarks" / "voice_activity_golden_1x.py"
RECORDINGS = 3
"""How many two-speaker recordings each parity run compares."""
NS = 1_000_000_000
RATE = EXPECTED_RATE
ONE_X_PYTHON = "VOICE_ACTIVITY_1X_PYTHON"
"""The variable naming the interpreter of the synced 1.x checkout of `REFERENCE_1X`."""
MODULE_1X = "senselab.audio.tasks.voice_activity_detection"
"""The 1.x module a reference interpreter imports and a 2.x one lacks."""
REFERENCE_1X = "c4bb902b71725dd758dfad92b9f6fc182c71fef6"
"""The alpha commit the parity runs against: the 1.x parent of the Task 1 mark, which is a 2.x commit."""
Pairs = list[tuple[int, int]]


def _device_params() -> list[str]:
    torch = pytest.importorskip("torch")
    return ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]


def union_ns(segments: Sequence[Sequence[float]]) -> Pairs:
    """Return the times 1.x's `(start_s, end_s)` segments cover, as ns `(start, end)` pairs in normal form.

    The pairs are sorted and neither overlap nor touch; an empty segment covers nothing.
    """
    merged: Pairs = []
    for start, end in sorted((round(s * NS), round(e * NS)) for s, e in segments if round(e * NS) > round(s * NS)):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def compare_voice(item_id: str, expected: Sequence[Sequence[float]], got: Intervals, bound: Threshold) -> int:
    """Check `got` against the union of the 1.x `expected` segments and return the largest boundary difference in ns.

    Raises:
        AssertionError: another number of intervals, or a boundary beyond `bound`.
    """
    wanted = union_ns(expected)
    found = list(zip(got.start_ns.tolist(), got.end_ns.tolist(), strict=True))
    assert len(found) == len(wanted), (item_id, len(found), len(wanted))
    worst = 0
    for (start, end), (want_start, want_end) in zip(found, wanted, strict=True):
        for here, there in ((start, want_start), (end, want_end)):
            assert abs(here - there) <= bound.atol + bound.rtol * abs(there), (item_id, here, there)
            worst = max(worst, abs(here - there))
    return worst


def require_a_merge(segments_1x: Sequence[int], intervals_2x: Sequence[int]) -> None:
    """Check that the union merged on at least one item: fewer intervals than 1.x segments, and never more.

    Raises:
        AssertionError: an item with more intervals than segments, or none with fewer, which would pass a pipeline
            that dropped the union.
    """
    assert all(n <= m for n, m in zip(intervals_2x, segments_1x, strict=True)), (segments_1x, intervals_2x)
    assert any(n < m for n, m in zip(intervals_2x, segments_1x, strict=True)), (segments_1x, intervals_2x)


def _golden(device: str, directory: Path) -> dict[str, Any]:
    python = reference_python(ONE_X_PYTHON, REFERENCE_1X, MODULE_1X)
    archive = fetch(DataManifest.load(LIBRISPEECH), cache_root=default_cache_root())["test-clean.tar.gz"]
    revision = CATALOGUE.entry(MODEL_ID).revision
    golden = run_golden(
        python,
        GENERATOR,
        archive,
        RECORDINGS,
        directory / f"voice-{device}.json",
        MODEL_ID,
        revision,
        device,
        device=device,
    )
    check_resolved(golden, {MODEL_ID: revision})
    assert golden["device"] == device
    return golden


def _samples(item: Mapping[str, Any]) -> numpy.ndarray:
    return numpy.frombuffer(bytes.fromhex(item["samples"]), dtype="<f8").astype(numpy.float32)


def _over_records(*, beside_diarize: bool = False) -> sl.Pipeline:
    """Return a pipeline running `voice_activity` on each record's `audio`; `beside_diarize` adds `audio.diarize`."""
    outer = sl.Pipeline("voice_of_each_record")
    audio = outer.map(outer.input("audio", "list[Audio]"))
    voice = outer.add(voice_activity.build(), audio=audio)
    outputs = {"voice": voice.out.voice}
    if beside_diarize:
        outputs["turns"] = outer.add(sl.audio.Diarize(), audio=audio).out.turns
    outer.output(**outputs)
    return outer


def _dataset(directory: Path, golden: Mapping[str, Any]) -> Any:  # noqa: ANN401 - a `sl.Dataset`
    rows = []
    for item in golden["items"]:
        path = directory / f"{item['id']}.wav"
        soundfile.write(path, _samples(item), RATE, subtype="FLOAT")
        rows.append({"id": item["id"], "inputs": {"audio": str(path)}})
    return sl.Dataset.from_records(rows)


@pytest.mark.usecase
@pytest.mark.model
@pytest.mark.parametrize("device", _device_params())
def test_member_detect_voice_activity_parity(
    device: str,
    tmp_path: Path,
    site_profile: Callable[..., ExecutionProfile],
    record_property: Callable[[str, object], None],
) -> None:
    """The pipeline's intervals are the union of 1.x's `VOICE` segments within `time_ns`, on each device."""
    member = next(m for g in load_inventory(MEMBERS).groups for m in g.members if m.name == "detect_voice_activity")
    assert (member.task, member.status) == ("pipelines/voice_activity.py", "ported")
    golden = _golden(device, tmp_path)
    bound = RunConfigFile.load().thresholds.by_name["time_ns"]
    with sl.use(execution=site_profile({"devices": [device]}), store=tmp_path / "store"):
        results = sl.run(_over_records(), _dataset(tmp_path, golden))
    assert not results.failures
    wired = results.outputs("voice")
    worst, counts = 0, []
    for item in golden["items"]:
        raw = wired[item["id"]]
        assert isinstance(raw, Mapping), (item["id"], raw)
        got = from_wire_form(raw)
        assert isinstance(got, Intervals), (item["id"], got)
        worst = max(worst, compare_voice(item["id"], item["segments"], got, bound))
        assert set(got.label.tolist()) == {voice_activity.LABEL}, item["id"]
        counts.append(len(got.start_ns))
    record_property("max_boundary_difference_ns", worst)
    record_property("segments_1x", [len(i["segments"]) for i in golden["items"]])
    record_property("intervals_2x", counts)
    require_a_merge([len(i["segments"]) for i in golden["items"]], counts)


@pytest.mark.usecase
@pytest.mark.model
def test_diarization_vad_runs_diarize_once_on_real_weights(
    tmp_path: Path, site_profile: Callable[..., ExecutionProfile], record_property: Callable[[str, object], None]
) -> None:
    """Beside `audio.diarize` on the same recordings, the nested pipeline's diarize job is served, not run again."""
    golden = _golden("cpu", tmp_path)
    with sl.use(execution=site_profile({"devices": ["cpu"]}), store=tmp_path / "store"):
        started = sl.plan(_over_records(beside_diarize=True), _dataset(tmp_path, golden)).run(
            session().pool, store=session().store
        )
        started.wait()
    ended = [(e.node, e.kind) for e in started.events() if e.kind in ("finished", "cache_hit")]
    diarizations = sorted((n, k) for n, k in ended if n and n.endswith("diarize"))
    record_property("diarize_events", [f"{n}:{k}" for n, k in diarizations])
    assert [k for _, k in diarizations].count("finished") == RECORDINGS
    assert [k for _, k in diarizations].count("cache_hit") == RECORDINGS


def _expected(segments: Sequence[Sequence[float]]) -> Intervals:
    pairs = union_ns(segments)
    return Intervals(
        start_ns=numpy.array([s for s, _ in pairs], dtype=numpy.int64),
        end_ns=numpy.array([e for _, e in pairs], dtype=numpy.int64),
        label=numpy.zeros(len(pairs), dtype=numpy.int64),
        clock_id="c",
        time_step_ns=frame_step_ns(SEGMENTATION_STEP_SAMPLES, RATE),
    )


BOUND = RunConfigFile.load().thresholds.by_name["time_ns"]


@pytest.mark.logic
def test_a_2x_interpreter_is_refused_as_the_1x_reference() -> None:
    """This environment is 2.x: it has no `senselab.audio.tasks.voice_activity_detection`, so it is not a reference."""
    with pytest.raises(AssertionError, match=REFERENCE_1X):
        check_reference(sys.executable, REFERENCE_1X, MODULE_1X)


@pytest.mark.logic
def test_the_1x_segments_are_united_before_they_are_compared() -> None:
    """Overlapping and touching segments are one interval, separate ones stay two, an empty one covers nothing."""
    assert union_ns([[1.0, 2.0], [2.0, 3.0], [2.5, 2.7], [4.0, 5.0], [6.0, 6.0]]) == [
        (1 * NS, 3 * NS),
        (4 * NS, 5 * NS),
    ]
    assert union_ns([[4.0, 5.0], [1.0, 2.0]]) == [(1 * NS, 2 * NS), (4 * NS, 5 * NS)]


@pytest.mark.logic
def test_the_union_must_have_merged_on_some_item() -> None:
    """Equal counts everywhere, or more intervals than segments anywhere, fail; one merge among others passes."""
    require_a_merge([3, 7, 7], [3, 6, 7])
    for segments, intervals in (([3, 7], [3, 7]), ([3, 7], [4, 6]), ([3, 7], [2, 8])):
        with pytest.raises(AssertionError):
            require_a_merge(segments, intervals)
    with pytest.raises(ValueError, match="longer"):
        require_a_merge([3, 7], [3])


@pytest.mark.logic
def test_the_voice_is_compared_in_count_and_in_both_boundaries() -> None:
    """Equal intervals pass and report their largest difference; another count or a boundary past the bound fails."""
    segments = [[0.5, 2.0], [2.0, 3.5], [5.0, 6.0]]
    assert compare_voice("u", segments, _expected(segments), BOUND) == 0
    shifted = _expected([[0.5004, 3.5], [5.0, 6.0]])
    assert compare_voice("u", segments, shifted, BOUND) == pytest.approx(400_000)
    with pytest.raises(AssertionError, match="u"):
        compare_voice("u", segments, _expected([[0.5, 3.5]]), BOUND)
    with pytest.raises(AssertionError, match="u"):
        compare_voice("u", segments, _expected([[0.5, 3.5], [5.0, 6.002]]), BOUND)
    with pytest.raises(AssertionError, match="u"):
        compare_voice("u", segments, _expected([[0.502, 3.5], [5.0, 6.0]]), BOUND)
