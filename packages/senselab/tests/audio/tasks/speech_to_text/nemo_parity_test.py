"""`sortformer` and `canary-qwen` against 1.x `diarize_audios_with_nvidia_sortformer` and `CanaryQwenASR`."""

import importlib.util
import json
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy
import pytest
import soundfile
from senselab._api.packaged import CATALOGUE
from senselab.audio.tasks.speaker_diarization import sortformer as sf
from senselab.audio.tasks.speech_to_text import canary_qwen as cq
from senselab.metrics.tasks.der import DerParams, diarization_error
from senselab.metrics.tasks.wer import WerParams
from senselab.metrics.tasks.wer import score as wer_score
from senselab_core.kernel.results import Intervals, Transcript, TranscriptNode
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.compare import RunConfigFile, Threshold
from senselab_core.runtime.fetch import DataManifest, default_cache_root, fetch
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.consolidation import load_inventory
from senselab_core.testing.golden import check_reference, reference_python, run_golden
from senselab_core.testing.workers import RealWorkers

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
MEMBERS = HERE.parents[2] / "consolidation" / "members.yaml"
LIBRISPEECH = ROOT / "benchmarks" / "manifests" / "librispeech-test-clean.yaml"
GENERATOR = ROOT / "benchmarks" / "nemo_golden_1x.py"
HELPER = ROOT / "benchmarks" / "golden_1x.py"
CONVERSATION = ROOT / "tutorial_audio_files" / "english_conversation_higgs_audio_v2.wav"
UTTERANCES = 3
"""How many LibriSpeech utterances the transcription parity compares, and how many speakers the diarization draws on."""
GAP = 8_000
"""Samples of silence between concatenated speakers: half a second."""
OVERLAP_DELAY = 24_000
"""Samples by which the second speaker of the overlapped input starts after the first: a second and a half."""
NS = 1_000_000_000
RATE = 16_000
ONE_X_PYTHON = "NEMO_1X_PYTHON"
"""The variable naming the interpreter of the synced 1.x checkout of `REFERENCE_1X`."""
MODULES_1X = "senselab.audio.tasks.speaker_diarization.nvidia, senselab.audio.tasks.speech_to_text.canary_qwen"
"""The 1.x modules a reference interpreter imports and a 2.x one lacks."""
REFERENCE_1X = "c4bb902b71725dd758dfad92b9f6fc182c71fef6"
"""The alpha commit the parity runs against: the 1.x parent of the Task 1 mark, which is a 2.x commit."""
DIARIZE_PARAMS: dict[str, Any] = {
    "num_speakers": None,
    "min_speakers": None,
    "max_speakers": None,
    "backend_params": {},
}
ASR_PARAMS: dict[str, Any] = {"language": None, "timestamps": "none", "backend_params": {}}


def _helper() -> Any:  # noqa: ANN401 - the shared golden helper as a module
    spec = importlib.util.spec_from_file_location("golden_1x", HELPER)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def multi_speaker_inputs(
    speakers: Sequence[numpy.ndarray], conversation: numpy.ndarray
) -> list[tuple[str, numpy.ndarray]]:
    """Return the inputs with several speakers: `speakers` end to end, the first two overlapped, the conversation.

    The overlap starts the second speaker `OVERLAP_DELAY` samples after the first.
    """
    gap = numpy.zeros(GAP, dtype=numpy.float32)
    pieces = [part for speaker in speakers for part in (speaker, gap)][:-1]
    first, second = speakers[0], speakers[1]
    overlap = numpy.zeros(max(first.size, OVERLAP_DELAY + second.size), dtype=numpy.float32)
    overlap[: first.size] += first
    overlap[OVERLAP_DELAY : OVERLAP_DELAY + second.size] += second
    return [("concat", numpy.concatenate(pieces)), ("overlap", overlap), ("conversation", conversation)]


def speakers_of(item: Mapping[str, Any]) -> int:
    """Return how many distinct speakers the 1.x turns of `item` hold."""
    return len({who for who, _, _ in item["turns"]})


def require_overlapping_speakers(golden: Sequence[Mapping[str, Any]], got: Sequence[int]) -> None:
    """Check that some item has two or more speakers in the 1.x turns and some in the 2.x turns (`got` per item).

    Raises:
        AssertionError: 1.x or 2.x never separates two speakers, so a constant label would pass.
    """
    assert max(speakers_of(i) for i in golden) >= 2, "no 1.x item has two speakers"
    assert max(got) >= 2, "no 2.x item has two speakers"


def check_resolved(golden: Mapping[str, Any], pins: Mapping[str, str]) -> None:
    """Check that 1.x, loading by `main`, resolved each repository of `pins` to its pinned commit.

    Raises:
        AssertionError: a repository resolved to another commit, or not at all.
    """
    for repo, sha in pins.items():
        assert golden.get("resolved", {}).get(repo) == sha, (
            f"1.x resolved {repo} to {golden.get('resolved', {}).get(repo)}, not {sha}"
        )


def _device_params() -> list[str]:
    torch = pytest.importorskip("torch")
    return ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]


def _floats(hexed: str) -> numpy.ndarray:
    return numpy.frombuffer(bytes.fromhex(hexed), dtype="<f8")


def _reference_turns(item: Mapping[str, Any], clock_id: str) -> Intervals:
    """Return the 1.x turns of `item` ended at the audio's end at the latest, as 2.x turns lie inside the audio."""
    duration_ns = round(_floats(item["samples"]).size / RATE * NS)
    rows = sorted(item["turns"], key=lambda t: (t[1], t[2], t[0]))
    return Intervals(
        start_ns=numpy.array([min(duration_ns, round(s * NS)) for _, s, _ in rows], dtype=numpy.int64),
        end_ns=numpy.array([min(duration_ns, round(e * NS)) for _, _, e in rows], dtype=numpy.int64),
        label=numpy.array([str(who) for who, _, _ in rows], dtype=str),
        clock_id=clock_id,
        time_step_ns=sf.FRAME_STEP_NS,
    )


def compare_turns(item: Mapping[str, Any], got: Intervals, bound: Threshold) -> float:
    """Check `got` against the 1.x turns of `item` and return the diarization error rate of `got` against them.

    Raises:
        AssertionError: another list of speakers in order, or an error rate above `bound`, which any boundary off
            by more than the rate allows breaks.
    """
    expected = _reference_turns(item, got.clock_id)
    assert list(got.label) == list(expected.label), (item["id"], len(got.label), len(expected.label))
    errors, speech = diarization_error(expected, got, DerParams())
    rate = errors / speech
    assert abs(rate) <= bound.atol + bound.rtol * abs(rate), (item["id"], rate)
    return float(rate)


def _transcript(text: str) -> Transcript:
    return Transcript(segments=(TranscriptNode(text=text),) if text else ())


def compare_text(item: Mapping[str, Any], got: Transcript, bound: Threshold) -> float:
    """Check `got` against the 1.x text of `item` and return the word error rate of `got` against it.

    Raises:
        AssertionError: a word error rate above `bound`.
    """
    metric = wer_score({"reference": _transcript(item["text"]), "hypothesis": got}, WerParams())
    assert metric.value <= bound.atol + bound.rtol * metric.value, (item["id"], metric.value, item["text"])
    return float(metric.value)


def _golden(  # noqa: PLR0913 - the kind, the model and its revision, the device, a directory, extra arguments, a count
    kind: str, model: str, revision: str, device: str, directory: Path, *extra: str, count: int = UTTERANCES
) -> dict[str, Any]:
    python = reference_python(ONE_X_PYTHON, REFERENCE_1X, MODULES_1X)
    archive = fetch(DataManifest.load(LIBRISPEECH), cache_root=default_cache_root())["test-clean.tar.gz"]
    out = directory / f"{kind}-{device}.json"
    return run_golden(python, GENERATOR, archive, count, out, kind, model, revision, device, *extra)


def _diarization_inputs(directory: Path) -> tuple[list[str], int]:
    """Write the diarization inputs to a file and return its `--inputs` arguments and the number of items."""
    from senselab.signal.tasks.resample import resample_array  # noqa: PLC0415 - read only here

    archive = fetch(DataManifest.load(LIBRISPEECH), cache_root=default_cache_root())["test-clean.tar.gz"]
    speakers = [samples for _, samples in _helper().first_per_speaker(archive, UTTERANCES)]
    clip, rate = soundfile.read(CONVERSATION, dtype="float32")
    conversation = resample_array(clip[None, :], int(rate), RATE)[0].astype(numpy.float32)
    inputs = [("single", speakers[0]), *multi_speaker_inputs(speakers, conversation)]
    path = directory / "diarize-inputs.json"
    path.write_text(json.dumps([{"id": name, "samples": _helper().hex_of(x)} for name, x in inputs]))
    return ["--inputs", str(path)], len(inputs)


def _wire(name: str, samples: numpy.ndarray) -> dict[str, Any]:
    return {"id": name, "inputs": {"audio": wire_form(Audio.from_array(samples[None, :], RATE))}}


def _member(name: str) -> Any:  # noqa: ANN401 - an inventory member
    (member,) = [m for g in load_inventory(MEMBERS).groups for m in g.members if m.name == name]
    return member


@pytest.fixture
def worker_on(site_profile: Callable[..., ExecutionProfile]) -> Iterator[Callable[[str, str, str], Any]]:
    """Return `make(task, backend, device)`, a started worker of that backend on that device; each is stopped after."""
    started: list[RealWorkers] = []

    def make(task: str, backend: str, device: str) -> Any:  # noqa: ANN401 - a started worker
        workers = RealWorkers(site_profile(), device)
        started.append(workers)
        return workers(task, backend)

    yield make
    for workers in started:
        workers.close()


@pytest.mark.usecase
@pytest.mark.model
@pytest.mark.parametrize("device", _device_params())
def test_member_diarize_sortformer_parity(
    device: str,
    tmp_path: Path,
    worker_on: Callable[[str, str, str], Any],
    record_property: Callable[[str, object], None],
) -> None:
    """The turns equal 1.x `diarize_audios_with_nvidia_sortformer`: speakers, boundaries and a zero error rate."""
    assert (_member("diarize_sortformer").task, _member("diarize_sortformer").backend) == (
        "audio.diarize",
        "sortformer",
    )
    pins = {sf.MODEL_ID: CATALOGUE.entry(sf.MODEL_ID).revision}
    inputs, count = _diarization_inputs(tmp_path)
    golden = _golden("diarize", sf.MODEL_ID, pins[sf.MODEL_ID], device, tmp_path, *inputs, count=count)
    check_resolved(golden, pins)
    worker = worker_on("audio.diarize", "sortformer", device)
    bound = RunConfigFile.load().thresholds.by_name["value"]
    worst, counts = 0.0, []
    for item in golden["items"]:
        [result] = worker.run([_wire(item["id"], _floats(item["samples"]).astype(numpy.float32))], DIARIZE_PARAMS)
        assert "outputs" in result, result.get("error")
        got = from_wire_form(result["outputs"]["turns"])
        assert isinstance(got, Intervals)
        worst = max(worst, compare_turns(item, got, bound))
        counts.append(len(set(got.label.tolist())))
    require_overlapping_speakers(golden["items"], counts)
    record_property("max_der", worst)
    record_property("speakers_1x_2x", json.dumps([[speakers_of(i), n] for i, n in zip(golden["items"], counts)]))


@pytest.mark.usecase
@pytest.mark.model
@pytest.mark.parametrize("device", _device_params())
def test_member_transcribe_canary_qwen_parity(
    device: str,
    tmp_path: Path,
    worker_on: Callable[[str, str, str], Any],
    record_property: Callable[[str, object], None],
) -> None:
    """The text equals 1.x `CanaryQwenASR`, a zero word error rate; the model emits no times, so there are none."""
    assert (_member("transcribe_canary_qwen").task, _member("transcribe_canary_qwen").backend) == (
        "audio.speech_to_text",
        "canary-qwen",
    )
    pins = {cq.MODEL_ID: CATALOGUE.entry(cq.MODEL_ID).revision, cq.TOKENIZER["id"]: cq.TOKENIZER["identity"]}
    golden = _golden(
        "asr", cq.MODEL_ID, pins[cq.MODEL_ID], device, tmp_path, "--pin", cq.TOKENIZER["id"], cq.TOKENIZER["identity"]
    )
    check_resolved(golden, pins)
    worker = worker_on("audio.speech_to_text", "canary-qwen", device)
    bound = RunConfigFile.load().thresholds.by_name["value"]
    worst = 0.0
    for item in golden["items"]:
        [result] = worker.run([_wire(item["id"], _floats(item["samples"]).astype(numpy.float32))], ASR_PARAMS)
        assert "outputs" in result, result.get("error")
        got = from_wire_form(result["outputs"]["transcript"])
        assert isinstance(got, Transcript) and got.extent is None
        worst = max(worst, compare_text(item, got, bound))
        assert " ".join(n.text for n in got.segments) == item["text"], item["id"]
    record_property("max_wer", worst)


def _turns_item(rows: list[tuple[str, float, float]], seconds: float = 4.0) -> dict[str, Any]:
    samples = numpy.zeros(round(seconds * RATE))
    return {"id": "u", "turns": [list(r) for r in rows], "samples": samples.astype("<f8").tobytes().hex()}


def _turns(rows: list[tuple[str, int, int]]) -> Intervals:
    return Intervals(
        start_ns=numpy.array([s for _, s, _ in rows], dtype=numpy.int64),
        end_ns=numpy.array([e for _, _, e in rows], dtype=numpy.int64),
        label=numpy.array([w for w, _, _ in rows], dtype=str),
        clock_id="c",
        time_step_ns=sf.FRAME_STEP_NS,
    )


VALUE = Threshold(rtol=0.0, atol=1e-9)


@pytest.mark.logic
def test_a_2x_interpreter_is_refused_as_the_1x_reference() -> None:
    """This environment is 2.x: it has no 1.x `speaker_diarization.nvidia`, so it is not a reference."""
    with pytest.raises(AssertionError, match=REFERENCE_1X):
        check_reference(sys.executable, REFERENCE_1X, MODULES_1X)


@pytest.mark.logic
def test_turns_are_compared_in_speaker_order_and_error_rate() -> None:
    """Equal turns pass at a zero rate; another count, speaker or a boundary 2 ms off fails, a loose bound passes it."""
    item = _turns_item([("speaker_0", 0.0, 2.0), ("speaker_1", 1.0, 3.0)])
    same = _turns([("speaker_0", 0, 2 * NS), ("speaker_1", NS, 3 * NS)])
    assert compare_turns(item, same, VALUE) == 0.0
    with pytest.raises(AssertionError):
        compare_turns(item, _turns([("speaker_0", 0, 2 * NS)]), VALUE)
    with pytest.raises(AssertionError):
        compare_turns(item, _turns([("speaker_0", 0, 2 * NS), ("speaker_2", NS, 3 * NS)]), VALUE)
    with pytest.raises(AssertionError):
        compare_turns(item, _turns([("speaker_0", 0, 2 * NS), ("speaker_1", NS + 5_000_000, 3 * NS)]), VALUE)
    with pytest.raises(AssertionError):
        compare_turns(item, _turns([("speaker_0", 0, 2 * NS), ("speaker_1", NS, 3 * NS + 2_000_000)]), VALUE)
    loose = Threshold(rtol=0.0, atol=0.01)
    assert compare_turns(item, _turns([("speaker_0", 0, 2 * NS), ("speaker_1", NS, 3 * NS + 2_000_000)]), loose) > 0.0


@pytest.mark.logic
def test_a_1x_turn_past_the_audio_is_compared_as_ended_by_it() -> None:
    """A 1.x turn that ends 5 ms past the audio equals a 2.x turn ended at the audio's end, and no other."""
    item = _turns_item([("speaker_0", 0.0, 3.51)], seconds=3.505)
    assert compare_turns(item, _turns([("speaker_0", 0, 3_505_000_000)]), VALUE) == 0.0
    with pytest.raises(AssertionError):
        compare_turns(item, _turns([("speaker_0", 0, 3_500_000_000)]), VALUE)


@pytest.mark.logic
def test_text_is_compared_by_word_error_rate() -> None:
    """The same words pass at zero; a changed word fails, and so does a missing transcript."""
    item = {"id": "u", "text": "this is peter this is johnny"}
    assert compare_text(item, _transcript("This is Peter. This is Johnny."), VALUE) == 0.0
    with pytest.raises(AssertionError):
        compare_text(item, _transcript("this is peter this is jonny"), VALUE)
    with pytest.raises(AssertionError):
        compare_text(item, _transcript(""), VALUE)


@pytest.mark.logic
def test_multi_speaker_inputs_are_a_concatenation_an_overlap_and_the_conversation() -> None:
    """Three speakers end to end with gaps, two overlapped after a delay, and the conversation clip as it is."""
    a, b, c, conversation = (
        numpy.full(n, v, dtype=numpy.float32) for n, v in ((40000, 1), (32000, 2), (8000, 4), (5, 8))
    )
    items = dict(multi_speaker_inputs([a, b, c], conversation))
    assert list(items) == ["concat", "overlap", "conversation"]
    assert items["concat"].size == a.size + b.size + c.size + 2 * GAP
    assert items["overlap"].size == max(a.size, OVERLAP_DELAY + b.size)
    assert items["overlap"][OVERLAP_DELAY - 1] == 1 and items["overlap"][OVERLAP_DELAY] == 3
    assert items["conversation"] is conversation


@pytest.mark.logic
def test_the_parity_needs_a_turn_list_of_two_speakers_in_both_1x_and_2x() -> None:
    """One-speaker items alone are refused; a second speaker counts only when 1.x and 2.x both have it."""
    one = _turns_item([("speaker_0", 0.0, 3.0)])
    two = _turns_item([("speaker_0", 0.0, 1.0), ("speaker_1", 1.0, 3.0)])
    assert speakers_of(two) == 2 and speakers_of(one) == 1
    require_overlapping_speakers([one, two], [1, 2])
    with pytest.raises(AssertionError, match="1.x"):
        require_overlapping_speakers([one, one], [1, 2])
    with pytest.raises(AssertionError, match="2.x"):
        require_overlapping_speakers([one, two], [1, 1])


@pytest.mark.logic
def test_the_golden_must_have_resolved_the_pins_it_records() -> None:
    """1.x loads by `main`: the record's resolved revision of each repository must be the pin."""
    pins = {"org/m": "a" * 40}
    check_resolved({"resolved": {"org/m": "a" * 40}}, pins)
    with pytest.raises(AssertionError, match="org/m"):
        check_resolved({"resolved": {"org/m": "b" * 40}}, pins)
    with pytest.raises(AssertionError, match="org/m"):
        check_resolved({"resolved": {}}, pins)


@pytest.mark.logic
def test_a_worker_that_ignores_the_model_fails_against_a_reference_of_several_speakers() -> None:
    """One speaker over the whole audio, what 1.x gives one-speaker clips, is not what it gives two speakers."""
    item = _turns_item([("speaker_0", 0.0, 2.0), ("speaker_1", 1.0, 4.0)])
    constant = _turns([("speaker_0", 0, 4 * NS)])
    with pytest.raises(AssertionError):
        compare_turns(item, constant, VALUE)
