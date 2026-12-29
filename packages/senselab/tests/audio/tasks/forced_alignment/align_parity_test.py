"""`qwen-asr`, `qwen-aligner` and `mms` against 1.x `QwenASR` and `align_transcriptions`; pasketti on the fixture."""

import contextlib
import json
import os
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy
import pytest
from pasketti_phonetic_backend_test import EDGE_FRAMES as pasketti_edge_frames
from senselab._api.packaged import CATALOGUE
from senselab.audio.tasks.forced_alignment import mms, qwen_aligner
from senselab.audio.tasks.speech_to_text import qwen_asr
from senselab.audio.tasks.speech_to_text.qwen_asr_backend import PASKETTI_WORD
from senselab.metrics.tasks.wer import WerParams
from senselab.metrics.tasks.wer import score as wer_score
from senselab_core.kernel.results import Transcript, TranscriptNode
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.compare import RunConfigFile, Threshold, frames_of
from senselab_core.runtime.fetch import DataManifest, default_cache_root, fetch
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.consolidation import load_inventory
from senselab_core.testing.golden import check_reference, check_resolved, reference_python, run_golden
from senselab_core.testing.workers import RealWorkers

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
MEMBERS = HERE.parents[2] / "consolidation" / "members.yaml"
LIBRISPEECH = ROOT / "benchmarks" / "manifests" / "librispeech-test-clean.yaml"
GENERATOR = ROOT / "benchmarks" / "align_golden_1x.py"
UTTERANCES = 3
"""How many LibriSpeech utterances each comparison uses: the first three of test-clean, of 8, 9 and 17 words."""
MIN_WORDS = 5
"""The fewest words an utterance of a timing comparison holds, so that a boundary between words is compared."""
ROUND_NS = 500_000
"""Half of 1 ms: 1.x rounds every word time to a millisecond."""
NS = 1_000_000_000
RATE = 16_000
CTC_STEP_NS = 20_000_000
EDGE_FRAMES = pasketti_edge_frames
"""How many 20 ms frames the start of a pasketti-phonetic word may lie from the MMS word's."""
CUT_FRAMES = {"mms": 1.0, "qwen-aligner": 6.0, "pasketti-phonetic": 4.0}
"""How many 20 ms frames a boundary of a word a span holds may lie from the MMS word's, by backend."""
ONE_X_PYTHON = "QWEN_1X_PYTHON"
"""The variable naming the interpreter of the synced 1.x checkout of `REFERENCE_1X`."""
MODULES_1X = "senselab.audio.tasks.speech_to_text.qwen, senselab.audio.tasks.forced_alignment.forced_alignment"
"""The 1.x modules a reference interpreter imports and a 2.x one lacks."""
REFERENCE_1X = "c4bb902b71725dd758dfad92b9f6fc182c71fef6"
"""The alpha commit the parity runs against: the 1.x parent of the Task 1 mark, which is a 2.x commit."""
ASR_PARAMS: dict[str, Any] = {"language": None, "timestamps": "word", "backend_params": {}}
ALIGN_PARAMS: dict[str, Any] = {"language": None, "backend_params": {}}
ALIGNER = qwen_aligner.MODEL_ID


def _device_params() -> list[str]:
    torch = pytest.importorskip("torch")
    return ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]


def _floats(hexed: str) -> numpy.ndarray:
    return numpy.frombuffer(bytes.fromhex(hexed), dtype="<f8")


def require_timed_words(items: Sequence[Mapping[str, Any]], minimum: int = MIN_WORDS) -> None:
    """Check that every item of a golden holds at least `minimum` words at more than one start time.

    Raises:
        AssertionError: an item with fewer words or all at one time, which would pass a worker that spreads or stacks
            its words.
    """
    for item in items:
        starts = {round(word[1], 6) for word in item["words"]}
        assert len(item["words"]) >= minimum and len(starts) > 1, (item["id"], len(item["words"]), len(starts))


def compare_words(  # noqa: PLR0913 - the item, the 2.x segment, the 1.x words, the time step and the frames
    item_id: str,
    got: TranscriptNode,
    expected: Sequence[Sequence[Any]],
    step_ns: int,
    frames: int,
    *,
    ends_earlier: bool = False,
) -> tuple[float, float]:
    """Check the words of the 2.x segment `got` against the 1.x `expected` and return the largest differences.

    `expected` holds `(text, start_s, end_s)`; the differences, of starts and of ends, are in frames of `step_ns`.
    A boundary may differ by `frames` frames and by the millisecond 1.x rounds to. A word 1.x gives no length (its
    start is its end) has no span in 2.x, which does not call that a placement. A word 1.x has end or start where it
    does may have none, being stretched over it; one with a span is compared. With
    `ends_earlier` a word may end anywhere before the 1.x end, after its start, and only a later end is a difference.

    Raises:
        AssertionError: another list of words, a word with no span, or a boundary beyond the bound.
    """
    assert [w.text for w in got.children] == [str(w[0]) for w in expected], item_id
    bound = frames * step_ns + ROUND_NS
    worst = [0, 0]
    skipped = _around_no_length(expected)
    for index, (word, (text, start, end)) in enumerate(zip(got.children, expected, strict=True)):
        if start == end:
            assert word.span is None, (item_id, text, "a word 1.x gives no length has a span")
            continue
        if index in skipped and word.span is None:
            continue
        assert word.span is not None, (item_id, text)
        for k, (found, wanted) in enumerate(((word.span.start_ns, start), (word.span.end_ns, end))):
            difference = abs(found - round(wanted * NS))
            if ends_earlier and k == 1 and word.span.start_ns < found < round(wanted * NS):
                difference = 0
            assert difference <= bound, (item_id, text, "start" if k == 0 else "end", difference, bound)
            worst[k] = max(worst[k], difference)
    return worst[0] / step_ns, worst[1] / step_ns


def _around_no_length(expected: Sequence[Sequence[Any]]) -> set[int]:
    """Return the indices of the words of no length in `expected` and of those that share a boundary with one."""
    found = {i for i, w in enumerate(expected) if w[2] == w[1]}
    for i in sorted(found):
        if i > 0 and expected[i - 1][2] == expected[i][1]:
            found.add(i - 1)
        if i + 1 < len(expected) and expected[i + 1][1] == expected[i][2]:
            found.add(i + 1)
    return found


def _transcript(text: str) -> Transcript:
    return Transcript(segments=(TranscriptNode(text=text),) if text else ())


def compare_text(item: Mapping[str, Any], got: Transcript, bound: Threshold) -> float:
    """Check `got` against the 1.x text of `item`, equal as written, and return its word error rate against it.

    Raises:
        AssertionError: another text, or a word error rate above `bound`.
    """
    metric = wer_score({"reference": _transcript(item["text"]), "hypothesis": got}, WerParams())
    assert metric.value <= bound.atol + bound.rtol * metric.value, (item["id"], metric.value, item["text"])
    assert " ".join(n.text for n in got.segments) == item["text"], item["id"]
    return float(metric.value)


@contextlib.contextmanager
def cuda_visible(visible: bool) -> Iterator[None]:
    """Hide the GPUs from the processes started inside unless `visible`, so a 1.x run is on the device it records."""
    saved = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not visible:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        yield
    finally:
        if saved is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = saved


def _golden(  # noqa: PLR0913 - the kind, the model and its revision, the device, a directory, extra arguments
    kind: str, model: str, revision: str, device: str, directory: Path, *extra: str
) -> dict[str, Any]:
    python = reference_python(ONE_X_PYTHON, REFERENCE_1X, MODULES_1X)
    archive = fetch(DataManifest.load(LIBRISPEECH), cache_root=default_cache_root())["test-clean.tar.gz"]
    out = directory / f"{kind}-{model.replace('/', '--')}-{device}.json"
    with cuda_visible(device == "cuda"):
        record = run_golden(python, GENERATOR, archive, UTTERANCES, out, kind, model, revision, device, *extra)
    assert record["device"] == device, f"the golden ran on {record['device']}, not {device}"
    return record


def _aligner_pin() -> list[str]:
    return ["--pin", ALIGNER, CATALOGUE.entry(ALIGNER).revision]


def _asr_item(name: str, samples: numpy.ndarray) -> dict[str, Any]:
    return {"id": name, "inputs": {"audio": wire_form(Audio.from_array(samples[None, :], RATE))}}


def _align_item(name: str, samples: numpy.ndarray, text: str) -> dict[str, Any]:
    return _asr_item(name, samples) | {
        "inputs": {**_asr_item(name, samples)["inputs"], "transcript": wire_form(_transcript(text))}
    }


def _member(name: str) -> Any:  # noqa: ANN401 - an inventory member
    (member,) = [m for g in load_inventory(MEMBERS).groups for m in g.members if m.name == name]
    return member


def _segment(result: Mapping[str, Any]) -> TranscriptNode:
    assert "outputs" in result, result.get("error")
    out = from_wire_form(result["outputs"]["transcript"])
    assert isinstance(out, Transcript) and len(out.segments) == 1
    return out.segments[0]


@pytest.fixture
def worker_on(site_profile: Callable[..., ExecutionProfile]) -> Iterator[Callable[..., Any]]:
    """Return `make(task, backend, device, model=None)`, a started worker of that backend on that device."""
    started: list[RealWorkers] = []

    def make(task: str, backend: str, device: str, model: str | None = None) -> Any:  # noqa: ANN401 - a started worker
        workers = RealWorkers(site_profile(), device)
        started.append(workers)
        return workers(task, backend, model)

    yield make
    for workers in started:
        workers.close()


def _run_asr(
    model: str, device: str, tmp_path: Path, worker_on: Callable[..., Any], record: Callable[[str, object], None]
) -> list[tuple[dict[str, Any], Transcript]]:
    """Run the 1.x and 2.x Qwen ASR of `model` on the utterances; return each 1.x item with the 2.x transcript.

    The text and the word times must agree.
    """
    pins = {model: CATALOGUE.entry(model).revision, ALIGNER: CATALOGUE.entry(ALIGNER).revision}
    golden = _golden("asr", model, pins[model], device, tmp_path, *_aligner_pin())
    check_resolved(golden, pins)
    require_timed_words(golden["items"])
    worker = worker_on("audio.speech_to_text", "qwen-asr", device, model)
    bound = RunConfigFile.load().thresholds.by_name["value"]
    frames = frames_of(RunConfigFile.load().thresholds, "transcript@3")
    worst_wer, worst_start, worst_end = 0.0, 0.0, 0.0
    pairs = []
    for item in golden["items"]:
        [result] = worker.run([_asr_item(item["id"], _floats(item["samples"]).astype(numpy.float32))], ASR_PARAMS)
        out = from_wire_form(result["outputs"]["transcript"])
        assert isinstance(out, Transcript) and out.time_step_ns == qwen_aligner.STEP_NS
        worst_wer = max(worst_wer, compare_text(item, out, bound))
        start, end = compare_words(item["id"], out.segments[0], item["words"], qwen_aligner.STEP_NS, frames)
        worst_start, worst_end = max(worst_start, start), max(worst_end, end)
        pairs.append((item, out))
    record("max_wer", worst_wer)
    record("max_start_frames", worst_start)
    record("max_end_frames", worst_end)
    return pairs


@pytest.mark.usecase
@pytest.mark.model
@pytest.mark.parametrize("device", _device_params())
def test_member_transcribe_qwen_parity(
    device: str,
    tmp_path: Path,
    worker_on: Callable[..., Any],
    record_property: Callable[[str, object], None],
) -> None:
    """The text equals 1.x `QwenASR.transcribe_with_qwen` and its word times are within a frame of 1.x's."""
    assert (_member("transcribe_qwen").task, _member("transcribe_qwen").backend) == (
        "audio.speech_to_text",
        "qwen-asr",
    )
    _run_asr(qwen_asr.MODEL_ID, device, tmp_path, worker_on, record_property)


@pytest.mark.usecase
@pytest.mark.model
@pytest.mark.parametrize("device", _device_params())
def test_pasketti_word_parity_and_error_rate_on_the_fixture(
    device: str,
    tmp_path: Path,
    worker_on: Callable[..., Any],
    record_property: Callable[[str, object], None],
) -> None:
    """The child-speech fine-tune equals its 1.x route, and its word error rate on the adult fixture is recorded."""
    pairs = _run_asr(PASKETTI_WORD, device, tmp_path, worker_on, record_property)
    rates = [
        wer_score({"reference": _transcript(item["reference"]), "hypothesis": got}, WerParams()).value
        for item, got in pairs
    ]
    record_property("wer_against_the_reference", json.dumps(rates))


@pytest.mark.usecase
@pytest.mark.model
@pytest.mark.parametrize("device", _device_params())
def test_member_align_qwen_aligner_parity(
    device: str,
    tmp_path: Path,
    worker_on: Callable[..., Any],
    record_property: Callable[[str, object], None],
) -> None:
    """The words the Qwen3 aligner places for the reference text equal 1.x's, boundaries within a frame."""
    pins = {ALIGNER: CATALOGUE.entry(ALIGNER).revision}
    golden = _golden("align-qwen", ALIGNER, pins[ALIGNER], device, tmp_path)
    check_resolved(golden, pins)
    require_timed_words(golden["items"])
    worker = worker_on("audio.align", "qwen-aligner", device)
    frames = frames_of(RunConfigFile.load().thresholds, "transcript@3")
    first_words: list[Any] = []
    worst_start, worst_end = 0.0, 0.0
    for item in golden["items"]:
        samples = _floats(item["samples"]).astype(numpy.float32)
        segment = _segment(worker.run([_align_item(item["id"], samples, item["reference"])], ALIGN_PARAMS)[0])
        first_words = first_words or [
            (w.text, None if w.span is None else [w.span.start_ns // CTC_STEP_NS, w.span.end_ns // CTC_STEP_NS])
            for w in segment.children
        ]
        start, end = compare_words(item["id"], segment, item["words"], qwen_aligner.STEP_NS, frames)
        worst_start, worst_end = max(worst_start, start), max(worst_end, end)
    record_property("max_start_frames", worst_start)
    record_property("max_end_frames", worst_end)
    record_property("words_first_utterance", json.dumps(first_words))


@pytest.mark.usecase
@pytest.mark.model
@pytest.mark.parametrize("device", _device_params())
def test_member_align_mms_parity(
    device: str,
    tmp_path: Path,
    worker_on: Callable[..., Any],
    record_property: Callable[[str, object], None],
) -> None:
    """The words MMS places for the reference text start where those of 1.x `align_transcriptions` do, within a frame.

    1.x starts a word where the delimiter before it starts; the words are compared from their own characters. A word
    ends no later than in 1.x, which counts the silence after a word as part of it, so its ends are not a reference.
    """
    pins = {mms.MODEL_ID: CATALOGUE.entry(mms.MODEL_ID).revision}
    golden = _golden("align-mms", mms.MODEL_ID, pins[mms.MODEL_ID], device, tmp_path)
    check_resolved(golden, pins)
    assert golden["dtype"] == "torch.float32"
    require_timed_words(golden["items"])
    worker = worker_on("audio.align", "mms", device)
    frames = frames_of(RunConfigFile.load().thresholds, "transcript@3")
    worst_start, worst_end = 0.0, 0.0
    for item in golden["items"]:
        samples = _floats(item["samples"]).astype(numpy.float32)
        segment = _segment(worker.run([_align_item(item["id"], samples, item["reference"])], ALIGN_PARAMS)[0])
        start, end = compare_words(
            item["id"], segment, item["words_own_characters"], CTC_STEP_NS, frames, ends_earlier=True
        )
        worst_start, worst_end = max(worst_start, start), max(worst_end, end)
    record_property("max_start_frames", worst_start)
    record_property("max_end_frames", worst_end)


@pytest.mark.usecase
@pytest.mark.model
@pytest.mark.parametrize("device", _device_params())
def test_pasketti_phonetic_on_the_fixture(
    device: str,
    tmp_path: Path,
    worker_on: Callable[..., Any],
    record_property: Callable[[str, object], None],
) -> None:
    """The phone recogniser hears words on its 20 ms grid inside each utterance, and its edges follow the speech.

    The word counts and the largest word start difference to the 1.x MMS words, where the counts agree, are recorded.
    The first start and last end are asserted within `EDGE_FRAMES` of the 1.x MMS first start and last end moved by the
    silence added before or after the speech, or taken off it, to the clip.
    """
    pins = {mms.MODEL_ID: CATALOGUE.entry(mms.MODEL_ID).revision}
    golden = _golden("align-mms", mms.MODEL_ID, pins[mms.MODEL_ID], device, tmp_path)
    check_resolved(golden, pins)
    worker = worker_on("audio.align", "pasketti-phonetic", device)
    heard, differences = [], []
    for item in golden["items"]:
        samples = _floats(item["samples"]).astype(numpy.float32)
        out = from_wire_form(
            worker.run([_align_item(item["id"], samples, item["reference"])], ALIGN_PARAMS)[0]["outputs"]["transcript"]
        )
        assert isinstance(out, Transcript) and out.extent is not None and len(out.segments) == 1
        words = out.segments[0].children
        assert words and all(w.span is None or w.span.end_ns <= out.extent.end_ns for w in words[1:-1])
        assert all(w.span is not None for w in words[1:-1])
        assert out.time_step_ns == CTC_STEP_NS
        heard.append([len(words), len(item["words_own_characters"])])
        if len(words) == len(item["words_own_characters"]):
            differences.append(
                max(
                    abs(w.span.start_ns - round(r[1] * NS))
                    for w, r in zip(words, item["words_own_characters"], strict=True)
                    if w.span is not None
                )
                / CTC_STEP_NS
            )
    worst_edge = 0.0
    for item in golden["items"]:
        x = _floats(item["samples"]).astype(numpy.float32)
        reference = item["words_own_characters"]
        start, end = reference[0][1], reference[-1][2]
        for name, clip, moved in edge_variants(x, start, end):
            result = worker.run([_align_item(item["id"], clip, item["reference"])], ALIGN_PARAMS)[0]
            worst_edge = max(
                worst_edge, same_index_frames(item["id"], name, _segment(result).children, reference, moved)
            )
    record_property("max_edge_frames_to_mms", worst_edge)
    record_property("words_heard_and_reference", json.dumps(heard))
    record_property("max_word_start_frames_to_mms_where_counts_agree", json.dumps(differences))


def same_index_frames(  # noqa: PLR0913 - the item and variant, the words heard, the reference words and the shift
    item_id: str, variant: str, heard: Sequence[TranscriptNode], reference: Sequence[Sequence[Any]], moved: float
) -> float:
    """Check each word heard against the MMS word at its index, `moved` seconds later; return the largest difference.

    A word with no span is skipped only as the first or last, which an edge of the recording may cut; every other word
    must have one. Starts are compared, and the end of the last word: an MMS word ends where the next one starts, so
    the end of one between words holds the silence after it. Differences are in frames.

    Raises:
        AssertionError: another number of words, a word with no span between the first and the last, or a boundary
            more than `EDGE_FRAMES` from the MMS one.
    """
    assert len(heard) == len(reference), (item_id, variant, len(heard), len(reference))
    worst = 0.0
    for index, (word, (text, first, last)) in enumerate(zip(heard, reference, strict=True)):
        if word.span is None:
            assert index in (0, len(reference) - 1), (item_id, variant, "word without a span", index, text)
            continue
        bounds = [(word.span.start_ns, first)] + ([(word.span.end_ns, last)] if index == len(reference) - 1 else [])
        for found, wanted in bounds:
            frames = abs(found - round((wanted + moved) * NS)) / CTC_STEP_NS
            assert round(frames, 6) <= EDGE_FRAMES, (item_id, variant, index, text, frames)
            worst = max(worst, frames)
    return worst


CUTS = ((45, 175), (35, 72), (0, 70))
WHOLE_TEXT_CUTS = ((62, 175), (70, 175))
"""Spans that start after the end of the first word, whose text is the whole utterance's: the aligners place CONCORD, in
the context, and keep it with no span."""
"""The spans, in 20 ms frames, cut inside the words of `6930-75918-0000`, whose MMS words are `CONCORD` from frame 29
to 61 and `RETURNED` from 63 to 83: the first cuts the first word, the second both words, the third the second."""


def cut_words(  # noqa: PLR0913 - the item, the backend, its worker, the span and its bound in frames
    item: Mapping[str, Any],
    backend: str,
    worker: Any,  # noqa: ANN401 - a started worker
    span: tuple[int, int],
    bound: float,
    *,
    whole_text: bool = False,
) -> list[tuple[str, float | None, float | None]]:
    """Return `(text, start, end)` of the words `worker` places in the frames `span` of `item`, in frames.

    The segment's text is the MMS reference words that overlap the span, or with `whole_text` all of them, so that some
    lie outside it. A word the span cuts or that lies outside it must have no span (one within `bound` frames of its
    edge may have none either: the backend's word may cross it) and the result a note naming it,
    every word it holds must have one of some length within `bound` frames of its MMS boundaries, and none lies outside
    it. A word of `qwen-aligner` beside one of no length may reach further, over that one. The MMS boundaries are
    1.x's, where a word lasts through the silence after it: a word of `mms` may end earlier.
    The pasketti
    words are the model's own, read by index against the reference words, as many of them; the first of a span at the
    start of the recording (within a frame) and the last of one at its end may have none: the model puts a phone at the
    end of its window.

    Raises:
        AssertionError: a word cut by the span with one, one inside it without one, or one beyond the bound.
    """
    step = CTC_STEP_NS / NS
    reference = [(t, round(a / step), round(b / step)) for t, a, b in item["words_own_characters"]]
    overlapping = reference if whole_text else [r for r in reference if r[2] > span[0] and r[1] < span[1]]
    samples = _floats(item["samples"]).astype(numpy.float32)
    text = " ".join(t for t, _, _ in overlapping)
    start_ns, end_ns = span[0] * CTC_STEP_NS, span[1] * CTC_STEP_NS
    wire = _align_item(item["id"], samples, text)
    wire["inputs"]["transcript"]["segments"][0]["span"] = {
        "start_ns": start_ns,
        "end_ns": end_ns,
        "clock_id": wire["inputs"]["audio"]["anchor"]["clock_id"],
    }
    result = worker.run([wire], ALIGN_PARAMS)[0]
    words = _segment(result).children
    placed = [
        (
            w.text,
            None if w.span is None else round(w.span.start_ns / CTC_STEP_NS, 2),
            None if w.span is None else round(w.span.end_ns / CTC_STEP_NS, 2),
        )
        for w in words
    ]
    assert len(words) == len(overlapping), (backend, span, [w.text for w in words], overlapping)
    recording = samples.size / (CTC_STEP_NS / NS * RATE)
    for index, ((text_, first, last), (_, start, end)) in enumerate(zip(overlapping, placed, strict=True)):
        beside = [placed[j][1] for j in (index - 1, index + 1) if 0 <= j < len(placed)]
        by_a_collapsed_word = whole_text and backend == "qwen-aligner" and None in beside
        if start is None or end is None:
            between = 0 < index < len(placed) - 1 and placed[index - 1][2] == placed[index + 1][1] is not None
            collapsed = by_a_collapsed_word or (whole_text and backend == "qwen-aligner" and between)
            at_the_recording_edge = (
                collapsed
                or backend == "pasketti-phonetic"
                and ((index == 0 and span[0] <= 1) or (index == len(placed) - 1 and span[1] >= recording - 1))
            )
            assert first < span[0] + bound or last > span[1] - bound or at_the_recording_edge, (
                backend,
                span,
                text_,
                "no span",
            )
            continue
        assert span[0] <= start < end <= span[1], (backend, span, text_, start, end)
        assert not (first < span[0] - bound or last > span[1] + bound), (backend, span, text_, "a cut word has a span")
        if by_a_collapsed_word:
            assert start <= first + bound and end >= last - bound, (backend, span, text_, start, end, first, last)
            continue
        late = end - last if backend == "mms" else abs(end - last)
        assert abs(start - first) <= bound and late <= bound, (backend, span, text_, start, end, first, last)
    if any(start is None for _, start, _ in placed) and not backend == "pasketti-phonetic":
        assert result.get("notes"), (backend, span, "words left without a span, and no note")
    return placed


def edge_variants(x: numpy.ndarray, start_s: float, end_s: float) -> list[tuple[str, numpy.ndarray, float]]:
    """Return `(name, clip, seconds the speech moved)` for `x` with silence added or cut around the speech.

    A second of silence is added before, after or both; the silence before, after or both is cut to one frame of the
    speech, which lies from `start_s` to `end_s`.
    """
    one = numpy.zeros(RATE, dtype=numpy.float32)
    frame = CTC_STEP_NS / NS
    a = max(0, round((start_s - frame) * RATE))
    b = min(x.size, round((end_s + frame) * RATE))
    return [
        ("lead", numpy.concatenate([one, x]), 1.0),
        ("trail", numpy.concatenate([x, one]), 0.0),
        ("both", numpy.concatenate([one, x, one]), 1.0),
        ("lead0", x[a:], -a / RATE),
        ("trail0", x[:b], 0.0),
        ("both0", x[a:b], -a / RATE),
    ]


def _words(rows: Sequence[tuple[str, float, float]]) -> list[list[Any]]:
    return [list(r) for r in rows]


def _segment_of(rows: Sequence[tuple[str, int, int]]) -> TranscriptNode:
    children = tuple(TranscriptNode(text=t, span=_span(s, e)) for t, s, e in rows)
    return TranscriptNode(text=" ".join(t for t, _, _ in rows), span=_span(rows[0][1], rows[-1][2]), children=children)


def _span(start: int, end: int) -> Any:  # noqa: ANN401 - a kernel span
    from senselab_core.kernel.time import Span  # noqa: PLC0415 - one use

    return Span(start_ns=start, end_ns=end, clock_id="c")


@pytest.mark.usecase
@pytest.mark.model
@pytest.mark.parametrize("backend", ["mms", "qwen-aligner", "pasketti-phonetic"])
@pytest.mark.parametrize("device", _device_params())
def test_a_word_cut_by_a_segment_edge_has_no_span_and_the_others_follow_the_mms_words(
    backend: str,
    device: str,
    tmp_path: Path,
    worker_on: Callable[..., Any],
    record_property: Callable[[str, object], None],
) -> None:
    """Spans cut inside the first words of `6930-75918-0000`: a word the span cuts has none, the rest the MMS times."""
    pins = {mms.MODEL_ID: CATALOGUE.entry(mms.MODEL_ID).revision}
    golden = _golden("align-mms", mms.MODEL_ID, pins[mms.MODEL_ID], device, tmp_path)
    check_resolved(golden, pins)
    item = golden["items"][0]
    assert item["id"] == "6930-75918-0000"
    worker = worker_on("audio.align", backend, device)
    for span in CUTS:
        record_property(
            f"words_{span[0]}_{span[1]}", json.dumps(cut_words(item, backend, worker, span, CUT_FRAMES[backend]))
        )
    if backend != "pasketti-phonetic":
        for span in WHOLE_TEXT_CUTS:
            found = cut_words(item, backend, worker, span, CUT_FRAMES[backend], whole_text=True)
            record_property(f"whole_text_{span[0]}_{span[1]}", json.dumps(found))


@pytest.mark.logic
def test_words_are_compared_in_text_and_each_boundary_within_the_frames_and_the_rounding() -> None:
    """Equal words pass; a boundary a frame and half a millisecond off passes; further, another word or count fails."""
    step = 20_000_000
    expected = _words([("a", 0.5, 1.0), ("b", 1.0, 1.5)])
    same = _segment_of([("a", 500_000_000, 1_000_000_000), ("b", 1_000_000_000, 1_500_000_000)])
    assert compare_words("u", same, expected, step, 1) == (0.0, 0.0)
    edge = _segment_of(
        [("a", 500_000_000 + step + ROUND_NS, 1_000_000_000), ("b", 1_000_000_000, 1_500_000_000 - step)]
    )
    assert compare_words("u", edge, expected, step, 1) == (1.025, 1.0)
    over = _segment_of([("a", 500_000_000 + step + ROUND_NS + 1, 1_000_000_000), ("b", 1_000_000_000, 1_500_000_000)])
    with pytest.raises(AssertionError):
        compare_words("u", over, expected, step, 1)
    assert compare_words("u", over, expected, step, 2)[0] > 1
    short = _segment_of([("a", 500_000_000, 700_000_000), ("b", 1_000_000_000, 1_500_000_000)])
    assert compare_words("u", short, expected, step, 1, ends_earlier=True) == (0.0, 0.0)
    late = _segment_of([("a", 500_000_000, 1_000_000_000 + 2 * step), ("b", 1_000_000_000, 1_500_000_000)])
    for refused, earlier in ((short, False), (late, True)):
        with pytest.raises(AssertionError):
            compare_words("u", refused, expected, step, 1, ends_earlier=earlier)
    with pytest.raises(AssertionError):
        compare_words("u", _segment_of([("a", 500_000_000, 1_000_000_000)]), expected, step, 1)
    with pytest.raises(AssertionError):
        compare_words(
            "u",
            _segment_of([("a", 500_000_000, 1_000_000_000), ("c", 1_000_000_000, 1_500_000_000)]),
            expected,
            step,
            1,
        )
    with pytest.raises(AssertionError, match="a"):
        compare_words(
            "u", TranscriptNode(text="a", children=(TranscriptNode(text="a"),)), _words([("a", 0.0, 1.0)]), step, 1
        )


@pytest.mark.logic
def test_a_worker_that_spreads_or_stacks_its_words_fails_against_a_reference_of_several_words() -> None:
    """Every word over the whole utterance, or every word at one time, is not what 1.x gives eight words."""
    rows = [(f"w{i}", 0.4 + 0.3 * i, 0.7 + 0.3 * i) for i in range(8)]
    expected = _words(rows)
    whole = _segment_of([(t, 0, 3_000_000_000) for t, _, _ in rows])
    with pytest.raises(AssertionError):
        compare_words("u", whole, expected, 20_000_000, 1)
    stacked = _segment_of([(t, 500_000_000, 800_000_000) for t, _, _ in rows])
    with pytest.raises(AssertionError):
        compare_words("u", stacked, expected, 20_000_000, 1)


@pytest.mark.logic
def test_the_fixture_must_hold_several_words_at_several_times() -> None:
    """An utterance of one word, of fewer than the minimum, or of words all starting together is refused."""
    several = {"id": "u", "words": [[f"w{i}", 0.5 + i, 1.0 + i] for i in range(MIN_WORDS)]}
    require_timed_words([several])
    for words in (
        [["w", 0.5, 1.0]],
        several["words"][: MIN_WORDS - 1],
        [[f"w{i}", 0.5, 1.0] for i in range(MIN_WORDS)],
    ):
        with pytest.raises(AssertionError):
            require_timed_words([{"id": "u", "words": words}])


@pytest.mark.logic
def test_text_is_compared_as_written_and_by_word_error_rate() -> None:
    """The same text passes at zero; other casing or a changed word fails, and so does a missing transcript."""
    bound = Threshold(rtol=0.0, atol=1e-9)
    item = {"id": "u", "text": "Concord returned to its place."}
    assert compare_text(item, _transcript("Concord returned to its place."), bound) == 0.0
    with pytest.raises(AssertionError):
        compare_text(item, _transcript("concord returned to its place."), bound)
    with pytest.raises(AssertionError):
        compare_text(item, _transcript("Concord returned to his place."), bound)
    with pytest.raises(AssertionError):
        compare_text(item, _transcript(""), bound)


@pytest.mark.logic
def test_a_2x_interpreter_is_refused_as_the_1x_reference() -> None:
    """This environment is 2.x: it has no 1.x `speech_to_text.qwen`, so it is not a reference."""
    with pytest.raises(AssertionError, match=REFERENCE_1X):
        check_reference(sys.executable, REFERENCE_1X, MODULES_1X)


@pytest.mark.logic
def test_the_gpus_are_hidden_from_a_cpu_reference_run_and_restored(monkeypatch: pytest.MonkeyPatch) -> None:
    """A cpu golden runs with no visible GPU; a cuda one with the host's; the variable is as it was after both."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with cuda_visible(False):
        assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    with cuda_visible(True):
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    with cuda_visible(False):
        assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert "CUDA_VISIBLE_DEVICES" not in os.environ


@pytest.mark.logic
def test_the_edge_variants_add_or_cut_silence_around_the_speech_and_say_how_far_it_moved() -> None:
    """Silence is added or cut around the speech, and each variant says how far the speech moved."""
    x = numpy.zeros(10 * RATE, dtype=numpy.float32)
    variants = {name: (clip, moved) for name, clip, moved in edge_variants(x, 3.0, 6.0)}
    assert variants["lead"][0].size == 11 * RATE and variants["lead"][1] == 1.0
    assert variants["trail"][0].size == 11 * RATE and variants["trail"][1] == 0.0
    assert variants["both"][0].size == 12 * RATE and variants["both"][1] == 1.0
    assert variants["lead0"][0].size == 10 * RATE - round((3.0 - 0.02) * RATE) and variants["lead0"][1] == -2.98
    assert variants["trail0"][0].size == round((6.0 + 0.02) * RATE) and variants["trail0"][1] == 0.0
    assert variants["both0"][0].size == round(3.04 * RATE) and variants["both0"][1] == -2.98


@pytest.mark.logic
def test_a_word_1x_gives_no_length_has_no_span_in_2x_one_beside_it_may_have_none_and_no_other_word_may_lack_one() -> (
    None
):
    """A word of no length has no span; one sharing its boundary has none or that of 1.x; any other has one."""
    step = 20_000_000
    expected = _words([("a", 0.5, 1.0), ("b", 1.0, 1.0), ("c", 1.0, 1.5), ("d", 2.0, 2.5)])
    children = (
        TranscriptNode(text="a"),
        TranscriptNode(text="b"),
        TranscriptNode(text="c"),
        TranscriptNode(text="d", span=_span(2_000_000_000, 2_500_000_000)),
    )

    def differences(index: int, start_ns: int, end_ns: int) -> tuple[float, float]:
        """Compare with the word at `index` placed."""
        word = TranscriptNode(text="abcd"[index], span=_span(start_ns, end_ns))
        placed = (*children[:index], word, *children[index + 1 :])
        return compare_words("u", TranscriptNode(text="a b c d", children=placed), expected, step, 1)

    assert compare_words("u", TranscriptNode(text="a b c d", children=children), expected, step, 1) == (0.0, 0.0)
    assert differences(2, 1_000_000_000, 1_500_000_000) == (0.0, 0.0)
    with pytest.raises(AssertionError):
        differences(2, 1_200_000_000, 1_500_000_000)
    with pytest.raises(AssertionError, match="no length has a span"):
        differences(1, 1_000_000_000, 1_020_000_000)
    unplaced_far = TranscriptNode(text="a b c d", children=(*children[:3], TranscriptNode(text="d")))
    with pytest.raises(AssertionError):
        compare_words("u", unplaced_far, expected, step, 1)
