"""The `qwen-aligner` backend of `audio.align`: placing words, limits, loading, faults and contract."""

import sys
import types
from pathlib import Path
from typing import Any

import align_fixture as fx
import numpy
import pytest
from packaged_splitter_fixture import install_splitter, splitter_pinned
from senselab._api.packaged import CATALOGUE
from senselab.audio.tasks.forced_alignment import (
    qwen_aligner,
    qwen_aligner_backend,  # noqa: F401 - declares the backend
)
from senselab.audio.tasks.forced_alignment.common import State
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Transcript
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form
from senselab_core.runtime.hardware import HardwareInfo
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.runtime.profiles import ExecutionProfile, resolve_execution
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.workers import RealWorkers, fake_parameters, run_alone
from senselab_worker.fake import FAULT_KEY
from senselab_worker.faults import ContentFault, FaultClass, ResourceFault

qa = qwen_aligner
LOCK_RECORDS = packaged_lock_records("senselab")
HOST = HardwareInfo(cpu_count=1, memory_bytes=1, gpus=(), apple_silicon=False, platform="linux-x86_64")
ALIGNER = next(b for b in REGISTRY.backends("audio.align") if b.name == "qwen-aligner")
COMMIT = "cd" * 20


def _run(items: list[dict[str, Any]], *, faults: dict[str, Any] | None = None, **params: Any) -> Any:  # noqa: ANN401
    state = qa.load({"stub": True, "device": "cpu"})
    return qa.handle(state, items, {**fx.PARAMS, **params, **({FAULT_KEY: faults} if faults else {})})


@pytest.mark.contract
def test_words_are_placed_on_the_80_ms_grid_inside_the_audio() -> None:
    """The stub places `one two` over 2 s: two words, the first from 0, in order, the extent the whole audio."""
    [result] = _run([fx.item("a", fx.tone(2.0))])
    out = fx.read(result)
    assert isinstance(out, Transcript) and out.time_step_ns == qa.STEP_NS == 80_000_000
    [segment] = out.segments
    assert [w.text for w in segment.children] == ["one", "two"] and segment.text == "one two"
    first, second = segment.children
    assert first.span is not None and second.span is not None and first.span.start_ns == 0
    assert first.span.end_ns == second.span.start_ns and second.span.end_ns == 2 * fx.NS
    assert out.extent is not None and out.extent.end_ns == 2 * fx.NS


@pytest.mark.logic
def test_a_segment_is_placed_in_its_span_and_its_words_are_offset_into_the_audio() -> None:
    """The second segment's words lie in the speech of its half second, and the first's in that of the first half."""
    audio = fx.bursts(2.0, (0.04, 0.44), (1.04, 1.44))
    wire = fx.item("a", audio, fx.segment("a b", (0, fx.NS // 2)), fx.segment("c d", (fx.NS, 3 * fx.NS // 2)))
    [result] = _run([wire])
    first, second = fx.read(result).segments
    assert first.span is not None and (first.span.start_ns, first.span.end_ns) == (0, 500_000_000)
    assert second.span is not None and (second.span.start_ns, second.span.end_ns) == (fx.NS, 3 * fx.NS // 2)
    assert [w.text for w in second.children] == ["c", "d"]


@pytest.mark.logic
def test_a_segment_with_no_word_gives_an_empty_transcript_and_a_span_over_or_under_the_limit_is_a_fault() -> None:
    """Whitespace alone is empty; a span over 180 s or under the 201-sample minimum is refused naming the limit."""
    long = fx.tone(qa.MAX_INPUT_SAMPLES / qa.EXPECTED_RATE + 1.0)
    over = _run([fx.item("o", long)])[0]
    assert isinstance(over["error"], ContentFault) and "at most 180 s" in str(over["error"])
    at = _run([fx.item("m", fx.tone(qa.MAX_INPUT_SAMPLES / qa.EXPECTED_RATE))])[0]
    assert "outputs" in at
    blank = _run([fx.item("b", fx.tone(), fx.segment("  "))])[0]
    assert "outputs" in blank and fx.read(blank).segments == ()
    short = _run([fx.item("s", fx.tone(1.0), fx.segment("a", (0, 12_500_000)))])[0]
    assert isinstance(short["error"], ContentFault) and "needs" in str(short["error"])
    ok = _run([fx.item("s", fx.tone(1.0), fx.segment("a", (0, 12_562_500)))])[0]
    assert "outputs" in ok
    assert qa.MAX_INPUT_SAMPLES == 2_880_000 and qa.MIN_INPUT_NS == 12_562_500 == ALIGNER.min_input_ns


@pytest.mark.logic
def test_an_empty_transcript_over_the_maximum_length_is_empty_not_a_too_long_fault() -> None:
    """The length limit is for placing words; a recording with no words to place is empty at any length."""
    item = fx.item("a", fx.tone(qa.MAX_INPUT_SAMPLES / qa.EXPECTED_RATE + 1.0))
    item["inputs"]["transcript"] = fx.transcript()
    [result] = _run([item])
    assert "outputs" in result and fx.read(result).segments == ()


@pytest.mark.logic
def test_the_aligner_placing_nothing_is_a_content_fault() -> None:
    """A model that places no word of a segment fails that item rather than leaving the segment bare."""

    class Nothing(qa.StubModel):
        def align(self, samples: numpy.ndarray, text: str, language: str) -> list[Any]:  # noqa: ARG002
            return []

    [result] = qa.handle(State(Nothing()), [fx.item("a", fx.tone())], fx.PARAMS)
    assert isinstance(result["error"], ContentFault) and "placed no word" in str(result["error"])


def _counted(result: dict[str, Any]) -> dict[str, Any]:
    """Return the spans of the one note of counts, whose counts they are."""
    [note] = [n for n in result["notes"] if "counts" in n]
    assert note["backend"] == "qwen-aligner" and note["counts"] == {k: len(v) for k, v in note["spans_ns"].items()}
    spans: dict[str, Any] = note["spans_ns"]
    return spans


@pytest.mark.logic
def test_times_the_model_returns_past_the_segment_are_clamped_to_it() -> None:
    """A word ending after the segment ends with it, so no span leaves the audio, and the note counts it."""

    class Over(qa.StubModel):
        def align(self, samples: numpy.ndarray, text: str, language: str) -> list[Any]:  # noqa: ARG002
            return [("x", 0.5, 99.0, True)]

    [result] = qa.handle(State(Over()), [fx.item("a", fx.tone(2.0))], fx.PARAMS)
    [word] = fx.read(result).segments[0].children
    assert word.span is not None and word.span.end_ns == 2 * fx.NS
    assert _counted(result) == {"changed_times": [[500_000_000, 2 * fx.NS]]}


@pytest.mark.logic
def test_words_with_a_time_the_library_changed_keep_it_and_are_counted_in_a_note() -> None:
    """`b` keeps its changed time; `c` has no length and no span, and only the first is counted as changed."""

    class Repaired(qa.StubModel):
        def align(self, samples: numpy.ndarray, text: str, language: str) -> list[Any]:  # noqa: ARG002
            return [("a", 0.08, 0.4, True), ("b", 0.41, 0.48, False), ("c", 0.6, 0.6, False), ("d", 0.8, 0.9, True)]

    [result] = qa.handle(State(Repaired()), [fx.item("a", fx.tone(2.0))], fx.PARAMS)
    assert [w.span is None for w in fx.read(result).segments[0].children] == [False, False, True, False]
    assert _counted(result) == {"changed_times": [[410_000_000, 480_000_000]]}
    [segment] = [n for n in result["notes"] if "segment" in n]
    assert segment["message"].startswith("1 word(s) left without a span") and segment["message"].endswith(" no length")


@pytest.mark.logic
@pytest.mark.parametrize(
    ("audio", "text"), [(fx.tone(channels=2), "mono"), (fx.tone(rate=8000), "16000 Hz")], ids=["stereo", "rate"]
)
def test_unsupported_audio_is_a_content_fault(audio: Any, text: str) -> None:  # noqa: ANN401 - an Audio
    """Stereo or a wrong rate fails that item as a typed content fault."""
    [result] = _run([fx.item("a", audio)])
    assert isinstance(result["error"], ContentFault) and text in str(result["error"])


@pytest.mark.logic
def test_faults_stay_with_their_item() -> None:
    """A content fault and an out of memory leave the third item unchanged, typed, never a gap."""
    items = [fx.item(i, fx.tone(1.0 + n / 10)) for n, i in enumerate("abc")]
    clean = _run(items)
    faulted = _run(items, faults={"fail_items": ["a"], "oom_items": ["b"]})
    assert isinstance(faulted[0]["error"], ContentFault) and isinstance(faulted[1]["error"], ResourceFault)
    assert fx.outputs_equal(faulted[2], clean[2])


@pytest.mark.logic
def test_language_is_a_supported_code_none_is_english_and_the_model_gets_its_name() -> None:
    """The declaration refuses a language the model lacks; the model gets `French` for `fr`, `English` for none."""
    task = REGISTRY.spec("audio.align")
    assert not ALIGNER.unsupported(task.params.model_validate({}))
    assert not ALIGNER.unsupported(task.params.model_validate({"language": "fr"}))
    assert ALIGNER.unsupported(task.params.model_validate({"language": "th"}))
    with pytest.raises(ValueError, match="takes language"):
        _run([fx.item("a", fx.tone())], language="th")
    seen: list[str] = []

    class Recording(qa.StubModel):
        def align(self, samples: numpy.ndarray, text: str, language: str) -> list[Any]:
            seen.append(language)
            return super().align(samples, text, language)

    for language in ("fr", None):
        qa.handle(State(Recording()), [fx.item("a", fx.tone())], {**fx.PARAMS, "language": language})
    assert seen == ["French", "English"] and set(ALIGNER.supports["language"]) == {None, *qa.LANGUAGES}


@pytest.mark.logic
def test_the_worker_takes_no_backend_params_and_loads_a_commit_only() -> None:
    """An unknown backend param, a ref, an unknown init key and both stub and model are refused."""
    with pytest.raises(ValueError, match="no backend params"):
        _run([fx.item("a", fx.tone())], backend_params={"bogus": 1})
    model = {"source": "hf", "id": qa.MODEL_ID, "identity": "main"}
    for init in ({"model": model}, {"stub": True, "bogus": 1}, {"stub": True, "model": model}, {}):
        with pytest.raises(ValueError):
            qa.load(init)


@pytest.mark.logic
def test_the_model_loads_from_the_local_snapshot_of_its_commit_in_float32(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The library gets the downloaded snapshot's path at the pinned commit, in float32, on the device."""
    pytest.importorskip("torch")
    calls: list[Any] = []

    class Module:
        parameters = staticmethod(fake_parameters)

        def to(self, device: str) -> "Module":
            calls.append(("to", device))
            return self

        def eval(self) -> "Module":
            return self

    given = [40.0, 80.0]

    class Repair:
        def fix_timestamp(self, data: numpy.ndarray) -> list[int]:
            return [int(t) for t in numpy.maximum.accumulate(data)]

    class Aligner:
        timestamp_segment_time = 40.0

        def __init__(self) -> None:
            self.model = Module()
            self.aligner_processor = Repair()

        @classmethod
        def from_pretrained(cls, path: str, **kwargs: Any) -> "Aligner":  # noqa: ANN401 - the library's signature
            calls.append(("load", path, str(kwargs["dtype"])))
            return cls()

        def align(self, audio: Any, text: str, language: str) -> list[Any]:  # noqa: ANN401 - the library's signature
            calls.append(("align", audio[1], text, language))
            times = self.aligner_processor.fix_timestamp(numpy.array(given))
            words = [w for w in text.split() if any(c.isalnum() for c in w)]
            assert len(times) == 2 * max(1, len(words))
            pairs = zip(words, times[::2], times[1::2], strict=False)
            return [[types.SimpleNamespace(text=w, start_time=a / 1000, end_time=b / 1000) for w, a, b in pairs]]

    def snapshot_download(repo: str, *, revision: str) -> str:
        calls.append(("download", repo, revision))
        return str(tmp_path)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=snapshot_download))
    monkeypatch.setitem(sys.modules, "qwen_asr", types.SimpleNamespace(Qwen3ForcedAligner=Aligner))
    named = {"model": {"source": "hf", "id": qa.MODEL_ID, "identity": COMMIT}, "device": "cpu", "dtype": "float32"}
    with pytest.raises(ValueError, match="qwen-aligner loads its japanese_splitter from the pinned companion"):
        qa.load(named)
    init = named | {"companions": splitter_pinned({})}
    install_splitter(tmp_path / "installed", monkeypatch, b"another model")
    with pytest.raises(ValueError, match="nagisa_v001.model has sha256"):
        qa.load(init)
    assert calls == []
    install_splitter(tmp_path / "installed", monkeypatch)
    state = qa.load(init)
    assert calls[:3] == [("download", qa.MODEL_ID, COMMIT), ("load", str(tmp_path), "torch.float32"), ("to", "cpu")]
    assert state.model.step_ns == 40_000_000
    [result] = qa.handle(state, [fx.item("a", fx.tone(), fx.segment("x"))], {**fx.PARAMS, "language": "de"})
    assert calls[-1] == ("align", 16000, "x", "German")
    assert result["outputs"]["transcript"]["segments"][0]["children"][0]["text"] == "x"
    assert state.model.align(numpy.zeros(16000, numpy.float32), ".", "German") == []
    given[:] = [40.0, 80.0, 80.0, 80.0, 80.0, 160.0, 120.0, 240.0, 200.0, 280.0]
    assert state.model.align(numpy.zeros(16000, numpy.float32), "a b c d e", "English") == [
        ("a", 0.04, 0.08, True),
        ("b", 0.08, 0.08, True),
        ("c", 0.08, 0.16, True),
        ("d", 0.16, 0.24, False),
        ("e", 0.24, 0.28, False),
    ]


@pytest.mark.contract
def test_backend_serves_the_aligner_model_and_declares_its_isolated_env() -> None:
    """The `qwen-aligner` backend serves the pinned 180 s model in the `qwen-asr` env, on an Apache-2.0 card record."""
    spec = ALIGNER
    assert spec.models == (qa.MODEL_ID,) and spec.batch_invariant and spec.devices == ("cuda", "cpu")
    assert spec.stack == "qwen-asr" and spec.env.kind == "isolated" and spec.env.name == "qwen-asr"
    assert spec.worker in spec.worker_sources
    entry = CATALOGUE.entry(qa.MODEL_ID)
    assert entry.backends == ("qwen-aligner",) and entry.tasks == ("audio.align",)
    assert entry.max_input is not None
    assert (entry.max_input.samples, entry.max_input.sampling_rate) == (qa.MAX_INPUT_SAMPLES, qa.EXPECTED_RATE)
    assert entry.license.expression == "Apache-2.0" and entry.license.verified == {
        "date": "2026-12-16",
        "how": "hf-card",
    }
    assert (
        "ships no license file" in entry.license.source and entry.revision == "c7cbfc2048c462b0d63a45797104fc9db3ad62b7"
    )
    placed = resolve_execution(REGISTRY.spec("audio.align"), entry, ExecutionProfile.load(), HOST, REGISTRY, CATALOGUE)
    assert placed.backend.name == "qwen-aligner"


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("audio.align::", "qwen-aligner::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract, the worker running on its load stub."""
    case()


@pytest.mark.env
@pytest.mark.model
def test_content_fault_isolated_with_real_weights(real_worker: RealWorkers) -> None:
    """On the pinned model, in its env, a content fault leaves batch-mates' transcripts unchanged."""
    items = [fx.item(i, fx.tone(2.0 + n)) for n, i in enumerate("abc")]
    worker = real_worker("audio.align", "qwen-aligner")
    clean = worker.run(items, fx.PARAMS)
    faulted = worker.run(items, {**fx.PARAMS, FAULT_KEY: {"fail_items": ["b"]}})
    assert all("outputs" in r for r in clean) and faulted[1]["error"]["fault"] is FaultClass.CONTENT
    assert fx.outputs_equal(faulted[0], clean[0]) and fx.outputs_equal(faulted[2], clean[2])


@pytest.mark.limits
@pytest.mark.model
def test_edge_inputs_with_real_weights(real_worker: RealWorkers) -> None:
    """The minimum, silence, clipping, three rates and the 180 s maximum each give a transcript or a typed fault."""
    worker = real_worker("audio.align", "qwen-aligner")
    n = -(-qa.MIN_INPUT_NS * qa.EXPECTED_RATE // fx.NS)
    cases = {
        "minimum": fx.tone(n / qa.EXPECTED_RATE),
        "silence": fx.tone(2.0, gain=0.0),
        "clipping": fx.tone(2.0, gain=40.0),
        **{f"rate-{r}": fx.tone(1.0, r) for r in (8000, 22050, 48000)},
        "maximum": fx.tone(qa.MAX_INPUT_SAMPLES / qa.EXPECTED_RATE),
    }
    outputs = run_alone(worker, {k: fx.item(k, a) for k, a in cases.items()}, fx.PARAMS)
    assert all(isinstance(from_wire_form(o["transcript"]), Transcript) for o in outputs.values())
    [over] = worker.run([fx.item("over", fx.tone(qa.MAX_INPUT_SAMPLES / qa.EXPECTED_RATE + 1.0))], fx.PARAMS)
    assert over["error"]["fault"] is FaultClass.CONTENT


@pytest.mark.logic
def test_one_unplaceable_segment_leaves_the_others_placed() -> None:
    """A 10 ms span, and a span over 180 s, are unplaced with their words; the good segment is placed."""
    long = fx.burst(qa.MAX_INPUT_SAMPLES / qa.EXPECTED_RATE + 2.0, 0.1, 0.9)
    wire = fx.item(
        "a",
        long,
        fx.segment("hello world", (0, fx.NS)),
        fx.segment("uh", (fx.NS, fx.NS + 10_000_000)),
        fx.segment("big one", (0, 190 * fx.NS)),
    )
    [result] = _run([wire])
    good, short, over = fx.read(result).segments
    assert good.span is not None and [w.span is not None for w in good.children] == [True, True]
    assert short.span is not None and (short.span.start_ns, short.span.end_ns) == (fx.NS, fx.NS + 10_000_000)
    assert over.span is not None and over.span.start_ns == 0
    assert [w.span for w in short.children] == [None] and [w.span for w in over.children] == [None, None]


@pytest.mark.logic
def test_an_untimed_transcript_over_the_limit_says_to_segment_the_audio_first() -> None:
    """The refusal of a whole recording longer than 180 s names the remedy."""
    [result] = _run([fx.item("o", fx.tone(qa.MAX_INPUT_SAMPLES / qa.EXPECTED_RATE + 1.0))])
    assert isinstance(result["error"], ContentFault) and "segment the audio first" in str(result["error"])


class Finds(qa.StubModel):
    """A stub that finds a word where its mark is: a run of samples of the amplitude `MARKS` gives it."""

    def align(self, samples: numpy.ndarray, text: str, language: str) -> list[tuple[str, float, float, bool]]:  # noqa: ARG002
        """Return the words of `text` whose mark is in `samples`, each from the first to the last sample of its mark."""
        found = []
        for word in text.split():
            at = numpy.flatnonzero(numpy.abs(numpy.abs(samples) - MARKS[word]) < 1e-3)
            if at.size:
                found.append((word, at[0] / qa.EXPECTED_RATE, (at[-1] + 1) / qa.EXPECTED_RATE, True))
        return found


MARKS = {"ab": 0.1, "cd": 0.2, "ef": 0.3}


def _marked(*runs: tuple[str, float, float]) -> Any:  # noqa: ANN401 - an Audio
    x = numpy.zeros(4 * 16000, dtype=numpy.float32)
    for word, start_s, stop_s in runs:
        x[round(start_s * 16000) : round(stop_s * 16000)] = MARKS[word]
    return Audio.from_array(x[None, :], 16000)


@pytest.mark.logic
def test_a_word_the_segment_cuts_or_that_is_wholly_in_its_context_keeps_its_text_and_has_no_span() -> None:
    """`ab` runs from 0.9 s into a segment of 1 s to 2 s, `cd` lies in it, `ef` is after it: only `cd` is placed."""
    audio = _marked(("ab", 0.9, 1.1), ("cd", 1.3, 1.5), ("ef", 2.2, 2.4))
    wire = fx.item("a", audio, fx.segment("ab cd ef", (fx.NS, 2 * fx.NS)))
    [result] = qa.handle(State(Finds()), [wire], fx.PARAMS)
    [segment] = fx.read(result).segments
    ab, cd, ef = segment.children
    assert (ab.text, ab.span, cd.text, ef.text, ef.span) == ("ab", None, "cd", "ef", None)
    assert cd.span is not None and (cd.span.start_ns, cd.span.end_ns) == (1_300_000_000, 1_500_000_000)
    assert segment.span is not None and (segment.span.start_ns, segment.span.end_ns) == (fx.NS, 2 * fx.NS)


@pytest.mark.logic
def test_a_word_whose_audio_runs_to_the_edge_of_its_segment_stays_placed() -> None:
    """Words are cut by the edge only when they cross it: one that ends on it is placed."""
    audio = _marked(("cd", 1.0, 1.5), ("ef", 1.5, 2.0))
    [result] = qa.handle(State(Finds()), [fx.item("a", audio, fx.segment("cd ef", (fx.NS, 2 * fx.NS)))], fx.PARAMS)
    [segment] = fx.read(result).segments
    assert [w.span is not None for w in segment.children] == [True, True]


@pytest.mark.logic
def test_a_word_the_aligner_gives_no_length_is_left_with_no_span() -> None:
    """A zero-length span is no placement, so the word stays in the transcript with none."""

    class Zero(qa.StubModel):
        def align(self, samples: numpy.ndarray, text: str, language: str) -> list[tuple[str, float, float, bool]]:  # noqa: ARG002
            return [("one", 0.1, 0.4, True), ("to", 0.5, 0.5, True), ("three", 0.6, 0.9, True)]

    [result] = qa.handle(State(Zero()), [fx.item("a", fx.tone(2.0), fx.segment("one to three"))], fx.PARAMS)
    [segment] = fx.read(result).segments
    assert [(w.text, w.span is None) for w in segment.children] == [("one", False), ("to", True), ("three", False)]
    [left] = [n for n in result["notes"] if "message" in n]
    assert left["message"].startswith("1 word(s)") and "to" not in left["message"].split()
