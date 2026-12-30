"""The `qwen-asr` backend of `audio.speech_to_text`: timed and untimed text, limits, loading, faults and contract."""

import re
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import numpy
import pytest
from packaged_splitter_fixture import install_splitter, splitter_pinned
from senselab._api.packaged import CATALOGUE
from senselab.audio.tasks.forced_alignment import qwen_aligner
from senselab.audio.tasks.forced_alignment.common import State
from senselab.audio.tasks.speech_to_text import qwen_asr as qa
from senselab.audio.tasks.speech_to_text import (
    qwen_asr_backend,  # noqa: F401 - declares the backend
)
from senselab.audio.tasks.speech_to_text.qwen_asr_backend import PASKETTI_WORD, QwenAsrParams
from senselab.audio.tasks.speech_to_text.transcript_wire import REPEATS_REMOVED
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Transcript
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.call import packaged
from senselab_core.runtime.execution.workers import companions_init
from senselab_core.runtime.fetch import DataManifest, default_cache_root, fetch
from senselab_core.runtime.hardware import HardwareInfo
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.runtime.profiles import ExecutionProfile, resolve_execution
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.librispeech import long_form
from senselab_core.testing.workers import RealWorkers, fake_parameters, run_alone
from senselab_worker.fake import FAULT_KEY
from senselab_worker.faults import ContentFault, FaultClass, ResourceFault

LOCK_RECORDS = packaged_lock_records("senselab")

HOST = HardwareInfo(cpu_count=1, memory_bytes=1, gpus=(), apple_silicon=False, platform="linux-x86_64")
PARAMS: dict[str, Any] = {"language": None, "timestamps": "word", "backend_params": {}}
QWEN = next(b for b in REGISTRY.backends("audio.speech_to_text") if b.name == "qwen-asr")
COMMIT = "ab" * 20
ALIGNER = next(c for c in QWEN.companions if c.role == qa.ALIGNER)
STEP = 80_000_000
MANIFEST = Path(__file__).parents[6] / "benchmarks" / "manifests" / "librispeech-test-clean.yaml"


def _init(model: str = qa.MODEL_ID) -> dict[str, Any]:
    named = {"source": "hf", "id": model, "identity": COMMIT}
    companions = splitter_pinned(companions_init(QWEN)["companions"])
    return {"model": named, "device": "cpu", "dtype": "float32", "companions": companions}


def _tone(seconds: float = 1.0, rate: int = 16000, channels: int = 1, gain: float = 0.3) -> Audio:
    t = numpy.arange(max(1, round(seconds * rate))) / rate
    x = (gain * numpy.sin(2 * numpy.pi * 220 * t)).astype(numpy.float32)
    return Audio.from_array(numpy.tile(x, (channels, 1)), rate)


def _item(name: str, audio: Audio) -> dict[str, Any]:
    return {"id": name, "inputs": {"audio": wire_form(audio)}}


def _same(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return bool(a["outputs"]["transcript"] == b["outputs"]["transcript"])


def _run(items: list[dict[str, Any]], *, faults: dict[str, Any] | None = None, **params: Any) -> Any:  # noqa: ANN401
    state = qa.load({"stub": True, "device": "cpu"})
    return qa.handle(state, items, {**PARAMS, **params, **({FAULT_KEY: faults} if faults else {})})


def _read(result: dict[str, Any]) -> Transcript:
    out = from_wire_form(result["outputs"]["transcript"])
    assert isinstance(out, Transcript)
    return out


def _decoded(text: str, words: list[tuple[str, float, float]]) -> qa.Decoded:
    return qa.Decoded(text, words)


@pytest.mark.contract
def test_word_level_is_one_segment_dividing_into_words_on_the_aligners_grid() -> None:
    """`word` gives one segment spanning its words, the words timed on an 80 ms grid, the extent the whole audio."""
    [result] = _run([_item("a", _tone(2.0))], timestamps="word")
    out = _read(result)
    assert isinstance(out, Transcript) and len(out.segments) == 1
    segment = out.segments[0]
    assert segment.span is not None and [w.text for w in segment.children] == [segment.text]
    assert out.time_step_ns == STEP and out.extent is not None and out.extent.end_ns == 2_000_000_000


@pytest.mark.contract
def test_segment_level_is_the_segment_span_without_words() -> None:
    """`segment` keeps the span the words give and drops the words."""
    [result] = _run([_item("a", _tone(2.0))], timestamps="segment")
    segment = _read(result).segments[0]
    assert segment.span is not None and segment.children == ()


@pytest.mark.contract
def test_none_level_is_one_untimed_segment_with_no_grid() -> None:
    """`none` loads no aligner: one segment with no span, the transcript no extent and no grid."""
    [result] = _run([_item("a", _tone(2.0))], timestamps="none")
    out = _read(result)
    assert out.segments[0].span is None and out.extent is None and out.time_step_ns is None


@pytest.mark.logic
def test_an_empty_transcription_is_no_segment_at_every_level() -> None:
    """Silence the model answers with nothing is a transcript with no segments, never an empty segment."""
    for level in ("word", "segment", "none"):
        out = from_wire_form(qa.transcript(_decoded("", []), level, "clock", 32000, STEP)[0])
        assert isinstance(out, Transcript) and out.segments == ()


@pytest.mark.logic
def test_times_asked_for_and_no_word_placed_is_a_content_fault() -> None:
    """Text with no word the aligner could place is a fault, not an untimed segment dressed as a timed one."""
    with pytest.raises(ContentFault, match="no word"):
        qa.transcript(_decoded("...", []), "word", "clock", 32000, STEP)
    assert qa.transcript(_decoded("...", []), "none", "clock", 32000, None)[0]["segments"][0]["span"] is None


@pytest.mark.logic
def test_a_word_segment_spans_all_the_audio_not_its_placed_words() -> None:
    """Words placed from 0.25 s to 0.75 s of a second: the segment spans the second at `word` as at `segment`."""
    wire, _ = qa.transcript(_decoded("a b", [("a", 0.25, 0.5), ("b", 0.5, 0.75)]), "word", "clock", 16000, STEP)
    assert wire["segments"][0]["span"] == {"start_ns": 0, "end_ns": 1_000_000_000, "clock_id": "clock"}


@pytest.mark.logic
def test_word_times_are_clamped_to_the_audio_and_to_whole_samples() -> None:
    """A word ending past the audio ends with it; seconds round to the nearest sample."""
    wire, left = qa.transcript(_decoded("a b", [("a", 0.0, 0.5), ("b", 0.5, 9.0)]), "word", "clock", 16000, STEP)
    assert left == []
    spans = [(c["span"]["start_ns"], c["span"]["end_ns"]) for c in wire["segments"][0]["children"]]
    assert spans == [(0, 500_000_000), (500_000_000, 1_000_000_000)]
    assert wire["segments"][0]["span"] == {"start_ns": 0, "end_ns": 1_000_000_000, "clock_id": "clock"}


@pytest.mark.logic
@pytest.mark.parametrize(
    ("audio", "text"), [(_tone(channels=2), "mono"), (_tone(rate=8000), "16000 Hz")], ids=["stereo", "rate"]
)
def test_unsupported_audio_is_a_content_fault(audio: Audio, text: str) -> None:
    """Stereo or a wrong rate fails that item as a typed content fault."""
    [result] = _run([_item("a", audio)])
    assert isinstance(result["error"], ContentFault) and text in str(result["error"])


@pytest.mark.logic
def test_input_below_the_declared_minimum_is_a_content_fault() -> None:
    """One sample under the declared minimum fails as a content fault; the minimum itself is transcribed."""
    n = -(-qwen_aligner.MIN_INPUT_NS * qa.EXPECTED_RATE // 1_000_000_000)
    short, ok = _run([_item("s", _tone((n - 1) / 16000)), _item("o", _tone(n / 16000))])
    assert isinstance(short["error"], ContentFault) and "outputs" in ok
    assert n == 201 and QWEN.min_input_ns == qwen_aligner.MIN_INPUT_NS == 12_562_500


@pytest.mark.logic
def test_faults_stay_with_their_item() -> None:
    """A content fault and an out of memory leave the third item unchanged, typed, never a gap."""
    items = [_item(i, _tone(1.0 + n / 10)) for n, i in enumerate("abc")]
    clean = _run(items)
    faulted = _run(items, faults={"fail_items": ["a"], "oom_items": ["b"]})
    assert isinstance(faulted[0]["error"], ContentFault) and isinstance(faulted[1]["error"], ResourceFault)
    assert _same(faulted[2], clean[2])


@pytest.mark.logic
def test_language_is_a_supported_code_or_unset_in_the_declaration_and_the_worker() -> None:
    """A language the library names has a code; the declaration refuses any other and the worker defends it."""
    task = REGISTRY.spec("audio.speech_to_text")
    assert not QWEN.unsupported(task.params.model_validate({}))
    assert not QWEN.unsupported(task.params.model_validate({"language": "fr"}))
    assert QWEN.unsupported(task.params.model_validate({"language": "xx"}))
    with pytest.raises(ValueError, match="takes language"):
        _run([_item("a", _tone())], language="xx")
    assert "outputs" in _run([_item("a", _tone())], language="fr")[0]
    assert qa.LANGUAGES["en"] == "English" and set(QWEN.supports["language"]) == {None, *qa.LANGUAGES}


@pytest.mark.logic
def test_the_language_reaches_the_model_by_the_name_the_library_uses() -> None:
    """The model is called with `French` for `fr` and with none for none."""
    seen: list[Any] = []

    class Recording(qa.StubModel):
        def transcribe(  # noqa: PLR0913 - the model's arguments
            self,
            samples: numpy.ndarray,
            language: str | None,
            timed: bool,
            max_new_tokens: int,
            cut_repeats: bool = True,
        ) -> Any:  # noqa: ANN401
            seen.append((language, timed, max_new_tokens))
            return super().transcribe(samples, language, timed, max_new_tokens)

    state = State(Recording())
    for language, level in (("fr", "word"), (None, "none")):
        qa.handle(state, [_item("a", _tone())], {**PARAMS, "language": language, "timestamps": level})
    assert seen == [("French", True, 512), (None, False, 512)]


@pytest.mark.logic
def test_backend_params_are_validated_and_default_filled() -> None:
    """`max_new_tokens` is 512 when unset or when the worker is given none, at least 1, and an int."""
    assert QwenAsrParams().max_new_tokens == qa.MAX_NEW_TOKENS == 512
    for bad in (0, -1):
        with pytest.raises(ValueError):
            QwenAsrParams(max_new_tokens=bad)
        with pytest.raises(ValueError, match="at least 1"):
            _run([_item("a", _tone())], backend_params={"max_new_tokens": bad})
    with pytest.raises(ValueError, match="at least 1"):
        _run([_item("a", _tone())], backend_params={"max_new_tokens": True})
    with pytest.raises(ValueError, match="bogus"):
        _run([_item("a", _tone())], backend_params={"bogus": 1})
    state = qa.load({"stub": True, "device": "cpu"})
    assert "outputs" in qa.handle(state, [_item("a", _tone())], {"language": None})[0]
    with pytest.raises(ValueError, match="timestamps"):
        _run([_item("a", _tone())], timestamps="char")


@pytest.mark.logic
def test_load_refuses_a_ref_an_unknown_key_and_both_stub_and_model() -> None:
    """A model loads by commit only; init takes its documented keys."""
    model = {"source": "hf", "id": qa.MODEL_ID, "identity": "main"}
    for init in ({"model": model}, {"stub": True, "bogus": 1}, {"stub": True, "model": model}, {}):
        with pytest.raises(ValueError):
            qa.load(init)


def _cut(text: str) -> str:
    """Return `text` with one copy of each piece that stands 20 times or more on end, as the library's function."""
    return re.sub(r"(.{1,20}?)\1{19,}", r"\1", text)


class _Fakes:
    """Stand-ins for `huggingface_hub` and `qwen_asr` that record how the library is built."""

    def __init__(self, tmp_path: Path) -> None:  # noqa: C901 - the library's stand-ins, built together
        self.tmp_path = tmp_path
        self.calls: list[tuple[Any, ...]] = []
        self.generations: list[dict[str, Any]] = []
        fakes = self

        class Module:
            parameters = staticmethod(fake_parameters)

            device = "unset"
            dtype = None

            def to(self, device: str) -> "Module":
                fakes.calls.append(("to", device))
                return self

            def eval(self) -> "Module":
                fakes.calls.append(("eval",))
                return self

            def generate(self, **kwargs: Any) -> Any:  # noqa: ANN401 - the library's signature
                fakes.generations.append(kwargs)
                answer = fakes.answers.pop(0) if fakes.answers else fakes.answer
                return types.SimpleNamespace(sequences=answer)

            generation_config = types.SimpleNamespace(eos_token_id=[9, 8])

        class ASR:
            def __init__(self, path: str, kwargs: dict[str, Any]) -> None:
                self.model = Module()
                self.forced_aligner: Any = None
                self.max_new_tokens = 0
                fakes.calls.append(("asr", path, str(kwargs["dtype"]), kwargs.get("max_inference_batch_size")))

            @classmethod
            def from_pretrained(cls, path: str, **kwargs: Any) -> "ASR":  # noqa: ANN401 - the library's signature
                return cls(path, kwargs)

            def transcribe(self, *, audio: Any, language: Any, return_time_stamps: bool) -> list[Any]:  # noqa: ANN401
                for _ in range(fakes.chunks):
                    self.model.generate(input_ids=numpy.zeros((1, 2)), max_new_tokens=self.max_new_tokens)
                fakes.calls.append(("transcribe", str(language), str(return_time_stamps)))
                text = fakes.library.detect_and_fix_repetitions(fakes.wrote)
                items = [
                    types.SimpleNamespace(text=w, start_time=0.08 * (i + 1), end_time=0.08 * (i + 2))
                    for i, w in enumerate(text.split())
                ]
                stamps = items if return_time_stamps else None
                return [types.SimpleNamespace(text=f" {text} ", time_stamps=stamps, language=language or fakes.hears)]

        class Aligner:
            timestamp_segment_time = 80.0

            def __init__(self, path: str, kwargs: dict[str, Any]) -> None:
                self.model = Module()
                fakes.calls.append(("aligner", path, str(kwargs["dtype"])))

            @classmethod
            def from_pretrained(cls, path: str, **kwargs: Any) -> "Aligner":  # noqa: ANN401 - the library's signature
                return cls(path, kwargs)

        def snapshot_download(repo: str, *, revision: str) -> str:
            self.calls.append(("download", repo, revision))
            return str(tmp_path / repo.replace("/", "--"))

        self.wrote = "hi"
        self.library = types.SimpleNamespace(detect_and_fix_repetitions=_cut)
        self.modules = {
            "qwen_asr.inference": types.SimpleNamespace(),
            "qwen_asr.inference.utils": self.library,
            "huggingface_hub": types.SimpleNamespace(snapshot_download=snapshot_download),
            "qwen_asr": types.SimpleNamespace(Qwen3ASRModel=ASR, Qwen3ForcedAligner=Aligner),
        }
        self.answer = numpy.array([[0, 0, 1, 9]])
        self.answers: list[Any] = []
        self.chunks = 1
        self.hears = "English"


@pytest.fixture
def fakes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Fakes:
    """Replace `huggingface_hub` and `qwen_asr` with recorders."""
    pytest.importorskip("torch")
    found = _Fakes(tmp_path)
    install_splitter(tmp_path / "installed", monkeypatch)
    for name, module in found.modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return found


@pytest.mark.logic
def test_the_model_loads_from_the_local_snapshot_of_its_commit_in_float32(fakes: _Fakes) -> None:
    """The library gets the downloaded snapshot's path, never the repository id, at the pinned commit in float32."""
    state = qa.load(_init(PASKETTI_WORD))
    assert fakes.calls[:2] == [
        ("download", PASKETTI_WORD, COMMIT),
        ("asr", str(fakes.tmp_path / "drivendata--pasketti-word"), "torch.float32", qa.BATCH_SIZE),
    ]
    assert ("to", "cpu") in fakes.calls and state.model.asr.forced_aligner is None


@pytest.mark.logic
def test_nothing_is_fetched_when_the_packaged_splitter_is_another(
    fakes: _Fakes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The library loads the splitter when it is imported, so its file is checked before that."""
    install_splitter(tmp_path / "installed", monkeypatch, b"another model")
    with pytest.raises(ValueError, match="nagisa_v001.model has sha256"):
        qa.load(_init())
    assert fakes.calls == []


@pytest.mark.logic
def test_the_aligner_loads_at_its_pinned_commit_only_when_times_are_asked_for(fakes: _Fakes) -> None:
    """`none` builds no aligner; the first timed item builds it once, from the snapshot of the pinned commit."""
    state = qa.load(_init())
    qa.handle(state, [_item("a", _tone())], {**PARAMS, "timestamps": "none"})
    assert not [c for c in fakes.calls if c[0] == "aligner"]
    qa.handle(state, [_item("a", _tone()), _item("b", _tone())], PARAMS)
    built = [c for c in fakes.calls if c[0] in ("aligner", "download")]
    assert built[-2:] == [
        ("download", ALIGNER.model.id, ALIGNER.model.ref),
        ("aligner", str(fakes.tmp_path / "Qwen--Qwen3-ForcedAligner-0.6B"), "torch.float32"),
    ]
    assert len([c for c in fakes.calls if c[0] == "aligner"]) == 1


@pytest.mark.logic
def test_the_step_of_the_times_is_the_loaded_aligners(fakes: _Fakes) -> None:
    """The transcript's grid is the aligner's `timestamp_segment_time`, not a constant of the worker."""
    state = qa.load(_init())
    state.model.aligner().timestamp_segment_time = 40.0
    [result] = qa.handle(state, [_item("a", _tone())], PARAMS)
    assert result["outputs"]["transcript"]["time_step_ns"] == 40_000_000
    assert [c for c in fakes.calls if c[0] == "transcribe"] == [("transcribe", "None", "True")]


@pytest.mark.logic
def test_an_answer_that_reaches_the_token_limit_without_an_end_token_is_a_content_fault(fakes: _Fakes) -> None:
    """Generation to `max_new_tokens` with no end token cut the text off: a fault; one that ends is not."""
    state = qa.load(_init())
    params = {**PARAMS, "timestamps": "none", "backend_params": {"max_new_tokens": 2}}
    fakes.answer = numpy.array([[0, 0, 1, 2]])
    [cut] = qa.handle(state, [_item("a", _tone())], params)
    assert isinstance(cut["error"], ContentFault) and "cut off at 2 tokens" in str(cut["error"])
    fakes.answer = numpy.array([[0, 0, 1, 8]])
    [ended] = qa.handle(state, [_item("a", _tone())], params)
    assert "outputs" in ended
    fakes.answer = numpy.array([[0, 0, 1]])
    [short] = qa.handle(state, [_item("a", _tone())], params)
    assert "outputs" in short


def _changed(fakes: _Fakes, **params: Any) -> tuple[str, list[Any]]:  # noqa: ANN401
    """Return the text of four seconds of audio in a given language, and the notes."""
    [result] = qa.handle(qa.load(_init()), [_item("a", _tone(4.0))], {**PARAMS, "language": "en", **params})
    fakes.library.detect_and_fix_repetitions = _cut
    return _read(result).segments[0].text, result.get("notes", [])


@pytest.mark.logic
def test_repeats_the_library_cut_are_counted_between_the_words_around_them(fakes: _Fakes) -> None:
    """`pa` said 30 times becomes one: 29 are gone, between the end of `say` and the start of `now`."""
    fakes.wrote = "say " + "pa " * 30 + "now"
    cut = {"cut_repeats": True}
    text, [note] = _changed(fakes, backend_params=cut)
    assert text == "say pa now"
    where = {REPEATS_REMOVED: [[160_000_000, 240_000_000]]}
    assert note == {"backend": "qwen-asr", "counts": {REPEATS_REMOVED: 29}, "spans_ns": where}
    [untimed] = _changed(fakes, timestamps="none", backend_params=cut)[1]
    assert untimed["spans_ns"] == {REPEATS_REMOVED: [[0, 4_000_000_000]]}


@pytest.mark.logic
def test_every_repeat_is_kept_by_default_and_cut_and_counted_when_asked(fakes: _Fakes) -> None:
    """45 copies stay unless `cut_repeats` is True; 19 are fewer than the library cuts."""
    assert QwenAsrParams().cut_repeats is False
    fakes.wrote = "say " + "pa " * 45 + "now"
    assert _changed(fakes) == (fakes.wrote, [])
    text, [note] = _changed(fakes, backend_params={"cut_repeats": True})
    assert (text, note["counts"]) == ("say pa now", {REPEATS_REMOVED: 44})
    fakes.wrote = "say " + "pa " * 19 + "now"
    assert _changed(fakes, backend_params={"cut_repeats": True}) == (fakes.wrote, [])


@pytest.mark.logic
def test_each_piece_cut_from_a_text_has_its_own_count_and_place() -> None:
    """Of two pieces, the place of the second is found without the copies of the first."""
    kept, raw = "no ha by c", "no" + " ha" * 25 + " by " + "c" * 40
    assert _cut(raw) == kept
    first, second = qa.removed_repeats(raw, kept)
    assert (first.piece, first.copies, kept[-first.from_end :]) == (" ha", 24, " ha by c")
    assert (second.piece, second.copies, kept[-second.from_end :]) == ("c", 39, "c")
    assert qa.removed_repeats(kept, kept) == []


@pytest.mark.contract
def test_backend_serves_both_models_and_declares_its_isolated_env() -> None:
    """The `qwen-asr` backend serves Qwen3-ASR and the child-speech fine-tune, in the `qwen-asr` env."""
    spec = QWEN
    assert spec.models == (qa.MODEL_ID, PASKETTI_WORD) and spec.batch_invariant and spec.devices == ("cuda", "cpu")
    assert spec.min_input_ns == qwen_aligner.MIN_INPUT_NS and spec.stack == "qwen-asr"
    assert spec.env.kind == "isolated" and spec.env.name == "qwen-asr" and spec.worker in spec.worker_sources
    for model in spec.models:
        entry = CATALOGUE.entry(model)
        assert "qwen-asr" in entry.backends and entry.tasks == ("audio.speech_to_text",)
        placed = resolve_execution(
            REGISTRY.spec("audio.speech_to_text"), entry, ExecutionProfile.load(), HOST, REGISTRY, CATALOGUE
        )
        assert placed.backend.name == "qwen-asr"


@pytest.mark.contract
def test_the_licence_records_are_the_cards() -> None:
    """Each model's record names the card it was read from, dated."""
    base, word = CATALOGUE.entry(qa.MODEL_ID), CATALOGUE.entry(PASKETTI_WORD)
    assert base.license.expression == "Apache-2.0" and base.license.verified == {"date": "2026-12-16", "how": "hf-card"}
    assert word.license.expression == "LicenseRef-bigcode-openrail-m" and word.license.commercial_use == "unknown"
    assert word.license.source.startswith(f"{PASKETTI_WORD} README.md at {word.revision}")
    assert "ships no license file" in word.license.source and not word.license.gated
    aligner = CATALOGUE.entry(ALIGNER.model.id)
    assert aligner.license.expression == "Apache-2.0"


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("audio.speech_to_text::", "qwen-asr::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract, the worker running on its load stub."""
    case()


def _env_python(real_worker: RealWorkers) -> str:
    return str(packaged().open_env(QWEN, real_worker.profile, real_worker.device).python)


@pytest.mark.env
@pytest.mark.model
def test_content_fault_isolated_with_real_weights(real_worker: RealWorkers) -> None:
    """On the pinned model, in its env, a content fault leaves batch-mates' transcripts unchanged."""
    items = [_item(i, _tone(2.0 + n)) for n, i in enumerate("abc")]
    worker = real_worker("audio.speech_to_text", "qwen-asr")
    params = {**PARAMS, "timestamps": "none"}
    clean = worker.run(items, params)
    faulted = worker.run(items, {**params, FAULT_KEY: {"fail_items": ["b"]}})
    assert all("outputs" in r for r in clean) and faulted[1]["error"]["fault"] is FaultClass.CONTENT
    assert _same(faulted[0], clean[0]) and _same(faulted[2], clean[2])


@pytest.mark.limits
@pytest.mark.model
def test_edge_inputs_with_real_weights(real_worker: RealWorkers) -> None:
    """The minimum, silence, clipping and three rates each give a transcript or a typed fault, at every level."""
    worker = real_worker("audio.speech_to_text", "qwen-asr")
    n = -(-qwen_aligner.MIN_INPUT_NS * qa.EXPECTED_RATE // 1_000_000_000)
    cases = {
        "minimum": _tone(n / qa.EXPECTED_RATE),
        "silence": _tone(2.0, gain=0.0),
        "clipping": _tone(2.0, gain=40.0),
        **{f"rate-{r}": _tone(1.0, r) for r in (8000, 22050, 48000)},
    }
    for level in ("word", "segment", "none"):
        outputs = run_alone(worker, {k: _item(k, a) for k, a in cases.items()}, {**PARAMS, "timestamps": level})
        assert all(isinstance(from_wire_form(o["transcript"]), Transcript) for o in outputs.values())


@pytest.mark.env
@pytest.mark.model
def test_a_spoken_piece_said_60_times_is_kept_whole_when_repeats_are_not_cut(real_worker: RealWorkers) -> None:
    """The text differs from the one with every repeat exactly when a count says so."""
    archive = fetch(DataManifest.load(MANIFEST), cache_root=default_cache_root())["test-clean.tar.gz"]
    said = numpy.tile(long_form(archive)[: qa.EXPECTED_RATE // 2], 60)
    items = [_item("said", Audio.from_array(said[None, :], qa.EXPECTED_RATE)), _item("silent", _tone(10.0, gain=0.0))]
    worker = real_worker("audio.speech_to_text", "qwen-asr")

    def run(cut: bool) -> list[tuple[bool, list[str]]]:
        """Return whether each item's result counts repeats, and its text."""
        params = {**PARAMS, "timestamps": "none", "language": "en", "backend_params": {"cut_repeats": cut}}
        return [
            (REPEATS_REMOVED in str(r.get("notes")), [s["text"] for s in r["outputs"]["transcript"]["segments"]])
            for r in worker.run(items, params)
        ]

    for (counted, text), (none, plain) in zip(run(True), run(False), strict=True):
        assert not none and counted == (text != plain)


@pytest.mark.env
@pytest.mark.model
def test_declared_minimum_is_the_shortest_audio_the_models_features_take(real_worker: RealWorkers) -> None:
    """In the backend's env the processor's audio features fail below `MIN_INPUT_NS` and run at it."""
    entry = CATALOGUE.entry(qa.MODEL_ID)
    code = (
        "import sys\n"
        "import numpy\n"
        "from huggingface_hub import snapshot_download\n"
        "from transformers import AutoProcessor\n"
        "from qwen_asr.inference.qwen3_asr import Qwen3ASRProcessor\n"
        "p = Qwen3ASRProcessor.from_pretrained(snapshot_download(sys.argv[1], revision=sys.argv[2]))\n"
        "for n in range(int(sys.argv[3]) - 3, int(sys.argv[3]) + 3):\n"
        "    try:\n"
        "        p(text=['x'], audio=[numpy.zeros(n, dtype=numpy.float32)], return_tensors='pt')\n"
        "        print(n, 'ok')\n"
        "    except Exception:\n"
        "        print(n, 'fail')\n"
    )
    n = -(-qwen_aligner.MIN_INPUT_NS * qa.EXPECTED_RATE // 1_000_000_000)
    done = subprocess.run(
        [_env_python(real_worker), "-c", code, entry.id, entry.revision, str(n)],
        capture_output=True,
        text=True,
        check=True,
        timeout=3600,
    )
    seen = {int(a): b for a, b in (line.split() for line in done.stdout.splitlines() if line.endswith(("ok", "fail")))}
    assert seen[n - 1] == "fail" and seen[n] == "ok" and seen[n + 1] == "ok"


@pytest.mark.env
@pytest.mark.model
def test_declared_aligner_step_and_languages_are_the_pinned_models(real_worker: RealWorkers) -> None:
    """The pinned aligner's config gives the 80 ms step and the languages `qwen_aligner.LANGUAGES` names."""
    entry = CATALOGUE.entry(ALIGNER.model.id)
    code = (
        "import json, sys\n"
        "from huggingface_hub import hf_hub_download\n"
        "c = json.load(open(hf_hub_download(sys.argv[1], 'config.json', revision=sys.argv[2])))\n"
        "print(json.dumps([c['timestamp_segment_time'], c['support_languages']]))\n"
    )
    done = subprocess.run(
        [_env_python(real_worker), "-c", code, entry.id, entry.revision],
        capture_output=True,
        text=True,
        check=True,
        timeout=3600,
    )
    import json  # noqa: PLC0415 - only the env tier reads it

    step_ms, languages = json.loads(done.stdout.splitlines()[-1])
    assert round(step_ms * 1_000_000) == qwen_aligner.STEP_NS
    assert {qwen_aligner.LANGUAGES[c] for c in qwen_aligner.LANGUAGES} <= set(languages)


@pytest.mark.logic
def test_the_library_is_asked_for_one_chunk_at_a_time(fakes: _Fakes) -> None:
    """Chunks and aligned pieces of an item go through the library one by one, so memory is bounded by a chunk."""
    qa.load(_init())
    assert [c for c in fakes.calls if c[0] == "asr"][0][3] == qa.BATCH_SIZE == 1


@pytest.mark.logic
def test_a_cut_off_row_of_a_batch_fails_the_item_whichever_row_it_is(fakes: _Fakes) -> None:
    """Rows 0 and 1 end (the pad is an end token, so row 1 is padded with it); row 2 reaches the limit: a fault."""
    state = qa.load(_init())
    params = {**PARAMS, "timestamps": "none", "backend_params": {"max_new_tokens": 2}}
    fakes.answer = numpy.array([[0, 0, 1, 9], [0, 0, 9, 9], [0, 0, 1, 2]])
    [result] = qa.handle(state, [_item("a", _tone())], params)
    assert isinstance(result["error"], ContentFault) and "cut off" in str(result["error"])
    fakes.answer = numpy.array([[0, 0, 1, 2], [0, 0, 9, 9]])
    [first] = qa.handle(state, [_item("a", _tone())], params)
    assert isinstance(first["error"], ContentFault)
    fakes.answer = numpy.array([[0, 0, 1, 9], [0, 0, 9, 9]])
    [ended] = qa.handle(state, [_item("a", _tone())], params)
    assert "outputs" in ended


@pytest.mark.logic
def test_a_cut_off_in_an_earlier_call_is_not_forgotten_by_a_later_one(fakes: _Fakes) -> None:
    """An item generated in two calls (chunks), the first cut off and the second not, is cut off."""
    state = qa.load(_init())
    params = {**PARAMS, "timestamps": "none", "backend_params": {"max_new_tokens": 2}}
    fakes.chunks = 2
    fakes.answers = [numpy.array([[0, 0, 1, 2]]), numpy.array([[0, 0, 1, 9]])]
    [result] = qa.handle(state, [_item("a", _tone())], params)
    assert isinstance(result["error"], ContentFault)


@pytest.mark.logic
def test_audio_over_the_models_span_is_a_content_fault_telling_to_segment_it_first() -> None:
    """The longest span is transcribed, one sample more is refused naming the limit and the remedy."""
    at, over = _run(
        [
            _item("at", _tone(qa.MAX_INPUT_SAMPLES / qa.EXPECTED_RATE)),
            _item("over", _tone((qa.MAX_INPUT_SAMPLES + 1) / 16000)),
        ]
    )
    assert "outputs" in at
    assert isinstance(over["error"], ContentFault) and "segment the audio first" in str(over["error"])


@pytest.mark.contract
def test_the_catalogue_declares_the_span_both_models_take() -> None:
    """Each model of the backend carries the worker's span as `max_input`."""
    for model in (qa.MODEL_ID, PASKETTI_WORD):
        limit = CATALOGUE.entry(model).max_input
        assert limit is not None and (limit.samples, limit.sampling_rate) == (qa.MAX_INPUT_SAMPLES, qa.EXPECTED_RATE)


@pytest.mark.logic
def test_a_word_of_no_length_and_its_neighbours_have_no_span_and_are_named() -> None:
    """The aligner's zero-length PLACE and the words that share its boundaries (ITS, AMIDST) are not placements."""
    words = [("TO", 1.0, 1.1), ("ITS", 1.1, 2.0), ("PLACE", 2.0, 2.0), ("AMIDST", 2.0, 3.0), ("THE", 3.1, 3.3)]
    wire, left = qa.transcript(_decoded("TO ITS PLACE AMIDST THE", words), "word", "clock", 64000, STEP)
    children = wire["segments"][0]["children"]
    assert [(c["text"], c["span"] is None) for c in children] == [
        ("TO", False),
        ("ITS", True),
        ("PLACE", True),
        ("AMIDST", True),
        ("THE", False),
    ]
    assert sorted(left) == ["AMIDST", "ITS", "PLACE"]


@pytest.mark.logic
def test_the_notes_of_the_words_left_without_a_span_are_one_note_of_the_item() -> None:
    """A timed item with such words carries a note of segment 0, and one without carries none."""

    class Collapsed(qa.StubModel):
        def transcribe(
            self,
            samples: numpy.ndarray,
            language: str | None,
            timed: bool,
            max_new_tokens: int,
            cut_repeats: bool = True,
        ) -> qa.Decoded:  # noqa: ARG002
            return qa.Decoded("a b c", [("a", 0.0, 0.5), ("b", 0.5, 0.5), ("c", 0.5, 1.0)])

    [result] = qa.handle(State(Collapsed()), [_item("a", _tone(2.0))], PARAMS)
    [note] = result["notes"]  # no language was heard, so the only note is of the words
    assert (note["segment"], note["backend"], note["fault"]) == (0, "qwen-asr", "content")
    assert "without a span" in note["message"]
    [plain] = qa.handle(
        qa.load({"stub": True, "device": "cpu"}), [_item("a", _tone(2.0))], {**PARAMS, "language": "en"}
    )
    assert "notes" not in plain


@pytest.mark.logic
def test_segment_level_spans_all_the_audio_and_keeps_the_words_left_without_a_span() -> None:
    """A word the aligner collapsed is reported even at segment level, and the segment is not the hull of the others."""
    decoded = _decoded("call me Smith", [("call", 0.1, 0.4), ("me", 1.2, 1.2), ("Smith", 1.2, 1.2)])
    wire, left = qa.transcript(decoded, "segment", "clock", 32000, STEP)
    assert left == ["me", "Smith"]
    assert wire["segments"][0]["children"] == []
    assert wire["segments"][0]["span"] == {"start_ns": 0, "end_ns": 2_000_000_000, "clock_id": "clock"}


@pytest.mark.logic
@pytest.mark.parametrize(
    ("hears", "language", "noted"),
    [
        ("French", "fr", ["fr"]),
        ("Cantonese", "yue", ["yue"]),
        ("Chinese,English", "und", ["zh", "en"]),
        ("English,English", "en", ["en"]),
        ("", None, None),
    ],
)
def test_the_transcript_holds_the_language_the_model_wrote_it_in(
    fakes: _Fakes, hears: str, language: str | None, noted: list[str] | None
) -> None:
    """The library's names become codes; several are `und`, with a note that lists them; none leaves it out."""
    fakes.hears = hears
    [result] = qa.handle(qa.load(_init()), [_item("a", _tone())], PARAMS)
    transcript = _read(result)
    assert transcript.language == language
    assert [n["languages"] for n in result.get("notes", [])] == ([noted] if noted else [])
    fakes.hears = "Japanese"
    [given] = qa.handle(qa.load(_init()), [_item("a", _tone())], {**PARAMS, "language": "fr"})
    assert _read(given).language == "fr" and "notes" not in given
