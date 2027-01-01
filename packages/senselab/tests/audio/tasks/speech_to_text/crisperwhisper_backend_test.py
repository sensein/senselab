"""The `crisperwhisper` backend of `audio.speech_to_text`: engines, model, faults and the isolated worker's imports."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy
import pytest
from senselab._api.packaged import CATALOGUE
from senselab.audio.tasks.speech_to_text import crisperwhisper as cw
from senselab.audio.tasks.speech_to_text import (
    crisperwhisper_backend,  # noqa: F401 - declares the backend
)
from senselab.audio.tasks.speech_to_text.crisperwhisper_backend import CrisperWhisperParams
from senselab.audio.tasks.speech_to_text.transcript_wire import DECODED_AGAIN, REPEATS_REMOVED, Changes
from senselab.audio.tasks.speech_to_text.whisper_frontend import CUT_OFF, FILLED_END, FILLED_START, MIN_INPUT_NS
from senselab_core.kernel.declare import REGISTRY, BackendSpec, Env, TaskParams, TaskSpec
from senselab_core.kernel.results import Transcript
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.fetch import DataManifest, default_cache_root, fetch
from senselab_core.runtime.hardware import HardwareInfo
from senselab_core.runtime.keys import Call, Placement, call_identity_of
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.runtime.profiles import ExecutionProfile, NoBackend, resolve_execution
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.librispeech import long_form
from senselab_core.testing.workers import RealWorkers, run_alone
from senselab_worker.fake import FAULT_KEY
from senselab_worker.faults import ContentFault, FaultClass, ResourceFault

LOCK_RECORDS = packaged_lock_records("senselab")

HOST = HardwareInfo(cpu_count=1, memory_bytes=1, gpus=(), apple_silicon=False, platform="linux-x86_64")
PARAMS: dict[str, Any] = {"language": None, "timestamps": "word", "backend_params": {}}
WHISPER = "openai/whisper-large-v3-turbo"
WHISPER_FRAME_NS = 20_000_000  # invariant: a Whisper's timestamp step, 30 s over 1500 encoder positions
PINNED_PREPROCESSOR = {"chunk_length": 30}  # invariant: the pinned model's preprocessor_config.json field
PINNED_CONFIG = {"max_source_positions": 1500}  # invariant: the pinned model's config.json field


def _tone(seconds: float = 1.0, rate: int = 16000, channels: int = 1, gain: float = 0.3) -> Audio:
    t = numpy.arange(max(1, round(seconds * rate))) / rate
    x = (gain * numpy.sin(2 * numpy.pi * 220 * t)).astype(numpy.float32)
    return Audio.from_array(numpy.tile(x, (channels, 1)), rate)


def _item(name: str, audio: Audio) -> dict[str, Any]:
    return {"id": name, "inputs": {"audio": wire_form(audio)}}


def _sent(engine: str = "transformers") -> dict[str, Any]:
    """Return the settings a call without any sends to the worker, but for `engine`."""
    return {**PARAMS, "backend_params": CrisperWhisperParams.model_validate({"engine": engine}).model_dump()}


def _run(items: list[dict[str, Any]], engine: str = "transformers", faults: dict[str, Any] | None = None) -> Any:  # noqa: ANN401
    state = cw.load({"stub": True, "device": "cpu"})
    params = {**PARAMS, "backend_params": {"engine": engine}, **({FAULT_KEY: faults} if faults else {})}
    return cw.handle(state, items, params)


@pytest.mark.contract
def test_two_engines_one_output_schema() -> None:
    """Both engines answer the same `transcript@3.0` shape on the audio's own clock."""
    audio = _tone()
    wires = {e: _run([_item("a", audio)], e)[0]["outputs"]["transcript"] for e in cw.ENGINES}
    for wired in wires.values():
        out: Any = from_wire_form(wired)
        assert json.loads(json.dumps(wire_form(out))) == wired
        assert out.segments[0].span.clock_id == audio.anchor.clock_id
        assert [w.text for w in out.segments[0].children] and all(
            type(w.span.start_ns) is int for w in out.segments[0].children
        )
    assert wires["ct2"].keys() == wires["transformers"].keys()


@pytest.mark.logic
def test_engine_param_selects_the_engine_that_decodes() -> None:
    """The engine named in backend params is the one asked, and only that one."""

    class Engine:
        def __init__(self, name: str, log: list[str]) -> None:
            self.name, self.log, self.stub = name, log, cw.StubModel()

        def transcribe(
            self, samples: numpy.ndarray, language: str, max_new_tokens: int, confidence: bool, edits: cw.Edits
        ) -> cw.Decoded:
            self.log.append(f"{self.name}:{language}:{max_new_tokens}:{confidence}")
            return self.stub.transcribe(samples, language, max_new_tokens, confidence, edits)

    log: list[str] = []
    state = cw.State(None, "cpu", None, {e: Engine(e, log) for e in cw.ENGINES})
    params = {"language": "de", "timestamps": "none", "backend_params": {"engine": "ct2", "max_new_tokens": 9}}
    cw.handle(state, [_item("a", _tone())], params)
    assert log == ["ct2:de:9:True"]


@pytest.mark.logic
def test_a_transcript_that_lost_its_end_is_a_fault_unless_the_caller_accepts_it() -> None:
    """The fault names the limit and the way out; accepted, the transcript has a note of the windows cut off."""

    class Cut(cw.StubModel):
        def transcribe(
            self,
            samples: numpy.ndarray,
            language: str,
            max_new_tokens: int,
            confidence: bool,
            edits: cw.Edits = cw.Edits(),
        ) -> cw.Decoded:
            whole = super().transcribe(samples, language, max_new_tokens, confidence, edits)
            return replace(whole, cut_off=((0, 5), None))

    state = cw.State(None, "cpu", None, {e: Cut() for e in cw.ENGINES})
    [refused] = cw.handle(state, [_item("a", _tone())], PARAMS)
    assert isinstance(refused["error"], ContentFault)
    assert str(refused["error"]) == (
        "the transcript was cut off at 256 tokens; raise max_new_tokens (at most 439), shorten the audio, "
        "or in a call of your own set accept_cut_off to take it as it is"
    )
    [taken] = cw.handle(state, [_item("a", _tone())], {**PARAMS, "backend_params": {"accept_cut_off": True}})
    assert taken["outputs"]["transcript"]["segments"]
    found = {"counts": {"cut_off_windows": 2}, "spans_ns": {"cut_off_windows": [[0, 5]]}}
    assert taken["notes"][-1] == {"backend": "crisperwhisper", **found}


@pytest.mark.logic
def test_the_result_counts_what_the_library_changed_and_a_setting_turns_each_change_off() -> None:
    """The model gets what the caller allows; the note has the counts that are not 0, with the places known."""
    asked: list[cw.Edits] = []

    class Changing(cw.StubModel):
        """Cuts seven repeats, in windows of which one has a known place, when it may."""

        def transcribe(
            self,
            samples: numpy.ndarray,
            language: str,
            max_new_tokens: int,
            confidence: bool,
            edits: cw.Edits = cw.Edits(),
        ) -> cw.Decoded:
            asked.append(edits)
            changes: Changes = {REPEATS_REMOVED: (7, [(0, 5), None]), DECODED_AGAIN: (0, [])}
            whole = super().transcribe(samples, language, max_new_tokens, confidence, edits)
            return replace(whole, changes=changes if edits.cut_repeats else {})

    state = cw.State(None, "cpu", None, {e: Changing() for e in cw.ENGINES})
    given: list[dict[str, Any]] = [{"copies_to_cut": 9}, {"cut_repeats": False}, {"decode_again": False}]
    params = {**PARAMS, "language": "en"}
    changed, kept, _ = (cw.handle(state, [_item("a", _tone())], {**params, "backend_params": g})[0] for g in given)
    [note] = changed["notes"]
    changes = {"counts": {REPEATS_REMOVED: 7}, "spans_ns": {REPEATS_REMOVED: [[0, 5]]}}
    assert note == {"backend": "crisperwhisper", **changes}
    assert "notes" not in kept
    assert asked == [cw.Edits(copies=9), cw.Edits(cut_repeats=False), cw.Edits(decode_again=False)]


@pytest.mark.logic
@pytest.mark.parametrize(
    "backend_params", [{"engine": "onnx"}, {"engine": "ct2", "beam": 5}], ids=["engine", "unknown-param"]
)
def test_unknown_engine_or_backend_param_is_refused(backend_params: dict[str, Any]) -> None:
    """An engine outside `ct2 | transformers` or an unknown backend param raises before any item runs."""
    state = cw.load({"stub": True})
    with pytest.raises(ValueError):
        cw.handle(state, [_item("a", _tone())], {**PARAMS, "backend_params": backend_params})


class _MissingTimes(cw.StubModel):
    """A model whose words omit the first start and the last end, as the library may."""

    def transcribe(self, *given: Any, **named: Any) -> cw.Decoded:  # noqa: ANN401, ARG002 - the library's arguments
        return cw.Decoded([("hi", None, 0.5), ("there", 0.5, None)], [None, None], 0.9)


class _WordsEngine:
    """An engine that detects English and returns the given words, as the library may."""

    time_step_ns = cw.StubModel.time_step_ns

    def __init__(self, words: list[tuple[str, float | None, float | None]]) -> None:
        self.words = words

    def detect(self, samples: numpy.ndarray, least: float | None) -> Any:  # noqa: ANN401 - the library's return
        return cw.StubModel().detect(samples, least)

    def transcribe(self, *given: Any, **named: Any) -> cw.Decoded:  # noqa: ANN401, ARG002 - the library's arguments
        return cw.Decoded(self.words, [None] * len(self.words), 0.9)


@pytest.mark.logic
def test_missing_starts_and_ends_are_counted_and_the_times_do_not_change() -> None:
    """A start and an end the model did not give are filled in, and the note counts both."""
    state = cw.State(None, "cpu", None, {e: _MissingTimes() for e in cw.ENGINES})
    [out] = cw.handle(state, [_item("a", _tone())], PARAMS)
    segments = out["outputs"]["transcript"]["segments"]
    assert [(c["span"]["start_ns"], c["span"]["end_ns"]) for c in segments[0]["children"]] == [
        (0, 500_000_000),
        (500_000_000, 1_000_000_000),
    ]
    assert {"backend": "crisperwhisper", "counts": {FILLED_START: 1, FILLED_END: 1}} in out.get("notes", [])


@pytest.mark.logic
def test_missing_word_times_are_not_counted_at_segment_level() -> None:
    """At `segment` the words are not given, so their missing times are not counted."""
    state = cw.State(None, "cpu", None, {e: _MissingTimes() for e in cw.ENGINES})
    [out] = cw.handle(state, [_item("a", _tone())], {**PARAMS, "timestamps": "segment"})
    segments = out["outputs"]["transcript"]["segments"]
    assert segments[0]["children"] == [] and segments[0]["span"] == {
        "start_ns": 0,
        "end_ns": 1_000_000_000,
        "clock_id": segments[0]["span"]["clock_id"],
    }
    assert all(
        FILLED_START not in n.get("counts", {}) and FILLED_END not in n.get("counts", {}) for n in out.get("notes", [])
    )


@pytest.mark.logic
def test_missing_times_are_not_counted_without_times_or_when_all_times_are_given() -> None:
    """`none` gives no times, and the stub times every word, so neither adds a filled count."""
    state = cw.State(None, "cpu", None, {e: _MissingTimes() for e in cw.ENGINES})
    [untimed] = cw.handle(state, [_item("a", _tone())], {**PARAMS, "timestamps": "none"})
    assert all(
        FILLED_START not in n.get("counts", {}) and FILLED_END not in n.get("counts", {})
        for n in untimed.get("notes", [])
    )
    [timed] = _run([_item("a", _tone())])
    assert all(
        FILLED_START not in n.get("counts", {}) and FILLED_END not in n.get("counts", {})
        for n in timed.get("notes", [])
    )


@pytest.mark.logic
def test_a_word_with_no_start_and_no_end_is_counted_for_both() -> None:
    """One word with neither time is one filled start and one filled end."""
    state = cw.State(
        None, "cpu", None, {e: _WordsEngine([("hi", None, None), ("there", 0.5, 0.8)]) for e in cw.ENGINES}
    )
    [out] = cw.handle(state, [_item("a", _tone())], PARAMS)
    assert [
        (c["span"]["start_ns"], c["span"]["end_ns"]) for c in out["outputs"]["transcript"]["segments"][0]["children"]
    ] == [
        (0, 1_000_000_000),
        (1_000_000_000, 1_000_000_000),
    ]
    assert {"backend": "crisperwhisper", "counts": {FILLED_START: 1, FILLED_END: 1}} in out.get("notes", [])


@pytest.mark.logic
def test_an_end_reported_past_the_audio_is_cut_not_filled() -> None:
    """A reported end past the recording is cut to its end, not counted as filled in."""
    state = cw.State(None, "cpu", None, {e: _WordsEngine([("hi", 0.0, 9.0)]) for e in cw.ENGINES})
    [out] = cw.handle(state, [_item("a", _tone())], PARAMS)
    (word,) = out["outputs"]["transcript"]["segments"][0]["children"]
    assert (word["span"]["start_ns"], word["span"]["end_ns"]) == (0, 1_000_000_000)
    assert all(
        FILLED_START not in n.get("counts", {}) and FILLED_END not in n.get("counts", {}) for n in out.get("notes", [])
    )


@pytest.mark.logic
def test_a_word_with_no_text_and_no_time_is_not_counted() -> None:
    """A word with no text has no time to fill in to count, as an empty chunk of the other backend."""
    state = cw.State(None, "cpu", None, {e: _WordsEngine([("", None, None), ("hi", 0.0, 0.5)]) for e in cw.ENGINES})
    [out] = cw.handle(state, [_item("a", _tone())], PARAMS)
    assert {"backend": "crisperwhisper", "counts": {FILLED_START: 1, FILLED_END: 1}} not in out.get("notes", [])
    assert all(
        FILLED_START not in n.get("counts", {}) and FILLED_END not in n.get("counts", {}) for n in out.get("notes", [])
    )


@pytest.mark.logic
def test_a_segment_spans_the_audio_it_was_decoded_from_not_its_timed_words() -> None:
    """Words timed inside a second of audio: the segment spans the second at `word` and at `segment`."""
    decoded = cw.Decoded([("hi", 0.2, 0.5), ("there", 0.5, 0.8)], [None, None], 0.9)
    for level in ("word", "segment"):
        span = cw.transcript(decoded, level, "c", 10**9, WHISPER_FRAME_NS)["segments"][0]["span"]
        assert (span["start_ns"], span["end_ns"]) == (0, 10**9)


@pytest.mark.logic
def test_timestamp_levels() -> None:
    """`word` has children, `segment` one spanned segment, `none` one untimed segment."""
    decoded = cw.Decoded([("[UM]", 0.0, 0.4), ("hi", 0.4, 2.0)], [0.5, None], 0.9)
    word = cw.transcript(decoded, "word", "c", 1_000_000_000, WHISPER_FRAME_NS)["segments"][0]
    assert [c["text"] for c in word["children"]] == ["[UM]", "hi"] and word["children"][1]["span"]["end_ns"] == 10**9
    assert word["children"][0]["confidence"] == 0.5 and word["confidence"] == 0.9
    assert cw.transcript(decoded, "segment", "c", 10**9, WHISPER_FRAME_NS)["segments"][0]["children"] == []
    assert cw.transcript(decoded, "none", "c", 10**9, WHISPER_FRAME_NS)["segments"][0]["span"] is None
    assert cw.transcript(cw.Decoded([], [], None), "word", "c", 10**9, WHISPER_FRAME_NS)["segments"] == []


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
    """One sample under the declared minimum fails as a content fault; the minimum itself transcribes."""
    n = MIN_INPUT_NS * cw.EXPECTED_RATE // 1_000_000_000
    short, ok = _run([_item("s", _tone((n - 1) / 16000)), _item("o", _tone(n / 16000))])
    assert n == 400 and MIN_INPUT_NS == 25_000_000 and isinstance(short["error"], ContentFault)
    assert "outputs" in ok


@pytest.mark.logic
def test_diagnostics_are_an_output_only_when_requested() -> None:
    """`diagnostics` (windows, chunks, worker seconds) is added by the reserved request param and absent otherwise."""
    state = cw.load({"stub": True, "device": "cpu"})
    item = _item("a", _tone())
    [plain] = cw.handle(state, [item], PARAMS)
    [asked] = cw.handle(state, [item], {**PARAMS, cw.DIAGNOSTICS_KEY: True})
    assert set(plain["outputs"]) == {"transcript"}
    assert set(asked["outputs"]["diagnostics"]) == {
        "windows",
        "chunks",
        "decode_s",
        "confidence_s",
        "engine_build_s",
        "encode_reused",
    }
    assert asked["outputs"]["diagnostics"]["windows"] == 0 and asked["outputs"]["diagnostics"]["chunks"] is None


@pytest.mark.logic
def test_faults_stay_with_their_item() -> None:
    """A content fault and an out of memory leave the third item unchanged, typed, never a gap."""
    items = [_item(i, _tone(1.0 + n / 10)) for n, i in enumerate("abc")]
    clean = _run(items)
    faulted = _run(items, faults={"fail_items": ["a"], "oom_items": ["b"]})
    assert isinstance(faulted[0]["error"], ContentFault) and isinstance(faulted[1]["error"], ResourceFault)
    assert faulted[2] == clean[2]


@pytest.mark.logic
def test_load_refuses_a_ref_an_unknown_key_and_both_stub_and_model() -> None:
    """A model loads by commit only; init takes its documented keys."""
    model = {"source": "hf", "id": cw.MODEL_ID, "identity": "main"}
    for init in ({"model": model}, {"stub": True, "bogus": 1}, {"stub": True, "model": model}, {}):
        with pytest.raises(ValueError):
            cw.load(init)


@pytest.mark.contract
def test_backend_serves_only_the_crisperwhisper_model_and_declares_its_isolated_env() -> None:
    """One backend, isolated, over the one catalogue model that names it; Whisper models are not served by it."""
    (spec,) = [b for b in REGISTRY.backends("audio.speech_to_text") if b.name == "crisperwhisper"]
    assert spec.models == (cw.MODEL_ID,) and spec.env.kind == "isolated" and spec.env.name == "crisperwhisper"
    assert spec.min_input_ns == MIN_INPUT_NS
    assert spec.params.model_fields["engine"].default == cw.DEFAULT_ENGINE and spec.batch_invariant
    entry = CATALOGUE.entry(cw.MODEL_ID)
    assert list(entry.backends) == ["crisperwhisper"] and list(entry.stacks) == [spec.stack]
    profile = ExecutionProfile.load()
    placed = resolve_execution(REGISTRY.spec("audio.speech_to_text"), entry, profile, HOST, REGISTRY, CATALOGUE)
    assert placed.backend.name == "crisperwhisper"
    assert "crisperwhisper" not in CATALOGUE.entry(WHISPER).backends
    whisper = resolve_execution(
        REGISTRY.spec("audio.speech_to_text"), CATALOGUE.entry(WHISPER), profile, HOST, REGISTRY, CATALOGUE
    )
    assert whisper.backend.name == "transformers"
    only = profile.model_copy(update={"stack_preferences": {"audio.speech_to_text": ("crisperwhisper",)}})
    with pytest.raises(NoBackend):
        resolve_execution(
            REGISTRY.spec("audio.speech_to_text"), CATALOGUE.entry(WHISPER), only, HOST, REGISTRY, CATALOGUE
        )


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("audio.speech_to_text::", "crisperwhisper::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract, the worker running on its load stub."""
    case()


@pytest.mark.env
@pytest.mark.model
@pytest.mark.parametrize("engine", cw.ENGINES)
def test_content_fault_isolated_with_real_weights(real_worker: RealWorkers, engine: str) -> None:
    """On the pinned model, in its env, each engine isolates a content fault: batch-mates' transcripts are unchanged."""
    items = [_item(i, _tone(1.0 + n)) for n, i in enumerate("abc")]
    params = _sent(engine)
    worker = real_worker("audio.speech_to_text", "crisperwhisper")
    clean = worker.run(items, params)
    faulted = worker.run(items, {**params, FAULT_KEY: {"fail_items": ["b"]}})
    assert all("outputs" in r for r in clean)
    assert faulted[1]["error"]["fault"] is FaultClass.CONTENT
    assert (faulted[0], faulted[2]) == (clean[0], clean[2])


@pytest.mark.limits
@pytest.mark.model
@pytest.mark.parametrize("engine", cw.ENGINES)
def test_edge_inputs_with_real_weights(real_worker: RealWorkers, engine: str) -> None:
    """One sample, silence, clipping, long input and wrong rates each give a transcript or a typed fault."""
    worker = real_worker("audio.speech_to_text", "crisperwhisper")
    params = _sent(engine)
    cases = {
        "one-sample": _tone(1 / 16000),
        "silence": _tone(2.0, gain=0.0),
        "clipping": _tone(2.0, gain=40.0),
        "long": _tone(70.0),
        **{f"rate-{r}": _tone(1.0, r) for r in (8000, 22050, 48000)},
    }
    outputs = run_alone(worker, {n: _item(n, a) for n, a in cases.items()}, params)
    assert all(from_wire_form(o["transcript"]) is not None for o in outputs.values())


MANIFEST = Path(__file__).parents[6] / "benchmarks" / "manifests" / "librispeech-test-clean.yaml"


def _long_speech() -> numpy.ndarray:
    """Return the samples of the long-form item, fetched through the data cache (`$SENSELAB_DATA_CACHE`)."""
    archive = fetch(DataManifest.load(MANIFEST), cache_root=default_cache_root())["test-clean.tar.gz"]
    return long_form(archive)


@pytest.mark.env
@pytest.mark.model
@pytest.mark.parametrize("engine", cw.ENGINES)
def test_long_form_decode_is_scored_with_real_weights(real_worker: RealWorkers, engine: str) -> None:
    """A real item over 30 s has several windows, as many chunks, every confidence, and no second encoder pass."""
    params = {**_sent(engine), cw.DIAGNOSTICS_KEY: True}
    item = _item("long", Audio.from_array(_long_speech()[None, :], cw.EXPECTED_RATE))
    [result] = real_worker("audio.speech_to_text", "crisperwhisper").run([item], params)
    diagnostics = result["outputs"]["diagnostics"]
    assert diagnostics["windows"] >= 2 and diagnostics["chunks"] == diagnostics["windows"], diagnostics
    assert 0 < diagnostics["encode_reused"] <= diagnostics["windows"], diagnostics
    transcript = from_wire_form(result["outputs"]["transcript"])
    assert isinstance(transcript, Transcript)
    [segment] = transcript.segments
    assert segment.confidence is not None and len(segment.children) > 10, diagnostics
    assert all(word.confidence is not None for word in segment.children), diagnostics


@pytest.mark.env
@pytest.mark.model
@pytest.mark.parametrize("engine", cw.ENGINES)
def test_a_spoken_piece_said_30_times_and_silence_count_what_was_changed(real_worker: RealWorkers, engine: str) -> None:
    """With both changes off no count is given; with them, the text differs exactly when a count says so."""
    piece = _long_speech()[: cw.EXPECTED_RATE // 2]
    items = [
        _item("said", Audio.from_array(numpy.tile(piece, 30)[None, :], cw.EXPECTED_RATE)),
        _item("silent", Audio.from_array(numpy.zeros((1, 10 * cw.EXPECTED_RATE), numpy.float32), cw.EXPECTED_RATE)),
    ]
    worker = real_worker("audio.speech_to_text", "crisperwhisper")

    def run(**backend: bool) -> list[tuple[set[str], list[str]]]:
        """Return the counts of the changes of each item, and its text."""
        backend_params = {"engine": engine, "accept_cut_off": True, **backend}
        results = worker.run(items, {**PARAMS, "language": "en", "backend_params": backend_params})
        return [
            (
                {name for note in r["notes"] for name in note["counts"]} - {CUT_OFF},
                [s["text"] for s in r["outputs"]["transcript"]["segments"]],
            )
            for r in results
        ]

    for (counts, text), (none, plain) in zip(run(), run(cut_repeats=False, decode_again=False), strict=True):
        assert not none and bool(counts) == (text != plain)


@pytest.mark.logic
def test_confidence_is_a_declared_backend_param_that_defaults_on() -> None:
    """`confidence` is in the param schema, default true, and the worker accepts it."""
    assert CrisperWhisperParams.model_fields["confidence"].default is True
    state = cw.load({"stub": True, "device": "cpu"})
    params = {**PARAMS, "backend_params": {"confidence": False}}
    assert "outputs" in cw.handle(state, [_item("a", _tone())], params)[0]


@pytest.mark.logic
def test_confidence_off_and_on_never_share_a_logical_key() -> None:
    """Everything else equal, `confidence` false and true build different keys."""
    task = TaskSpec(name="t", version="1", kind="transform", inputs={"audio": "Audio"}, outputs={}, params=TaskParams)
    backend = BackendSpec(
        task="t",
        name="crisperwhisper",
        version="1",
        stack="crisperwhisper",
        env=Env.host(),
        devices=("cpu",),
        batch_invariant=True,
        worker=cw.WORKER_MODULE,
        load_stub={},
        params=CrisperWhisperParams,
    )
    call = Call(task=task, params=TaskParams(), inputs={"audio": "content:" + "a" * 64})

    def digest(confidence: bool) -> str:
        placement = Placement(backend=backend, backend_params=CrisperWhisperParams(confidence=confidence), device="cpu")
        return call_identity_of(call, placement).digest()

    assert digest(True) != digest(False)


@pytest.mark.logic
def test_every_transcript_states_the_models_timestamp_step(tmp_path: Path) -> None:
    """The step is read from a snapshot's configs; the pinned model's is one Whisper frame, and the stub's too."""
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(PINNED_PREPROCESSOR), "utf-8")
    (tmp_path / "config.json").write_text(json.dumps(PINNED_CONFIG), "utf-8")
    assert cw.snapshot_time_step_ns(tmp_path) == WHISPER_FRAME_NS
    for engine in ("ct2", "transformers"):
        for level in ("word", "segment", "none"):
            state = cw.load({"stub": True, "device": "cpu"})
            params = {**PARAMS, "timestamps": level, "backend_params": {"engine": engine}}
            [result] = cw.handle(state, [_item("a", _tone())], params)
            assert result["outputs"]["transcript"]["time_step_ns"] == WHISPER_FRAME_NS


@pytest.mark.env
@pytest.mark.model
def test_time_step_is_the_loaded_models_timestamp_step(real_worker: RealWorkers) -> None:
    """On the pinned model, in its env, every transcript states one Whisper frame as its step."""
    worker = real_worker("audio.speech_to_text", "crisperwhisper")
    [result] = worker.run([_item("a", _tone(2.0))], _sent())
    assert result["outputs"]["transcript"]["time_step_ns"] == WHISPER_FRAME_NS
