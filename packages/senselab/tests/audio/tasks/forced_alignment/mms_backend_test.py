"""The `mms` backend of `audio.align`: CTC forced alignment, adapters, limits, loading, licence and contract."""

import json
import platform
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import align_fixture as fx
import numpy
import pytest
from senselab._api.packaged import CATALOGUE
from senselab.audio.tasks.forced_alignment import (
    mms,
    mms_backend,
)
from senselab.audio.tasks.forced_alignment.common import State
from senselab_core.kernel.declare import REGISTRY, BackendSpec, Registry
from senselab_core.kernel.results import Transcript, TranscriptNode
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.time import Span
from senselab_core.kernel.wire import from_wire_form
from senselab_core.runtime.call import Packaged, RunConfig, use_packaged
from senselab_core.runtime.envs import EnvHandle
from senselab_core.runtime.hardware import HardwareInfo
from senselab_core.runtime.licenses import LicensePolicy, LicenseRefused, packaged_lock_records
from senselab_core.runtime.profiles import ExecutionProfile, resolve_execution
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.interpreter import source_tree_python
from senselab_core.testing.workers import RealWorkers, fake_parameters, mit_lock_records, run_alone
from senselab_worker.fake import FAULT_KEY
from senselab_worker.faults import ContentFault, FaultClass, ResourceFault

import senselab as sl

LOCK_RECORDS = packaged_lock_records("senselab")
HOST = HardwareInfo(cpu_count=1, memory_bytes=1, gpus=(), apple_silicon=False, platform="linux-x86_64")
MMS = next(b for b in REGISTRY.backends("audio.align") if b.name == "mms")
COMMIT = "ef" * 20
STEP_NS = 20_000_000


def _run(items: list[dict[str, Any]], *, model: Any = None, faults: dict[str, Any] | None = None, **params: Any) -> Any:  # noqa: ANN401
    state = mms.load({"stub": True, "device": "cpu"})
    if model is not None:
        state = State(model)
    return mms.handle(state, items, {**fx.PARAMS, **params, **({FAULT_KEY: faults} if faults else {})})


def _words(result: dict[str, Any]) -> list[TranscriptNode]:
    return list(fx.read(result).segments[0].children)


@pytest.mark.contract
def test_words_lie_on_the_models_grid_inside_the_audio_in_order() -> None:
    """The words of `one two` are placed from the frame their first character holds, each a whole number of frames."""
    [result] = _run([fx.item("a", fx.tone(2.0))])
    out = fx.read(result)
    step = mms.STUB_STEP_SAMPLES * fx.NS // mms.EXPECTED_RATE
    assert isinstance(out, Transcript) and out.time_step_ns == step
    one, two = _words(result)
    assert (one.text, two.text) == ("one", "two")
    assert one.span is not None and two.span is not None
    assert 0 <= one.span.start_ns < one.span.end_ns <= two.span.start_ns < two.span.end_ns <= 2 * fx.NS
    assert all(s % step == 0 for w in (one, two) for s in (w.span.start_ns, w.span.end_ns))  # type: ignore[union-attr]
    assert one.confidence is not None and 0 < one.confidence <= 1


@pytest.mark.logic
def test_punctuation_is_dropped_from_the_target_but_kept_in_the_words_text() -> None:
    """`Hello, world!` is aligned as `hello` and `world`, and the words keep their text as written."""
    [result] = _run([fx.item("a", fx.tone(3.0), fx.segment("Hello, world!"))])
    assert [w.text for w in _words(result)] == ["Hello,", "world!"]
    assert all(w.span is not None for w in _words(result))


@pytest.mark.logic
def test_a_word_with_no_character_in_the_vocabulary_is_left_unplaced_and_the_rest_are_placed() -> None:
    """`42` has no letter: it stays a word with no span between two placed words."""
    [result] = _run([fx.item("a", fx.tone(3.0), fx.segment("go 42 home"))])
    go, number, home = _words(result)
    assert go.span is not None and number.span is None and home.span is not None


@pytest.mark.logic
def test_a_segment_with_no_character_in_the_vocabulary_is_a_content_fault() -> None:
    """`42` alone gives an empty target: a fault naming the vocabulary."""
    [result] = _run([fx.item("a", fx.tone(), fx.segment("42 7"))])
    assert isinstance(result["error"], ContentFault) and "vocabulary" in str(result["error"])


@pytest.mark.logic
@pytest.mark.parametrize(("count", "needed"), [(600, 1199), (20, 39)])
def test_text_longer_than_its_frames_is_a_content_fault(count: int, needed: int) -> None:
    """In a half second of 24 frames, 600 characters have no room, nor have 20 equal ones and the blanks between."""

    class Coarse(mms.StubModel):
        step_samples = 320

        def emission(self, samples: numpy.ndarray) -> numpy.ndarray:
            frames = max(0, (samples.size - mms.RECEPTIVE_FIELD_SAMPLES) // 320 + 1)
            return numpy.full((frames, len(self.vocabulary)), -3.0, dtype=numpy.float32)

    [result] = _run([fx.item("a", fx.tone(0.5), fx.segment("a" * count))], model=Coarse())
    assert isinstance(result["error"], ContentFault) and f"{needed} frames" in str(result["error"])


@pytest.mark.logic
def test_a_segment_span_under_the_receptive_field_is_a_content_fault() -> None:
    """A span of 399 samples has no frame and 400 has one; no minimum is declared, as text needs a frame a character."""
    short = _run([fx.item("s", fx.tone(1.0), fx.segment("a", (0, 24_937_500)))])[0]
    assert isinstance(short["error"], ContentFault) and "needs" in str(short["error"])
    one = _run([fx.item("s", fx.tone(1.0), fx.segment("a", (0, 25_000_000)))])[0]
    assert "outputs" in one
    assert mms.MIN_INPUT_NS == 25_000_000 and mms.RECEPTIVE_FIELD_SAMPLES == 400 and MMS.min_input_ns is None


@pytest.mark.logic
def test_a_segment_span_over_the_maximum_is_a_content_fault() -> None:
    """60 s is placed, one sample more is refused naming the limit."""
    at = _run([fx.item("a", fx.tone(mms.MAX_INPUT_SAMPLES / mms.EXPECTED_RATE))])[0]
    assert "outputs" in at
    over = _run([fx.item("o", fx.tone(mms.MAX_INPUT_SAMPLES / mms.EXPECTED_RATE + 1.0))])[0]
    assert isinstance(over["error"], ContentFault) and "at most 60000000000 ns" in str(over["error"])
    assert mms.MAX_INPUT_SAMPLES == 960_000


@pytest.mark.logic
def test_the_time_step_is_the_models_and_words_are_placed_on_it() -> None:
    """A model of 640 samples per frame gives a 40 ms step and words on whole 40 ms frames."""

    class Slow(mms.StubModel):
        step_samples = 640

        def emission(self, samples: numpy.ndarray) -> numpy.ndarray:
            frames = max(0, (samples.size - mms.RECEPTIVE_FIELD_SAMPLES) // 640 + 1)
            return numpy.full((frames, len(self.vocabulary)), -3.0, dtype=numpy.float32)

    [result] = _run([fx.item("a", fx.tone(2.0))], model=Slow())
    out = fx.read(result)
    assert out.time_step_ns == 40_000_000
    assert all(w.span.start_ns % 40_000_000 == 0 for w in out.segments[0].children)  # type: ignore[union-attr]


@pytest.mark.logic
def test_the_adapter_of_each_items_language_is_selected() -> None:
    """`fr` selects `fra`, none selects the transcript's, else `eng`; one outside the table is refused."""
    chosen: list[str] = []

    class Recording(mms.StubModel):
        def use(self, adapter: str) -> None:
            chosen.append(adapter)

    german = fx.item("b", fx.tone())
    german["inputs"]["transcript"] |= {"format": "transcript@3.1", "language": "de"}
    _run([fx.item("a", fx.tone())], model=Recording(), language="fr")
    _run([fx.item("a", fx.tone()), german], model=Recording(), language=None)
    assert chosen == ["fra", "eng", "deu"]
    with pytest.raises(ValueError, match="takes language"):
        _run([fx.item("a", fx.tone())], language="ja")
    task = REGISTRY.spec("audio.align")
    assert MMS.unsupported(task.params.model_validate({"language": "zh"})) and not MMS.unsupported(
        task.params.model_validate({"language": "de"})
    )
    assert set(MMS.supports["language"]) == {None, *mms.LANGUAGES} and "ja" not in mms.LANGUAGES


ADAPTERS_AT = "3d33597edbdaaba14a8e858e2c8caa76e3cec0cd"
ADAPTERS = frozenset(
    """
    ara cat ces dan deu ell eng fas fin fra heb hin hun ita kor mal nld nno nob pol por rus spa tel tur ukr
    urd-script_arabic vie
    """.split()
)
"""The adapters of the languages, as read from the model's `vocab.json` at `ADAPTERS_AT`."""


@pytest.mark.logic
def test_every_language_names_an_adapter_the_pinned_model_has() -> None:
    """A name the model lacks fails every recording in its language; another pin means reading the names again."""
    assert CATALOGUE.entry(mms.MODEL_ID).revision == ADAPTERS_AT
    assert set(mms.LANGUAGES.values()) == ADAPTERS


@pytest.mark.logic
def test_every_language_has_an_adapter_of_its_own() -> None:
    """Two languages share no adapter, and each is named by a three-letter code, with a script where it has several."""
    assert all(len(c.partition("-script_")[0]) == 3 for c in mms.LANGUAGES.values()) and len(
        set(mms.LANGUAGES.values())
    ) == len(mms.LANGUAGES)


@pytest.mark.logic
@pytest.mark.parametrize(
    ("audio", "text"), [(fx.tone(channels=2), "mono"), (fx.tone(rate=8000), "16000 Hz")], ids=["stereo", "rate"]
)
def test_unsupported_audio_is_a_content_fault(audio: Any, text: str) -> None:  # noqa: ANN401 - an Audio
    """Stereo or a wrong rate fails that item as a typed content fault."""
    [result] = _run([fx.item("a", audio)])
    assert isinstance(result["error"], ContentFault) and text in str(result["error"])


@pytest.mark.logic
def test_faults_stay_with_their_item_and_backend_params_are_refused() -> None:
    """A content fault and an out of memory leave the third item unchanged; the backend has no params."""
    items = [fx.item(i, fx.tone(1.0 + n / 10)) for n, i in enumerate("abc")]
    clean = _run(items)
    faulted = _run(items, faults={"fail_items": ["a"], "oom_items": ["b"]})
    assert isinstance(faulted[0]["error"], ContentFault) and isinstance(faulted[1]["error"], ResourceFault)
    assert fx.outputs_equal(faulted[2], clean[2])
    with pytest.raises(ValueError, match="no backend params"):
        _run(items, backend_params={"bogus": 1})
    for init in ({"model": {"source": "hf", "id": mms.MODEL_ID, "identity": "main"}}, {"stub": True, "bogus": 1}, {}):
        with pytest.raises(ValueError):
            mms.load(init)


@pytest.mark.logic
def test_the_model_and_each_adapter_load_from_the_snapshot_of_the_pinned_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The base, in float32, its extractor, and each adapter and its vocabulary come from the same local snapshot."""
    pytest.importorskip("torch")
    calls: list[tuple[Any, ...]] = []

    class Module:
        config = types.SimpleNamespace(conv_stride=(5, 2, 2, 2, 2, 2, 4))
        parameters = staticmethod(fake_parameters)

        def to(self, device: str) -> "Module":
            calls.append(("to", device))
            return self

        def eval(self) -> "Module":
            return self

        def load_adapter(self, code: str) -> None:
            calls.append(("adapter", code))

    class Model(Module):
        @classmethod
        def from_pretrained(cls, path: str, **kwargs: Any) -> "Model":  # noqa: ANN401 - the library's signature
            calls.append(("model", path, str(kwargs["dtype"])))
            return cls()

    class Tokenizer:
        pad_token_id = 0

        def __init__(self, code: str) -> None:
            self.code = code

        @classmethod
        def from_pretrained(cls, path: str, **kwargs: Any) -> "Tokenizer":  # noqa: ANN401 - the library's signature
            calls.append(("tokenizer", path, kwargs["target_lang"]))
            return cls(kwargs["target_lang"])

        def get_vocab(self) -> dict[str, int]:
            return {"<pad>": 0, "a": 1, self.code[0]: 2}

    def snapshot_download(repo: str, *, revision: str, allow_patterns: list[str]) -> str:
        calls.append(("download", repo, revision, tuple(p for p in allow_patterns if p.startswith("adapter"))))
        return str(tmp_path)

    extractor = types.SimpleNamespace(from_pretrained=lambda path: calls.append(("extractor", path)))
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=snapshot_download))
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        types.SimpleNamespace(Wav2Vec2ForCTC=Model, Wav2Vec2CTCTokenizer=Tokenizer, Wav2Vec2FeatureExtractor=extractor),
    )
    state = mms.load(
        {"model": {"source": "hf", "id": mms.MODEL_ID, "identity": COMMIT}, "device": "cpu", "dtype": "float32"}
    )
    assert calls[:4] == [
        ("download", mms.MODEL_ID, COMMIT, ()),
        ("model", str(tmp_path), "torch.float32"),
        ("to", "cpu"),
        ("extractor", str(tmp_path)),
    ]
    assert state.model.step_samples == 640
    state.model.use("eng")
    state.model.use("eng")
    state.model.use("fra")
    assert [c for c in calls if c[0] in ("adapter", "tokenizer")] == [
        ("adapter", "eng"),
        ("tokenizer", str(tmp_path), "eng"),
        ("adapter", "fra"),
        ("tokenizer", str(tmp_path), "fra"),
    ]
    assert [c for c in calls if c[0] == "download"][1:] == [
        ("download", mms.MODEL_ID, COMMIT, ("adapter.eng.safetensors",)),
        ("download", mms.MODEL_ID, COMMIT, ("adapter.fra.safetensors",)),
    ]
    assert state.model.vocabulary == {"<pad>": 0, "a": 1, "f": 2} and state.model.blank == 0


@pytest.mark.logic
def test_the_model_gets_the_samples_as_the_extractor_scales_them() -> None:
    """The stub extractor doubles the samples; the stub model gives them back as its logits."""
    torch = pytest.importorskip("torch")

    def extractor(samples: numpy.ndarray, *, sampling_rate: int, return_tensors: str) -> dict[str, Any]:
        assert (sampling_rate, return_tensors) == (mms.EXPECTED_RATE, "pt")
        return {"input_values": 2 * torch.from_numpy(samples)[None]}

    library = mms.Library.__new__(mms.Library)
    vars(library).update(
        device="cpu",
        extractor=extractor,
        model=lambda values: types.SimpleNamespace(logits=values.reshape(1, 1, -1)),
    )
    samples = numpy.array([0.25, -0.5], dtype=numpy.float32)
    assert numpy.allclose(library.emission(samples), torch.log_softmax(torch.tensor([[0.5, -1.0]]), -1))


@pytest.mark.contract
def test_backend_serves_the_pinned_model_on_the_host_and_records_a_non_commercial_card_licence() -> None:
    """`mms` runs in the host env on the pinned model; its record is the card's, `CC-BY-NC-4.0`, commercial use no."""
    spec = MMS
    assert spec.models == (mms.MODEL_ID,) and spec.batch_invariant and spec.env.kind == "host"
    assert spec.stack == "transformers"
    entry = CATALOGUE.entry(mms.MODEL_ID)
    assert entry.backends == ("mms",) and entry.tasks == ("audio.align",) and entry.default_for == ()
    assert entry.max_input is not None
    assert (entry.max_input.samples, entry.max_input.sampling_rate) == (mms.MAX_INPUT_SAMPLES, mms.EXPECTED_RATE)
    assert entry.license.expression == "CC-BY-NC-4.0" and entry.license.commercial_use == "no"
    assert (
        entry.license.verified == {"date": "2026-12-16", "how": "hf-card"}
        and "ships no license file" in entry.license.source
    )
    placed = resolve_execution(REGISTRY.spec("audio.align"), entry, ExecutionProfile.load(), HOST, REGISTRY, CATALOGUE)
    assert placed.backend.name == "mms"


@pytest.mark.logic
def test_the_backend_docstring_says_the_model_is_not_for_commercial_use() -> None:
    """Whoever reads the backend sees that its model's license refuses commercial use."""
    assert "not for commercial use" in (mms_backend.Mms.__doc__ or "")


@pytest.mark.logic
def test_mms_is_refused_before_it_runs_until_it_is_accepted() -> None:
    """The plan warns of the non-commercial model, running it is refused, and accepting it by its id allows it."""
    audio = Audio.from_array(numpy.zeros((1, 16000), dtype=numpy.float32), 16000)
    span = Span(start_ns=0, end_ns=fx.NS, clock_id="c")
    transcript = Transcript(segments=(TranscriptNode(text="a b", span=span),), extent=span, time_step_ns=1)
    call = sl.audio.Align(f"{mms.MODEL_ID}@{CATALOGUE.entry(mms.MODEL_ID).revision}").call(audio, transcript)
    with pytest.warns(UserWarning, match="CC-BY-NC-4.0"):
        planned = sl.plan(call)
    with pytest.raises(LicenseRefused, match="CC-BY-NC-4.0"):
        planned.refuse_unlicensed()
    accepting = RunConfig(licenses=LicensePolicy(accept=frozenset({mms.MODEL_ID})))
    assert not sl.plan(call, config=accepting).refusals


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("audio.align::", "mms::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract, the worker running on its load stub."""
    case()


def _config_of(entry_id: str, file: str = "config.json") -> dict[str, Any]:
    code = (
        "import json, sys\n"
        "from huggingface_hub import hf_hub_download\n"
        "print(json.dumps(json.load(open(hf_hub_download(sys.argv[1], sys.argv[3], revision=sys.argv[2])))))\n"
    )
    entry = CATALOGUE.entry(entry_id)
    done = subprocess.run(
        [sys.executable, "-c", code, entry.id, entry.revision, file],
        capture_output=True,
        text=True,
        check=True,
        timeout=3600,
    )
    config: dict[str, Any] = json.loads(done.stdout.splitlines()[-1])
    return config


@pytest.mark.env
@pytest.mark.model
def test_declared_frame_and_receptive_field_are_the_pinned_models(real_worker: RealWorkers) -> None:
    """The pinned config's strides give a 20 ms step and its kernels a 400-sample receptive field."""
    config = _config_of(mms.MODEL_ID)
    strides, kernels = config["conv_stride"], config["conv_kernel"]
    step, field, jump = 1, 1, 1
    for kernel, stride in zip(kernels, strides, strict=True):
        field += (kernel - 1) * jump
        jump *= stride
        step = jump
    assert step == 320 and field == mms.RECEPTIVE_FIELD_SAMPLES
    assert step * fx.NS // mms.EXPECTED_RATE == STEP_NS
    [result] = real_worker("audio.align", "mms").run([fx.item("a", fx.tone(2.0))], fx.PARAMS)
    assert result["outputs"]["transcript"]["time_step_ns"] == STEP_NS


@pytest.mark.env
@pytest.mark.model
def test_every_language_has_a_vocabulary_in_the_pinned_model() -> None:
    """The vocabulary names each adapter; a code that is not there fails every recording in its language."""
    assert set(mms.LANGUAGES.values()) <= _config_of(mms.MODEL_ID, "vocab.json").keys()


@pytest.mark.env
@pytest.mark.model
def test_word_times_do_not_depend_on_the_level(real_worker: RealWorkers) -> None:
    """The pinned settings ask for scaled input, so audio 20 dB quieter gives the same times."""
    assert _config_of(mms.MODEL_ID, "preprocessor_config.json")["do_normalize"] is True
    items = [fx.item(str(gain), fx.tone(2.0, gain=gain)) for gain in (0.3, 0.03)]
    loud, quiet = (fx.read(r) for r in real_worker("audio.align", "mms").run(items, fx.PARAMS))
    assert [n.span for s in loud.segments for n in s.nodes()] == [n.span for s in quiet.segments for n in s.nodes()]


@pytest.mark.env
@pytest.mark.model
def test_content_fault_isolated_with_real_weights(real_worker: RealWorkers) -> None:
    """On the pinned model a content fault leaves batch-mates' transcripts unchanged."""
    items = [fx.item(i, fx.tone(2.0 + n)) for n, i in enumerate("abc")]
    worker = real_worker("audio.align", "mms")
    clean = worker.run(items, fx.PARAMS)
    faulted = worker.run(items, {**fx.PARAMS, FAULT_KEY: {"fail_items": ["b"]}})
    assert all("outputs" in r for r in clean) and faulted[1]["error"]["fault"] is FaultClass.CONTENT
    assert fx.outputs_equal(faulted[0], clean[0]) and fx.outputs_equal(faulted[2], clean[2])


@pytest.mark.limits
@pytest.mark.model
def test_edge_inputs_with_real_weights(real_worker: RealWorkers) -> None:
    """The minimum, silence, clipping and three rates each give a transcript or a typed fault."""
    worker = real_worker("audio.align", "mms")
    cases = {
        "minimum": fx.tone(mms.RECEPTIVE_FIELD_SAMPLES / mms.EXPECTED_RATE),
        "silence": fx.tone(2.0, gain=0.0),
        "clipping": fx.tone(2.0, gain=40.0),
        **{f"rate-{r}": fx.tone(1.0, r) for r in (8000, 22050, 48000)},
    }
    outputs = run_alone(worker, {k: fx.item(k, a, fx.segment("a")) for k, a in cases.items()}, fx.PARAMS)
    assert all(isinstance(from_wire_form(o["transcript"]), Transcript) for o in outputs.values())


@pytest.mark.logic
def test_one_unplaceable_segment_leaves_the_others_placed() -> None:
    """A digits-only segment and a 10 ms span are unplaced with their words; the good segment is placed."""
    wire = fx.item(
        "a",
        fx.tone(3.0),
        fx.segment("hello world", (0, fx.NS)),
        fx.segment("1999", (fx.NS, 2 * fx.NS)),
        fx.segment("uh", (2 * fx.NS, 2 * fx.NS + 10_000_000)),
    )
    [result] = _run([wire])
    good, digits, short = fx.read(result).segments
    assert good.span is not None and [w.span is not None for w in good.children] == [True, True]
    assert digits.span is not None and (digits.span.start_ns, digits.span.end_ns) == (fx.NS, 2 * fx.NS)
    assert short.span is not None and (short.span.start_ns, short.span.end_ns) == (2 * fx.NS, 2 * fx.NS + 10_000_000)
    assert [w.span for w in digits.children] == [None] and [w.span for w in short.children] == [None]


@pytest.mark.logic
def test_an_untimed_transcript_over_the_limit_says_to_segment_the_audio_first() -> None:
    """A whole recording longer than 60 s is refused with the remedy."""
    [result] = _run([fx.item("o", fx.tone(mms.MAX_INPUT_SAMPLES / mms.EXPECTED_RATE + 1.0))])
    assert isinstance(result["error"], ContentFault) and "segment the audio first" in str(result["error"])


CODES = {"|": 1, **{c: 2 + i for i, c in enumerate("abcdefghijklmnopqrstuvwxyz")}}
"""The amplitude, in hundredths, of the mark each symbol of the stub's vocabulary is coded as."""


class Hears(mms.StubModel):
    """A stub that hears the symbol a frame is marked with (`align_fixture.coded`) and blank elsewhere."""

    step_samples = fx.FRAME

    def emission(self, samples: numpy.ndarray) -> numpy.ndarray:
        """Return the log-probabilities of the marks of each frame of `samples`."""
        frames = max(0, (samples.size - mms.RECEPTIVE_FIELD_SAMPLES) // fx.FRAME + 1)
        logits = numpy.zeros((frames, len(self.vocabulary)), dtype=numpy.float32)
        for f in range(frames):
            symbol = round(float(numpy.abs(samples[f * fx.FRAME : (f + 1) * fx.FRAME]).max()) * 100)
            logits[f, symbol] = 9.0
            logits[f, 0] = max(logits[f, 0], 7.0)
        return logits - numpy.log(numpy.exp(logits).sum(axis=1, keepdims=True))


def _marks(text: str, at: dict[str, int]) -> dict[int, float]:
    return {frame: CODES[symbol] / 100 for symbol, frame in at.items()}


@pytest.mark.logic
def test_a_word_the_segment_cuts_or_that_is_wholly_in_its_context_keeps_its_text_and_has_no_span() -> None:
    """`ab` has `a` before the segment and `b` in it, `cd` is in it, `ef` is after it: only `cd` is placed."""
    marks = _marks("", {"a": 45, "b": 55, "|": 62, "c": 70, "d": 80, "e": 110, "f": 112})
    marks[90] = CODES["|"] / 100
    audio = fx.coded(4.0, marks)
    wire = fx.item(
        "a", audio, fx.segment("ab cd ef", (50 * fx.FRAME * fx.NS // 16000, 100 * fx.FRAME * fx.NS // 16000))
    )
    [result] = _run([wire], model=Hears())
    [segment] = fx.read(result).segments
    ab, cd, ef = segment.children
    assert (ab.text, ab.span, cd.text, ef.text, ef.span) == ("ab", None, "cd", "ef", None)
    assert cd.span is not None and (cd.span.start_ns, cd.span.end_ns) == (1_400_000_000, 1_620_000_000)
    assert segment.span is not None and (segment.span.start_ns, segment.span.end_ns) == (1_000_000_000, 2_000_000_000)
    assert segment.text == "ab cd ef"


@pytest.mark.logic
def test_a_segment_cut_where_the_words_are_whole_keeps_them_placed() -> None:
    """The same audio with the segment `cd` alone, from its first to its last frame, places it."""
    marks = _marks("", {"a": 45, "b": 55, "|": 62, "c": 70, "d": 80, "e": 110, "f": 112})
    wire = fx.item("a", fx.coded(4.0, marks), fx.segment("cd", (65 * 20_000_000, 90 * 20_000_000)))
    [result] = _run([wire], model=Hears())
    [segment] = fx.read(result).segments
    [cd] = segment.children
    assert cd.span is not None and (cd.span.start_ns, cd.span.end_ns) == (1_400_000_000, 1_620_000_000)


def _this_interpreter(backend: BackendSpec, profile: ExecutionProfile, device: str) -> EnvHandle:  # noqa: ARG001 - an EnvOpener
    return EnvHandle(source_tree_python(), platform.python_version(), "1" * 64, "2" * 64, None)


@pytest.mark.logic
def test_the_reason_a_segment_was_not_placed_is_an_event_of_the_planned_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`sl.plan` then a run: a digits-only segment keeps its words unplaced and the run's events say why."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path))
    registry = Registry()
    registry.add_task(REGISTRY.spec("audio.align"))
    for backend in REGISTRY.backends("audio.align"):
        registry.add_backend(
            backend.model_copy(update={"worker": "align_stub_worker_fixture"}) if backend.name == "mms" else backend
        )
    previous = use_packaged(Packaged(CATALOGUE, _this_interpreter, registry, mit_lock_records))
    try:
        audio = fx.tone(3.0)
        segments = (
            TranscriptNode(text="hello world", span=Span(start_ns=0, end_ns=fx.NS, clock_id=audio.anchor.clock_id)),
            TranscriptNode(text="1999", span=Span(start_ns=fx.NS, end_ns=2 * fx.NS, clock_id=audio.anchor.clock_id)),
        )
        transcript = Transcript(
            segments=segments, extent=Span(start_ns=0, end_ns=3 * fx.NS, clock_id=audio.anchor.clock_id), time_step_ns=1
        )
        call = sl.audio.Align(f"{mms.MODEL_ID}@{CATALOGUE.entry(mms.MODEL_ID).revision}").call(audio, transcript)
        accepting = RunConfig(licenses=LicensePolicy(accept=frozenset({mms.MODEL_ID})))
        placed = sl.plan(call, config=accepting)
        run = placed.run()
        assert run.wait(120).done
        [event] = [e for e in run.events() if e.kind == "unplaced"]
    finally:
        use_packaged(previous)
    assert event.unplaced is not None and event.node is not None
    assert (event.unplaced.segment, event.unplaced.backend, event.unplaced.fault) == (1, "mms", "content")
    assert "vocabulary" in event.unplaced.message
