"""The `pasketti-phonetic` backend of `audio.align`: IPA words and phones, float32 only, loading and contract."""

import difflib
import json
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
    pasketti_phonetic as pp,
)
from senselab.audio.tasks.forced_alignment.common import MARGIN_SAMPLES, NOISE_RMS, State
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
from senselab_worker.precision import PrecisionMismatch

LOCK_RECORDS = packaged_lock_records("senselab")
HOST = HardwareInfo(cpu_count=1, memory_bytes=1, gpus=(), apple_silicon=False, platform="linux-x86_64")
PHONETIC = next(b for b in REGISTRY.backends("audio.align") if b.name == "pasketti-phonetic")
COMMIT = "12" * 20
SYMBOLS = (pp.BLANK, "|", "ɛ", "n", "æ")


STEP = pp.STUB_STEP_SAMPLES


def window_frames(samples: numpy.ndarray) -> int:
    """Return the frames of a window of `samples`."""
    return max(0, (samples.size - pp.RECEPTIVE_FIELD_SAMPLES) // STEP + 1)


class Scripted(pp.StubModel):
    """A stub whose logits favour the given labels from the first frame of the segment, blank elsewhere."""

    symbols = SYMBOLS

    def __init__(self, frames: list[int]) -> None:
        """Favour `frames`, one label per frame, from the frame the window's left margin ends."""
        self.frames = frames

    def logits(self, samples: numpy.ndarray) -> numpy.ndarray:
        """Return logits favouring the labels in the segment's frames and blank in the margins."""
        labels = [0] * window_frames(samples)
        first = MARGIN_SAMPLES // STEP
        labels[first : first + len(self.frames)] = self.frames
        out = numpy.zeros((len(labels), len(SYMBOLS)), dtype=numpy.float32)
        out[numpy.arange(len(labels)), labels] = 8.0
        return out


class Edged(pp.StubModel):
    """A stub with the model's edge behaviour: a phone at the first and last frame of its window, wherever speech is.

    A frame holding loud samples emits `ɛ`; the window's first frame emits `æ` and its last `n` whatever it holds.
    With `joined` no word delimiter separates them from the speech, as the model leaves none; else one does.
    """

    symbols = SYMBOLS

    def __init__(self, *, joined: bool = False) -> None:
        """Record the windows it was given."""
        self.windows: list[numpy.ndarray] = []
        self.joined = joined

    def logits(self, samples: numpy.ndarray) -> numpy.ndarray:
        """Return the edge and loud-frame emissions of the window."""
        self.windows.append(samples)
        frames = window_frames(samples)
        labels = [0] * frames
        for f in range(frames):
            if numpy.abs(samples[f * STEP : (f + 1) * STEP]).max() > 0.05:
                labels[f] = 2
        labels[0], labels[-1] = 4, 3
        if not self.joined:
            labels[1], labels[-2] = 1, 1
        out = numpy.zeros((frames, len(SYMBOLS)), dtype=numpy.float32)
        out[numpy.arange(frames), labels] = 8.0
        return out


class Marked(pp.StubModel):
    """A stub that emits the symbol a frame is marked with (`align_fixture.coded`, hundredths), blank elsewhere."""

    symbols = SYMBOLS

    def logits(self, samples: numpy.ndarray) -> numpy.ndarray:
        """Return logits favouring the mark of each frame."""
        frames = window_frames(samples)
        labels = [round(float(numpy.abs(samples[f * STEP : (f + 1) * STEP]).max()) * 100) for f in range(frames)]
        out = numpy.zeros((frames, len(SYMBOLS)), dtype=numpy.float32)
        out[numpy.arange(frames), labels] = 8.0
        return out


def _run(items: list[dict[str, Any]], *, model: Any = None, faults: dict[str, Any] | None = None, **params: Any) -> Any:  # noqa: ANN401
    state = pp.load({"stub": True, "device": "cpu"})
    if model is not None:
        state = State(model)
    return pp.handle(state, items, {**fx.PARAMS, **params, **({FAULT_KEY: faults} if faults else {})})


@pytest.mark.contract
def test_the_segment_is_the_ipa_the_model_hears_dividing_into_words_and_phones() -> None:
    """Frames `ɛ ɛ _ n | æ n` are the words `ɛn` and `æn`, each dividing into its symbols, on the model's step."""
    frames = [0, 2, 2, 0, 3, 1, 4, 3, 0]
    [result] = _run([fx.item("a", fx.tone(1.0), fx.segment("not read"))], model=Scripted(frames))
    out = fx.read(result)
    assert isinstance(out, Transcript) and out.time_step_ns == pp.STUB_STEP_SAMPLES * fx.NS // pp.EXPECTED_RATE
    [segment] = out.segments
    assert segment.text == "ɛn æn" and [w.text for w in segment.children] == ["ɛn", "æn"]
    first, second = segment.children
    assert [p.text for p in first.children] == ["ɛ", "n"] and [p.text for p in second.children] == ["æ", "n"]
    step = out.time_step_ns
    assert step is not None and first.span is not None and second.span is not None
    assert (first.span.start_ns, first.span.end_ns) == (step, 5 * step) and second.span.start_ns == 6 * step
    assert segment.span is not None and (segment.span.start_ns, segment.span.end_ns) == (0, fx.NS)
    assert all(p.confidence is not None and 0 < p.confidence <= 1 for w in segment.children for p in w.children)


@pytest.mark.logic
def test_a_segment_where_no_phone_is_heard_has_no_words_and_a_note_says_so() -> None:
    """The given words are gone from the output, so the run says that nothing was heard there."""

    class Deaf(pp.StubModel):
        def logits(self, samples: numpy.ndarray) -> numpy.ndarray:
            frames = super().logits(samples)
            frames[:] = 0.0
            frames[:, pp.STUB_SYMBOLS.index(pp.BLANK)] = 5.0
            return frames

    [result] = pp.handle(State(Deaf()), [fx.item("a", fx.tone(), fx.segment("hello"))], fx.PARAMS)
    [segment] = fx.read(result).segments
    assert segment.text == "" and segment.children == ()
    [note] = [n for n in result["notes"] if "segment" in n]
    assert (note["segment"], note["backend"]) == (0, "pasketti-phonetic")
    assert note["message"] == "no word heard in the segment"


@pytest.mark.logic
def test_the_input_texts_content_does_not_change_the_output() -> None:
    """The model recognises; two transcripts with different text and the same span give the same transcript."""
    a = _run([fx.item("a", fx.tone(1.0), fx.segment("hello there"))], model=Scripted([2, 3]))
    b = _run([fx.item("a", fx.tone(1.0), fx.segment("zebra"))], model=Scripted([2, 3]))
    assert fx.outputs_equal(a[0], b[0])


@pytest.mark.logic
def test_each_segment_is_recognised_in_its_own_span_and_one_with_no_phone_has_no_words() -> None:
    """A silent first segment keeps its place with no words; the second's words are offset to its span."""
    heard = iter([[0, 0], [0, 2, 3, 0]])

    class Two(Scripted):
        def logits(self, samples: numpy.ndarray) -> numpy.ndarray:
            self.frames = next(heard)
            return super().logits(samples)

    wire = fx.item("a", fx.tone(2.0), fx.segment("a", (0, fx.NS)), fx.segment("b", (fx.NS, 2 * fx.NS)))
    [result] = _run([wire], model=Two([]))
    out = fx.read(result)
    silent, spoken = out.segments
    assert silent.children == () and silent.span is not None and silent.span.end_ns == fx.NS
    assert spoken.span is not None and (spoken.span.start_ns, spoken.span.end_ns) == (fx.NS, 2 * fx.NS)


@pytest.mark.logic
def test_audio_with_no_phone_is_a_segment_with_no_words_not_a_fault() -> None:
    """All blanks is silence: the segment stays, with no words."""
    [result] = _run([fx.item("a", fx.tone(1.0))], model=Scripted([0, 0, 0]))
    [segment] = fx.read(result).segments
    assert segment.children == () and segment.span is not None and segment.span.end_ns == fx.NS


@pytest.mark.logic
def test_pasketti_phonetic_time_step_from_conv_strides() -> None:
    """The step is the product of the convolution strides at 16 kHz: 20 ms for the model's, following the strides."""
    assert pp.step_samples((5, 2, 2, 2, 2, 2, 2)) == 320
    assert pp.step_samples((5, 2, 2, 2, 2, 2, 2)) * fx.NS // pp.EXPECTED_RATE == 20_000_000
    assert pp.step_samples((5, 2, 2, 2, 2, 2, 4)) == 640 and pp.step_samples((4, 2)) == 8


@pytest.mark.logic
def test_pasketti_phonetic_refuses_non_fp32(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A backend param, `dtype` or any, and a model that loads in half precision are refused."""
    with pytest.raises(ValueError, match=r"no backend params, got \['dtype'\]"):
        _run([fx.item("a", fx.tone())], backend_params={"dtype": "float32"})
    pytest.importorskip("torch")

    class Half:
        parameters = staticmethod(lambda: fake_parameters("float16"))
        config = types.SimpleNamespace(conv_stride=(5, 2, 2, 2, 2, 2, 2), vocab_size=2)

        @classmethod
        def from_pretrained(cls, path: str, **kwargs: Any) -> "Half":  # noqa: ANN401 - the library's signature
            return cls()

        def to(self, device: str) -> "Half":  # noqa: ARG002
            return self

        def eval(self) -> "Half":
            return self

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        types.SimpleNamespace(snapshot_download=lambda *a, **k: str(tmp_path)),  # noqa: ARG005
    )
    monkeypatch.setitem(
        sys.modules, "transformers", types.SimpleNamespace(WavLMForCTC=Half, Wav2Vec2FeatureExtractor=object)
    )
    with pytest.raises(PrecisionMismatch, match="built in float16, but its backend runs float32"):
        pp.load({"model": {"source": "hf", "id": pp.MODEL_ID, "identity": COMMIT}, "device": "cpu", "dtype": "float32"})


@pytest.mark.logic
def test_the_model_loads_in_float32_from_the_snapshot_of_its_commit_with_its_step_and_symbols(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The library gets the local snapshot at the pinned commit in float32; step and symbols come from it."""
    pytest.importorskip("torch")
    (tmp_path / "vocab.json").write_text(json.dumps({"<blank>": 0, "|": 1, "ɛ": 2}))
    calls: list[Any] = []

    class Model:
        parameters = staticmethod(fake_parameters)
        config = types.SimpleNamespace(conv_stride=(5, 2, 2, 2, 2, 2, 4), vocab_size=3)

        @classmethod
        def from_pretrained(cls, path: Any, **kwargs: Any) -> "Model":  # noqa: ANN401 - the library's signature
            calls.append(("model", str(path), str(kwargs["dtype"])))
            return cls()

        def to(self, device: str) -> "Model":
            calls.append(("to", device))
            return self

        def eval(self) -> "Model":
            return self

    class Extractor:
        @classmethod
        def from_pretrained(cls, path: Any) -> "Extractor":  # noqa: ANN401 - the library's signature
            calls.append(("extractor", str(path)))
            return cls()

    def snapshot_download(repo: str, *, revision: str, allow_patterns: list[str]) -> str:  # noqa: ARG001
        calls.append(("download", repo, revision))
        return str(tmp_path)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=snapshot_download))
    monkeypatch.setitem(
        sys.modules, "transformers", types.SimpleNamespace(WavLMForCTC=Model, Wav2Vec2FeatureExtractor=Extractor)
    )
    state = pp.load(
        {"model": {"source": "hf", "id": pp.MODEL_ID, "identity": COMMIT}, "device": "cpu", "dtype": "float32"}
    )
    assert calls == [
        ("download", pp.MODEL_ID, COMMIT),
        ("model", str(tmp_path), "torch.float32"),
        ("to", "cpu"),
        ("extractor", str(tmp_path)),
    ]
    assert state.model.step_samples == 640 and state.model.symbols == ("<blank>", "|", "ɛ")


@pytest.mark.logic
def test_a_segment_over_the_maximum_or_under_the_minimum_is_a_content_fault() -> None:
    """30 s is recognised, one sample more is refused naming the limit; under 400 samples has no frame."""
    over = _run([fx.item("o", fx.tone(pp.MAX_INPUT_SAMPLES / pp.EXPECTED_RATE + 1.0))])[0]
    assert isinstance(over["error"], ContentFault) and "at most 30 s" in str(over["error"])
    assert "outputs" in _run([fx.item("m", fx.tone(pp.MAX_INPUT_SAMPLES / pp.EXPECTED_RATE))])[0]
    short = _run([fx.item("s", fx.tone(1.0), fx.segment("a", (0, 24_937_500)))])[0]
    assert isinstance(short["error"], ContentFault) and "needs" in str(short["error"])
    assert pp.MAX_INPUT_SAMPLES == 480_000 and pp.MIN_INPUT_NS == 25_000_000 == PHONETIC.min_input_ns


@pytest.mark.logic
def test_language_is_english_or_unset_and_unknown_backend_params_are_refused() -> None:
    """The model is English; the declaration refuses another language and the worker defends it."""
    task = REGISTRY.spec("audio.align")
    assert not PHONETIC.unsupported(task.params.model_validate({"language": "en"}))
    assert PHONETIC.unsupported(task.params.model_validate({"language": "de"}))
    with pytest.raises(ValueError, match="English"):
        _run([fx.item("a", fx.tone())], language="de")
    with pytest.raises(ValueError, match="bogus"):
        _run([fx.item("a", fx.tone())], backend_params={"bogus": 1})


@pytest.mark.logic
@pytest.mark.parametrize(
    ("audio", "text"), [(fx.tone(channels=2), "mono"), (fx.tone(rate=8000), "16000 Hz")], ids=["stereo", "rate"]
)
def test_unsupported_audio_is_a_content_fault(audio: Any, text: str) -> None:  # noqa: ANN401 - an Audio
    """Stereo or a wrong rate fails that item as a typed content fault."""
    [result] = _run([fx.item("a", audio)])
    assert isinstance(result["error"], ContentFault) and text in str(result["error"])


@pytest.mark.logic
def test_faults_stay_with_their_item_and_load_refuses_a_ref() -> None:
    """A content fault and an out of memory leave the third item unchanged; a model loads by commit only."""
    items = [fx.item(i, fx.tone(1.0 + n / 10)) for n, i in enumerate("abc")]
    clean = _run(items)
    faulted = _run(items, faults={"fail_items": ["a"], "oom_items": ["b"]})
    assert isinstance(faulted[0]["error"], ContentFault) and isinstance(faulted[1]["error"], ResourceFault)
    assert fx.outputs_equal(faulted[2], clean[2])
    for init in ({"model": {"source": "hf", "id": pp.MODEL_ID, "identity": "main"}}, {"stub": True, "bogus": 1}, {}):
        with pytest.raises(ValueError):
            pp.load(init)


@pytest.mark.contract
def test_backend_serves_the_pinned_model_on_the_host_with_its_openrail_card_record() -> None:
    """`pasketti-phonetic` runs in the host env; its record is the card's `bigcode-openrail-m`, no file shipped."""
    spec = PHONETIC
    assert spec.models == (pp.MODEL_ID,) and spec.batch_invariant and spec.env.kind == "host"
    assert spec.stack == "transformers" and spec.min_input_ns == pp.MIN_INPUT_NS
    entry = CATALOGUE.entry(pp.MODEL_ID)
    assert entry.backends == ("pasketti-phonetic",) and entry.tasks == ("audio.align",)
    assert entry.max_input is not None
    assert (entry.max_input.samples, entry.max_input.sampling_rate) == (pp.MAX_INPUT_SAMPLES, pp.EXPECTED_RATE)
    assert entry.license.expression == "LicenseRef-bigcode-openrail-m" and entry.license.commercial_use == "unknown"
    assert entry.license.verified == {"date": "2026-12-16", "how": "hf-card"} and not entry.license.gated
    assert entry.license.source.startswith(f"{pp.MODEL_ID} README.md at {entry.revision}")
    assert "ships no license file" in entry.license.source
    placed = resolve_execution(REGISTRY.spec("audio.align"), entry, ExecutionProfile.load(), HOST, REGISTRY, CATALOGUE)
    assert placed.backend.name == "pasketti-phonetic"


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("audio.align::", "pasketti-phonetic::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract, the worker running on its load stub."""
    case()


@pytest.mark.env
@pytest.mark.model
def test_declared_step_receptive_field_and_symbols_are_the_pinned_models(real_worker: RealWorkers) -> None:
    """The pinned config's strides give the 20 ms step the transcript states, and its kernels the 400-sample field."""
    entry = CATALOGUE.entry(pp.MODEL_ID)
    code = (
        "import json, sys\n"
        "from huggingface_hub import hf_hub_download\n"
        "print(json.dumps(json.load(open(hf_hub_download(sys.argv[1], 'config.json', revision=sys.argv[2])))))\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code, entry.id, entry.revision], capture_output=True, text=True, check=True, timeout=3600
    )
    config = json.loads(done.stdout.splitlines()[-1])
    field, jump = 1, 1
    for kernel, stride in zip(config["conv_kernel"], config["conv_stride"], strict=True):
        field += (kernel - 1) * jump
        jump *= stride
    assert field == pp.RECEPTIVE_FIELD_SAMPLES and jump == pp.step_samples(tuple(config["conv_stride"]))
    [result] = real_worker("audio.align", "pasketti-phonetic").run([fx.item("a", fx.tone(2.0))], fx.PARAMS)
    assert result["outputs"]["transcript"]["time_step_ns"] == jump * fx.NS // pp.EXPECTED_RATE == 20_000_000


@pytest.mark.env
@pytest.mark.model
def test_content_fault_isolated_with_real_weights(real_worker: RealWorkers) -> None:
    """On the pinned model a content fault leaves batch-mates' transcripts unchanged."""
    items = [fx.item(i, fx.tone(2.0 + n)) for n, i in enumerate("abc")]
    worker = real_worker("audio.align", "pasketti-phonetic")
    clean = worker.run(items, fx.PARAMS)
    faulted = worker.run(items, {**fx.PARAMS, FAULT_KEY: {"fail_items": ["b"]}})
    assert all("outputs" in r for r in clean) and faulted[1]["error"]["fault"] is FaultClass.CONTENT
    assert fx.outputs_equal(faulted[0], clean[0]) and fx.outputs_equal(faulted[2], clean[2])


@pytest.mark.limits
@pytest.mark.model
def test_edge_inputs_with_real_weights(real_worker: RealWorkers) -> None:
    """The minimum, silence, clipping, three rates and the 60 s maximum each give a transcript or a typed fault."""
    worker = real_worker("audio.align", "pasketti-phonetic")
    cases = {
        "minimum": fx.tone(pp.RECEPTIVE_FIELD_SAMPLES / pp.EXPECTED_RATE),
        "silence": fx.tone(2.0, gain=0.0),
        "clipping": fx.tone(2.0, gain=40.0),
        **{f"rate-{r}": fx.tone(1.0, r) for r in (8000, 22050, 48000)},
        "maximum": fx.tone(pp.MAX_INPUT_SAMPLES / pp.EXPECTED_RATE),
    }
    outputs = run_alone(worker, {k: fx.item(k, a) for k, a in cases.items()}, fx.PARAMS)
    assert all(isinstance(from_wire_form(o["transcript"]), Transcript) for o in outputs.values())
    [over] = worker.run([fx.item("over", fx.tone(pp.MAX_INPUT_SAMPLES / pp.EXPECTED_RATE + 1.0))], fx.PARAMS)
    assert over["error"]["fault"] is FaultClass.CONTENT


@pytest.mark.logic
def test_the_edge_phones_of_the_window_are_not_the_words_boundaries() -> None:
    """A model that emits a phone at each end of its window still gives the burst's own onset and offset."""
    [result] = _run([fx.item("a", fx.burst(3.0, 1.0, 1.5))], model=Edged())
    [segment] = fx.read(result).segments
    [word] = segment.children
    assert word.text == "ɛ" and word.span is not None
    step_ns = STEP * fx.NS // pp.EXPECTED_RATE
    assert (word.span.start_ns, word.span.end_ns) == (50 * step_ns, 75 * step_ns)


@pytest.mark.logic
def test_the_window_is_the_segment_with_real_context_and_the_same_noise_where_there_is_none() -> None:
    """A middle segment has the audio around it as margins; at the recording's edges the margin is the same noise."""
    model = Edged()
    x = numpy.concatenate([numpy.full(24000, 0.01), numpy.full(16000, 0.02), numpy.full(24000, 0.03)]).astype(
        numpy.float32
    )
    audio = Audio.from_array(x[None, :], 16000)
    wire = fx.item("a", audio, fx.segment("m", (fx.NS * 3 // 2, fx.NS * 5 // 2)), fx.segment("e", (0, fx.NS // 2)))
    _run([wire], model=model)
    margin = MARGIN_SAMPLES
    middle, edge = model.windows
    assert middle.size == 16000 + 2 * margin
    numpy.testing.assert_array_equal(middle[:margin], x[24000 - margin : 24000])
    numpy.testing.assert_array_equal(middle[margin + 16000 :], x[40000 : 40000 + margin])
    assert edge.size == 8000 + 2 * margin
    numpy.testing.assert_array_equal(edge[margin : margin + 8000], x[:8000])
    assert abs(float(numpy.sqrt(numpy.mean(edge[:margin] ** 2))) - NOISE_RMS) < NOISE_RMS * 0.1
    assert (MARGIN_SAMPLES, NOISE_RMS) == (8000, 1e-4)
    second = Edged()
    _run([wire], model=second)
    numpy.testing.assert_array_equal(second.windows[1][:margin], edge[:margin])


@pytest.mark.logic
def test_speech_in_the_margin_gives_no_word_and_a_word_cut_by_the_segment_edge_has_no_span() -> None:
    """A burst before the segment is context and gives no word; one running across its edge keeps its text, no span."""
    wire = fx.item("a", fx.burst(4.0, 0.6, 2.2), fx.segment("s", (fx.NS, 2 * fx.NS)))
    [result] = _run([wire], model=Edged())
    [segment] = fx.read(result).segments
    [word] = segment.children
    assert word.text == "ɛ" and word.span is None
    assert segment.span is not None and (segment.span.start_ns, segment.span.end_ns) == (fx.NS, 2 * fx.NS)
    outside = fx.item("a", fx.burst(4.0, 0.6, 0.9), fx.segment("s", (fx.NS, 2 * fx.NS)))
    [none] = _run([outside], model=Edged())
    assert fx.read(none).segments[0].children == ()


@pytest.mark.logic
def test_one_unplaceable_segment_leaves_the_others_placed() -> None:
    """A 10 ms span is unplaced; the good segment is recognised."""
    wire = fx.item(
        "a",
        fx.burst(3.0, 1.0, 1.5),
        fx.segment("x", (0, 2 * fx.NS)),
        fx.segment("uh", (2 * fx.NS, 2 * fx.NS + 10_000_000)),
    )
    [result] = _run([wire], model=Edged())
    good, short = fx.read(result).segments
    assert good.children and [w.span for w in short.children] == [None]
    assert short.span is not None and (short.span.start_ns, short.span.end_ns) == (2 * fx.NS, 2 * fx.NS + 10_000_000)


@pytest.mark.logic
def test_an_untimed_transcript_over_the_limit_says_to_segment_the_audio_first() -> None:
    """A whole recording longer than 30 s is refused with the remedy."""
    [result] = _run([fx.item("o", fx.tone(pp.MAX_INPUT_SAMPLES / pp.EXPECTED_RATE + 1.0))])
    assert isinstance(result["error"], ContentFault) and "segment the audio first" in str(result["error"])


EDGE_FRAMES = 4
"""How far, in 20 ms frames, a word start may lie from that of the same word of another run or of MMS.

The end of a word between words is not asserted: it stops with the last phone, 1 to 7 frames before the MMS word's,
which takes in the pause that follows.
"""
SPEECH = next(p for p in Path(__file__).resolve().parents if (p / "tutorial_audio_files").is_dir()) / (
    "tutorial_audio_files/sample_speech.wav"
)


def _speech_clip() -> numpy.ndarray:
    import soundfile  # noqa: PLC0415 - only the env tier reads it
    from senselab.signal.tasks.resample import resample_array  # noqa: PLC0415 - as above

    samples, rate = soundfile.read(SPEECH, dtype="float32", always_2d=True)
    clip = resample_array(samples.mean(axis=1)[None, :], int(rate), pp.EXPECTED_RATE)[0].astype(numpy.float32)
    kept: numpy.ndarray = clip[: 4 * pp.EXPECTED_RATE]
    return kept


def _words(worker: Any, x: numpy.ndarray) -> list[Any]:  # noqa: ANN401 - a started worker
    [result] = worker.run([fx.item("a", Audio.from_array(x[None, :], pp.EXPECTED_RATE))], fx.PARAMS)
    return list(fx.read({"outputs": result["outputs"]}).segments[0].children)


def _matched(first: list[Any], second: list[Any]) -> list[tuple[Any, Any]]:
    """Return the pairs of words, one of each list, that the longest runs of equal text pair up."""
    found = difflib.SequenceMatcher(a=[w.text for w in first], b=[w.text for w in second], autojunk=False)
    return [(first[b.a + k], second[b.b + k]) for b in found.get_matching_blocks() for k in range(b.size)]


@pytest.mark.env
@pytest.mark.model
def test_words_follow_the_speech_when_silence_is_added_and_the_recordings_edge_words_may_differ(
    real_worker: RealWorkers,
) -> None:
    """A second of silence before, after or both moves each word it hears again by it, within `EDGE_FRAMES`.

    A word is the same word when its text is, in the order of the run; the words of the recording's two ends may differ,
    as the model hears them among noise, and no other.
    """
    worker = real_worker("audio.align", "pasketti-phonetic")
    x = _speech_clip()
    silence = numpy.zeros(pp.EXPECTED_RATE, dtype=numpy.float32)
    original = _words(worker, x)
    assert len(original) >= 6
    for name, shifted, lead in (
        ("lead", numpy.concatenate([silence, x]), pp.EXPECTED_RATE),
        ("trail", numpy.concatenate([x, silence]), 0),
        ("both", numpy.concatenate([silence, x, silence]), pp.EXPECTED_RATE),
    ):
        words = _words(worker, shifted)
        pairs = _matched(original, words)
        assert len(pairs) >= len(original) - 4, (name, [w.text for w in original], [w.text for w in words])
        for was, got in pairs:
            if got.span is None or was.span is None:
                assert original.index(was) in (0, len(original) - 1) or words.index(got) in (0, len(words) - 1), name
                continue
            moved = got.span.start_ns - was.span.start_ns - lead * fx.NS // pp.EXPECTED_RATE
            assert abs(moved) <= EDGE_FRAMES * 20_000_000, (name, was.text, moved)


@pytest.mark.logic
def test_a_word_whose_phones_run_from_the_context_into_the_segment_has_no_span_but_its_inside_phones_keep_theirs() -> (
    None
):
    """`ɛ` before the segment and `n` in it, no delimiter between, is one word cut by the edge; `æ` in it is whole."""
    marks = {45: 0.02, 55: 0.03, 62: 0.01, 70: 0.04, 90: 0.01, 120: 0.03}
    wire = fx.item("a", fx.coded(4.0, marks), fx.segment("x", (50 * 20_000_000, 100 * 20_000_000)))
    [result] = _run([wire], model=Marked())
    [segment] = fx.read(result).segments
    cut, whole = segment.children
    assert (cut.text, cut.span) == ("ɛn", None)
    outside, inside = cut.children
    assert outside.span is None and inside.span is not None
    assert (inside.span.start_ns, inside.span.end_ns) == (1_100_000_000, 1_120_000_000)
    assert whole.text == "æ" and whole.span is not None
    assert (whole.span.start_ns, whole.span.end_ns) == (1_400_000_000, 1_420_000_000)
    assert segment.span is not None and (segment.span.start_ns, segment.span.end_ns) == (1_000_000_000, 2_000_000_000)
    assert [n["segment"] for n in result["notes"] if "segment" in n] == [0]


@pytest.mark.logic
def test_a_phone_the_model_puts_at_the_edge_of_its_window_leaves_its_word_no_span() -> None:
    """A phone at the window's first frame, in the noise before a recording, joins the first word and cuts it."""
    [result] = _run([fx.item("a", fx.burst(3.0, 0.0, 1.0))], model=Edged(joined=True))
    [segment] = fx.read(result).segments
    [word] = segment.children
    assert word.text == "æɛn" and word.span is None
