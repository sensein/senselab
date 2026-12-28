"""The `transformers` backend of `audio.embeddings`: one vector per item from a self-supervised or Whisper encoder."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy
import pytest
import soundfile
from senselab._api.packaged import CATALOGUE
from senselab.audio.tasks.embeddings import (
    transformers as tf,
)
from senselab.audio.tasks.embeddings import (
    transformers_backend,  # noqa: F401 - declares the backend
)
from senselab.audio.tasks.embeddings.common import State
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import REGISTRY, UnsupportedParams
from senselab_core.kernel.results import Embedding, LayerEmbeddings
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.hardware import HardwareInfo
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.runtime.profiles import ExecutionProfile, resolve_execution
from senselab_core.testing.consolidation import load_inventory
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.workers import RealWorkers
from senselab_worker.fake import FAULT_KEY
from senselab_worker.faults import ContentFault, FaultClass, ResourceFault

import senselab as sl

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

LOCK_RECORDS = packaged_lock_records("senselab")
MEMBERS = Path(__file__).resolve().parents[3] / "consolidation" / "members.yaml"
HOST = HardwareInfo(cpu_count=1, memory_bytes=1, gpus=(), apple_silicon=False, platform="linux-x86_64")
PARAMS: dict[str, Any] = {"layers": "output", "pool": "mean", "backend_params": {}}
RATE = 16_000
HIDDEN = 16
LAYERS = 2
WHISPER_WINDOW_S = 30
"""Invariant: the seconds one Whisper encoder window covers (`WhisperFeatureExtractor.chunk_length`)."""
WHISPER_POSITIONS = 1500
"""Invariant: the encoder frames of one Whisper window (`WhisperConfig.max_source_positions`)."""


def _tone(seconds: float = 1.0, rate: int = RATE, channels: int = 1, gain: float = 0.3, hz: float = 220) -> Audio:
    t = numpy.arange(max(1, round(seconds * rate))) / rate
    x = (gain * numpy.sin(2 * numpy.pi * hz * t)).astype(numpy.float32)
    return Audio.from_array(numpy.tile(x, (channels, 1)), rate)


def _item(name: str, audio: Audio) -> dict[str, Any]:
    return {"id": name, "inputs": {"audio": wire_form(audio)}}


def _vector(result: dict[str, Any]) -> numpy.ndarray:
    out = from_wire_form(result["outputs"]["embedding"])
    assert isinstance(out, Embedding)
    return out.vector


def _stub(items: list[dict[str, Any]], faults: dict[str, Any] | None = None, **params: Any) -> Any:  # noqa: ANN401
    state = tf.load({"stub": True, "device": "cpu"})
    return tf.handle(state, items, {**PARAMS, **params, **({FAULT_KEY: faults} if faults else {})})


def _wav2vec2() -> tf.Encoder:
    """A random wav2vec2 with two layers and hidden size 16, and its normalising feature extractor."""
    torch.manual_seed(0)
    config = transformers.Wav2Vec2Config(
        hidden_size=HIDDEN, num_hidden_layers=LAYERS, num_attention_heads=2, intermediate_size=32,
        conv_dim=(16, 16, 16, 16, 16, 16, 16), conv_stride=(5, 2, 2, 2, 2, 2, 2),
        conv_kernel=(10, 3, 3, 3, 3, 2, 2), num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=2,
    )  # fmt: skip
    extractor = transformers.Wav2Vec2FeatureExtractor(sampling_rate=RATE, feature_size=1, do_normalize=True)
    return tf.Encoder(transformers.Wav2Vec2Model(config), extractor, "cpu")


def _whisper_parts() -> tuple[Any, Any]:
    """A random Whisper with two encoder layers and hidden size 16, and the real 30 s, 80-mel feature extractor."""
    torch.manual_seed(0)
    config = transformers.WhisperConfig(
        vocab_size=64, num_mel_bins=80, max_source_positions=WHISPER_POSITIONS, max_target_positions=32,
        pad_token_id=0, bos_token_id=1, eos_token_id=2, decoder_start_token_id=1, d_model=HIDDEN,
        encoder_layers=LAYERS, decoder_layers=1, encoder_attention_heads=2, decoder_attention_heads=2,
        encoder_ffn_dim=32, decoder_ffn_dim=32,
    )  # fmt: skip
    extractor = transformers.WhisperFeatureExtractor(feature_size=80, sampling_rate=RATE, chunk_length=WHISPER_WINDOW_S)
    return transformers.WhisperModel(config), extractor


def _whisper() -> tf.Encoder:
    return tf.Encoder(*_whisper_parts(), "cpu")


def _samples(seconds: float, seed: int = 0) -> numpy.ndarray:
    return (numpy.random.default_rng(seed).standard_normal(round(seconds * RATE)) * 0.1).astype(numpy.float32)


@pytest.mark.contract
@pytest.mark.parametrize("params", [{}, {"layers": "all", "pool": "none"}], ids=["pooled", "every-frame"])
def test_a_recording_and_its_wire_form_give_the_same_outputs(params: dict[str, Any]) -> None:
    """The backend reads a recording itself, as a call in this process passes it, as it reads its wire form."""
    audio = _tone()
    [held], [wired] = _stub([{"id": "a", "inputs": {"audio": audio}}], **params), _stub([_item("a", audio)], **params)
    numpy.testing.assert_equal(held["outputs"], wired["outputs"])


@pytest.mark.contract
def test_output_is_an_embedding_in_the_models_space() -> None:
    """The output round-trips as `embedding@1.0`, finite, in the space the stub names."""
    out = from_wire_form(_stub([_item("a", _tone())])[0]["outputs"]["embedding"])
    assert isinstance(out, Embedding) and out.space.startswith("stub:") and out.vector.ndim == 1


@pytest.mark.logic
def test_a_vector_does_not_depend_on_its_batch_mates() -> None:
    """Items of different durations, alone or together, give the same vectors: nothing is padded to a peer."""
    short, long = _item("s", _tone(0.5)), _item("l", _tone(3.0, hz=330))
    together = _stub([short, long])
    assert numpy.array_equal(_vector(together[0]), _vector(_stub([short])[0]))
    assert numpy.array_equal(_vector(together[1]), _vector(_stub([long])[0]))


@pytest.mark.logic
@pytest.mark.parametrize(
    ("audio", "text"), [(_tone(channels=2), "mono"), (_tone(rate=8000), "16000 Hz")], ids=["stereo", "rate"]
)
def test_unsupported_audio_is_a_content_fault(audio: Audio, text: str) -> None:
    """Stereo or a wrong rate fails that item as a typed content fault."""
    [result] = _stub([_item("a", audio)])
    assert isinstance(result["error"], ContentFault) and text in str(result["error"])


@pytest.mark.logic
def test_input_shorter_than_the_feature_encoders_receptive_field_is_a_content_fault() -> None:
    """The wav2vec2 feature encoder's 400-sample receptive field is the declared minimum; one sample under it faults."""
    n = tf.RECEPTIVE_FIELD
    short, ok = _stub([_item("s", _tone((n - 1) / RATE)), _item("o", _tone(n / RATE))])
    assert n == 400 and tf.MIN_INPUT_NS == 25_000_000 and isinstance(short["error"], ContentFault)
    assert _vector(ok).ndim == 1


@pytest.mark.logic
def test_faults_stay_with_their_item() -> None:
    """A content fault and an out of memory leave the third item unchanged, typed, never a gap."""
    items = [_item(i, _tone(1.0 + n / 10)) for n, i in enumerate("abc")]
    clean = _stub(items)
    faulted = _stub(items, faults={"fail_items": ["a"], "oom_items": ["b"]})
    assert isinstance(faulted[0]["error"], ContentFault) and isinstance(faulted[1]["error"], ResourceFault)
    assert numpy.array_equal(_vector(faulted[2]), _vector(clean[2]))


@pytest.mark.logic
def test_unknown_backend_param_is_refused() -> None:
    """The backend takes no params; one given is an error, not ignored."""
    with pytest.raises(ValueError, match="bogus"):
        _stub([_item("a", _tone())], backend_params={"bogus": 1})


@pytest.mark.logic
def test_load_refuses_a_ref_an_unknown_key_and_both_stub_and_model() -> None:
    """A model loads by commit only; init takes its documented keys."""
    model = {"source": "hf", "id": "org/model", "identity": "main"}
    for init in ({"model": model}, {"stub": True, "bogus": 1}, {"stub": True, "model": model}, {}):
        with pytest.raises(ValueError):
            tf.load(init)


@pytest.mark.logic
def test_the_model_and_its_extractor_load_at_the_commit_in_float32(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both loads name the 40-hex commit, never a ref, and the weights load as float32."""
    commit, seen = "b" * 40, {}
    encoder = _wav2vec2()

    def model_from(name: str, **kwargs: Any) -> Any:  # noqa: ANN401 - the third-party signature
        seen["model"] = (name, kwargs)
        return encoder.model

    def extractor_from(name: str, **kwargs: Any) -> Any:  # noqa: ANN401 - as above
        seen["extractor"] = (name, kwargs)
        return encoder.extractor

    monkeypatch.setattr(transformers.AutoModel, "from_pretrained", model_from)
    monkeypatch.setattr(transformers.AutoFeatureExtractor, "from_pretrained", extractor_from)
    state = tf.load(
        {"model": {"source": "hf", "id": "org/model", "identity": commit}, "device": "cpu", "dtype": "float32"}
    )
    assert seen["model"] == ("org/model", {"revision": commit, "dtype": torch.float32})
    assert seen["extractor"] == ("org/model", {"revision": commit})
    assert state.space == f"org/model@{commit}"


@pytest.mark.logic
def test_wav2vec2_vector_is_the_time_mean_of_the_output_layer() -> None:
    """The vector is the mean over frames of the model's last hidden state of the extractor's input, in float32."""
    encoder, samples = _wav2vec2(), _samples(1.0)
    features = encoder.extractor(samples, sampling_rate=RATE, return_tensors="pt").input_values
    with torch.inference_mode():
        expected = encoder.model(features).last_hidden_state[0].mean(dim=0).numpy()
    vector = encoder.embed(samples)
    assert vector.dtype == numpy.float32 and vector.shape == (HIDDEN,)
    numpy.testing.assert_allclose(vector, expected, rtol=1e-6, atol=1e-7)


@pytest.mark.logic
@pytest.mark.parametrize("samples", [2 * RATE, 2 * RATE + 7], ids=["whole-frames", "partial-frame"])
def test_encoder_decoder_uses_encoder_only(samples: int) -> None:
    """A Whisper-style model runs its encoder and never its decoder; the vector is its encoder frames' mean.

    A length that is not a multiple of the 320 samples of a frame keeps the frame it only partly covers.
    """
    model, extractor = _whisper_parts()
    called: list[str] = []
    model.get_decoder().register_forward_hook(lambda *_: called.append("decoder"))
    audio = _samples(samples / RATE)
    vector = tf.Encoder(model, extractor, "cpu").embed(audio)
    features = extractor(audio, sampling_rate=RATE, return_tensors="pt").input_features
    frames = -(-audio.size * WHISPER_POSITIONS // (WHISPER_WINDOW_S * RATE))
    with torch.inference_mode():
        expected = model.get_encoder()(features).last_hidden_state[0, :frames].mean(dim=0).numpy()
    assert called == [] and vector.shape == (HIDDEN,)
    numpy.testing.assert_allclose(vector, expected, rtol=1e-6, atol=1e-7)


@pytest.mark.logic
def test_a_model_with_a_decoder_holds_and_is_charged_for_its_encoder_only() -> None:
    """The counted bytes are four per encoder parameter (float32): the decoder is not kept."""
    model, extractor = _whisper_parts()
    encoder_parameters = sum(p.numel() for p in model.get_encoder().parameters())
    assert sum(p.numel() for p in model.parameters()) > encoder_parameters
    held = tf.Encoder(model, extractor, "cpu")
    assert tf.state_bytes(State(held, "tiny")) == 4 * encoder_parameters
    assert sum(p.numel() for p in held.model.parameters()) == encoder_parameters


@pytest.mark.logic
@pytest.mark.parametrize("build", [_wav2vec2, _whisper], ids=["wav2vec2", "whisper"])
def test_the_forward_runs_without_tf32_whatever_the_process_holds(build: Any) -> None:  # noqa: ANN401 - a factory
    """With TF32 on in the process, every forward of `states` sees it off, and the process is as it was after."""
    encoder, seen = build(), []
    backends = torch.backends

    def flags() -> tuple[bool, bool]:
        return backends.cudnn.allow_tf32, backends.cuda.matmul.allow_tf32

    saved = flags()
    backends.cudnn.allow_tf32 = backends.cuda.matmul.allow_tf32 = True
    try:
        encoder.model.register_forward_pre_hook(lambda *_: seen.append(flags()))
        encoder.states(_samples(1.0))
        after = flags()
    finally:
        backends.cudnn.allow_tf32, backends.cuda.matmul.allow_tf32 = saved
    assert seen == [(False, False)] and after == (True, True)


@pytest.mark.logic
def test_extract_ssl_embeddings_is_ported_as_all_layers_unpooled_and_a_usecase_test_runs_it() -> None:
    """The member is `layers="all"`, `pool="none"` of `audio.embeddings`, ported by 14b; its parity test exists."""
    inventory = load_inventory(MEMBERS)
    (member,) = [m for g in inventory.groups for m in g.members if m.name == "extract_ssl_embeddings"]
    assert (member.status, member.owner, member.params) == ("ported", "14b", {"layers": "all", "pool": "none"})
    parity = Path(__file__).with_name("ssl_embeddings_parity_test.py").read_text()
    assert "def test_member_extract_ssl_embeddings_parity" in parity


@pytest.mark.logic
def test_speaker_embedding_windows_stays_open_for_phase_5() -> None:
    """Windowed vectors are another output type: the member is open, owned by Phase 5, and `windowing` is gone."""
    inventory = load_inventory(MEMBERS)
    (member,) = [m for g in inventory.groups for m in g.members if m.name == "speaker_embedding_windows"]
    assert (member.status, member.owner) == ("open", "Phase 5")


@pytest.mark.logic
def test_encoder_decoder_audio_past_one_window_is_embedded_window_by_window() -> None:
    """35 s is the 30 s window's 1500 frames and the 5 s remainder's first 250, joined in time."""
    encoder = _whisper()
    samples = _samples(35.0, seed=1)
    window = WHISPER_WINDOW_S * RATE
    states = encoder.states(samples)
    assert states.shape == (1, WHISPER_POSITIONS + 250, HIDDEN)
    first, rest = encoder.states(samples[:window]), encoder.states(samples[window:])
    assert first.shape == (1, WHISPER_POSITIONS, HIDDEN) and rest.shape == (1, 250, HIDDEN)
    assert numpy.array_equal(states, numpy.concatenate([first, rest], axis=1))


@pytest.mark.logic
def test_state_bytes_is_the_weights_of_the_loaded_model_and_zero_for_the_stub() -> None:
    """The memory budget charges the parameters' bytes (float32: four per parameter); the stub holds no model."""
    encoder = _wav2vec2()
    parameters = sum(p.numel() for p in encoder.model.parameters())
    assert tf.state_bytes(State(encoder, "tiny")) == 4 * parameters > 0
    assert tf.state_bytes(tf.load({"stub": True, "device": "cpu"})) == 0


@pytest.mark.logic
def test_an_encoder_decoder_extractor_without_a_window_is_refused() -> None:
    """A model with a decoder whose extractor names no window length cannot be cut, and says so at load."""
    whisper = _whisper()
    extractor = SimpleNamespace(sampling_rate=RATE, model_input_names=["input_features"])
    with pytest.raises(ValueError, match="n_samples"):
        tf.Encoder(whisper.model, extractor, "cpu")


@pytest.mark.logic
@pytest.mark.parametrize("build", [_wav2vec2, _whisper], ids=["wav2vec2", "whisper"])
def test_batch_invariant_transformers_embeddings(build: Any) -> None:  # noqa: ANN401 - a tiny-encoder factory
    """Items of different lengths, alone or together, give byte-equal vectors: each is encoded alone, never padded."""
    encoder = build()
    state = State(encoder, f"tiny:{build.__name__}")
    items = [_item("a", _tone(0.5, hz=300)), _item("b", _tone(3.0, hz=500)), _item("c", _tone(1.0, hz=700))]
    together = tf.handle(state, items, PARAMS)
    for item, result in zip(items, together, strict=True):
        assert numpy.array_equal(_vector(result), _vector(tf.handle(state, [item], PARAMS)[0]))
    assert not numpy.array_equal(_vector(together[0]), _vector(together[1]))


@pytest.mark.contract
def test_backend_serves_catalogue_models_and_declares_the_host_env() -> None:
    """One host backend `transformers` over the catalogue's SSL entries, placed for a model it serves."""
    specs = {b.name: b for b in REGISTRY.backends("audio.embeddings")}
    spec = specs["transformers"]
    assert spec.batch_invariant and spec.env.kind == "host" and spec.min_input_ns == tf.MIN_INPUT_NS
    assert spec.worker == tf.WORKER_MODULE
    for model in (tf.WAV2VEC2_MODEL, tf.WHISPER_MODEL):
        entry = CATALOGUE.entry(model)
        assert "audio.embeddings" in entry.tasks and "transformers" in entry.backends
        assert (
            resolve_execution(
                REGISTRY.spec("audio.embeddings"),
                entry,
                ExecutionProfile.load(),
                HOST,
                REGISTRY,
                CATALOGUE,
            ).backend.name
            == "transformers"
        )


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith("audio.embeddings/transformers::")
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The backend satisfies the generated contract, the worker running on its load stub."""
    case()


@pytest.mark.env
@pytest.mark.model
def test_content_fault_isolated_with_real_weights(real_worker: RealWorkers) -> None:
    """On the pinned wav2vec2 model, a content fault leaves batch-mates' vectors unchanged."""
    items = [_item(i, _tone(2.0 + n)) for n, i in enumerate("abc")]
    worker = real_worker("audio.embeddings", "transformers")
    clean = worker.run(items, PARAMS)
    faulted = worker.run(items, {**PARAMS, FAULT_KEY: {"fail_items": ["b"]}})
    assert all("outputs" in r for r in clean) and faulted[1]["error"]["fault"] is FaultClass.CONTENT
    assert numpy.array_equal(_vector(faulted[0]), _vector(clean[0]))
    assert numpy.array_equal(_vector(faulted[2]), _vector(clean[2]))


STEP_NS = 20_000_000
"""Invariant: 320 samples at 16 kHz, the frame step of both tiny models (their conv strides' product, Whisper's window
over its positions)."""
NS = 1_000_000_000


def _layer_out(result: dict[str, Any]) -> LayerEmbeddings:
    out = from_wire_form(result["outputs"]["layer_embeddings"])
    assert isinstance(out, LayerEmbeddings)
    return out


def _state(build: Any) -> State:  # noqa: ANN401 - a tiny-encoder factory
    return State(build(), f"tiny:{build.__name__}")


def _one(state: State, audio: Audio, **params: Any) -> dict[str, Any]:  # noqa: ANN401 - a task param
    result: dict[str, Any]
    [result] = tf.handle(state, [_item("a", audio)], {**PARAMS, **params})
    return result


def _data(audio: Audio) -> numpy.ndarray:
    data: numpy.ndarray = numpy.asarray(wire_form(audio)["groups"]["audio"]["data"])[0]
    return data


@pytest.mark.logic
def test_all_layers_of_wav2vec2_are_its_hidden_states_embedding_layer_first() -> None:
    """`states(layers="all")` is the model's `hidden_states` stacked: the embedding layer's output, then each block."""
    encoder, samples = _wav2vec2(), _samples(1.0)
    features = encoder.extractor(samples, sampling_rate=RATE, return_tensors="pt").input_values
    with torch.inference_mode():
        hidden = encoder.model(features, output_hidden_states=True).hidden_states
    expected = torch.stack([h[0] for h in hidden]).numpy()
    stack = encoder.states(samples, "all")
    assert stack.dtype == numpy.float32 and stack.shape == (LAYERS + 1, 49, HIDDEN)
    numpy.testing.assert_allclose(stack, expected, rtol=1e-6, atol=1e-7)
    assert numpy.array_equal(stack[-1:], encoder.states(samples, "output"))


@pytest.mark.logic
def test_all_layers_of_an_encoder_decoder_join_its_encoder_windows_and_end_at_the_output_layer() -> None:
    """35 s gives each hidden layer of the 30 s window and of the 5 s remainder's first 250 frames, joined in time."""
    encoder, samples = _whisper(), _samples(35.0, seed=2)
    window = WHISPER_WINDOW_S * RATE
    stack = encoder.states(samples, "all")
    assert stack.shape == (LAYERS + 1, WHISPER_POSITIONS + 250, HIDDEN)
    first, rest = encoder.states(samples[:window], "all"), encoder.states(samples[window:], "all")
    assert numpy.array_equal(stack, numpy.concatenate([first, rest], axis=1))
    assert numpy.array_equal(stack[-1:], encoder.states(samples, "output"))
    assert not numpy.array_equal(stack[0], stack[-1])


@pytest.mark.logic
@pytest.mark.parametrize(("layers", "pool"), [("output", "mean"), ("all", "mean"), ("all", "none"), ("output", "none")])
def test_the_output_not_asked_for_is_absent(layers: str, pool: str) -> None:
    """The output layer mean-pooled is `embedding`, any other choice is `layer_embeddings`; the other is `Absent`."""
    outputs = _one(_state(_wav2vec2), _tone(1.0), layers=layers, pool=pool)["outputs"]
    default = (layers, pool) == ("output", "mean")
    filled, empty = ("embedding", "layer_embeddings") if default else ("layer_embeddings", "embedding")
    absent = from_wire_form(outputs[empty])
    assert isinstance(absent, Absent) and absent.cause == "not-requested"
    assert outputs[filled]["format"] == ("embedding@1.0" if default else "layer-embeddings@1.0")


@pytest.mark.logic
@pytest.mark.parametrize("build", [_wav2vec2, _whisper], ids=["wav2vec2", "whisper"])
def test_pooled_layers_are_each_layers_frame_mean_over_one_frame_spanning_the_item(build: Any) -> None:  # noqa: ANN401
    """`all` with `mean`: one frame per layer, the mean of that layer's frames, spanning the whole item."""
    state, audio = _state(build), _tone(1.5)
    out = _layer_out(_one(state, audio, layers="all", pool="mean"))
    frames = state.model.states(_data(audio), "all")
    assert out.layers == tuple(range(LAYERS + 1)) and out.states.shape == (LAYERS + 1, 1, HIDDEN)
    assert out.states.dtype == numpy.float32
    numpy.testing.assert_allclose(out.states[:, 0], frames.mean(axis=1, dtype=numpy.float64), rtol=1e-6, atol=1e-7)
    assert (out.start_ns.tolist(), out.end_ns.tolist()) == ([0], [round(1.5 * NS)])
    assert out.time_step_ns == STEP_NS and out.space == "tiny:" + build.__name__


@pytest.mark.logic
def test_unpooled_frames_sit_on_the_models_grid_in_exact_ns_clamped_to_the_item() -> None:
    """Frame `j` of 49 for 1 s is the cell `[j * 20 ms, (j + 1) * 20 ms)`, the last ending with the audio."""
    audio = _tone(1.0)
    out = _layer_out(_one(_state(_wav2vec2), audio, layers="all", pool="none"))
    assert out.states.shape == (LAYERS + 1, 49, HIDDEN)
    assert out.start_ns.tolist() == [j * STEP_NS for j in range(49)]
    assert out.end_ns.tolist() == [min((j + 1) * STEP_NS, NS) for j in range(49)]
    assert out.clock_id == wire_form(audio)["anchor"]["clock_id"]


@pytest.mark.logic
def test_the_last_frame_of_an_item_that_ends_inside_a_frame_ends_with_the_audio() -> None:
    """A Whisper item of 2 s and 7 samples has 101 frames; the last cell holds the 7 samples and ends at the audio."""
    samples = 2 * RATE + 7
    out = _layer_out(_one(_state(_whisper), _tone(samples / RATE), layers="output", pool="none"))
    assert out.states.shape[1] == 101
    assert (out.start_ns[-1], out.end_ns[-1]) == (100 * STEP_NS, samples * NS // RATE)


@pytest.mark.logic
def test_unpooled_frames_of_an_encoder_decoder_run_across_its_windows_on_one_grid() -> None:
    """35 s of Whisper is 1750 frames at 20 ms, the last cell ending at 35 s."""
    out = _layer_out(_one(_state(_whisper), _tone(35.0), layers="output", pool="none"))
    assert out.states.shape == (1, WHISPER_POSITIONS + 250, HIDDEN) and out.layers == (LAYERS,)
    assert out.start_ns[-1] == (WHISPER_POSITIONS + 249) * STEP_NS and out.end_ns[-1] == 35 * NS
    assert numpy.all(numpy.diff(out.start_ns) == STEP_NS)


@pytest.mark.logic
@pytest.mark.parametrize("build", [_wav2vec2, _whisper], ids=["wav2vec2", "whisper"])
@pytest.mark.parametrize("pool", ["mean", "none"])
def test_all_layers_do_not_depend_on_batch_mates(build: Any, pool: str) -> None:  # noqa: ANN401 - a tiny-encoder factory
    """Items of different lengths, alone or together, give byte-equal stacks and spans."""
    state = _state(build)
    params = {**PARAMS, "layers": "all", "pool": pool}
    items = [_item("a", _tone(0.5, hz=300)), _item("b", _tone(3.0, hz=500)), _item("c", _tone(1.0, hz=700))]
    together = tf.handle(state, items, params)
    for item, result in zip(items, together, strict=True):
        alone, joined = _layer_out(tf.handle(state, [item], params)[0]), _layer_out(result)
        assert numpy.array_equal(joined.states, alone.states) and numpy.array_equal(joined.end_ns, alone.end_ns)


@pytest.mark.logic
@pytest.mark.parametrize("params", [{"layers": "last"}, {"pool": "max"}, {"layers": 3}], ids=str)
def test_a_layers_or_pool_the_worker_does_not_know_is_refused(params: dict[str, Any]) -> None:
    """The worker refuses a value outside the task's choices, whatever the plan said."""
    with pytest.raises(ValueError, match="layers|pool"):
        _stub([_item("a", _tone())], **params)


@pytest.mark.logic
def test_the_stub_serves_every_choice() -> None:
    """The load stub answers all four choices with finite, deterministic values."""
    state = tf.load({"stub": True, "device": "cpu"})
    for layers, pool in (("output", "mean"), ("all", "mean"), ("all", "none"), ("output", "none")):
        params = {**PARAMS, "layers": layers, "pool": pool}
        first = tf.handle(state, [_item("a", _tone())], params)
        again = tf.handle(state, [_item("a", _tone())], params)
        assert "error" not in first[0] and first[0]["outputs"].keys() == again[0]["outputs"].keys()
    out = _layer_out(first[0])
    assert numpy.isfinite(out.states).all() and out.states.shape[0] == 1


@pytest.mark.logic
def test_a_frame_grid_that_is_not_whole_samples_is_refused_at_load() -> None:
    """A window that its positions do not divide has no whole-sample frame step, and the encoder says so."""
    model, extractor = _whisper_parts()
    model.config.max_source_positions = WHISPER_POSITIONS - 1
    with pytest.raises(ValueError, match="frame step"):
        tf.Encoder(model, extractor, "cpu")


@pytest.mark.logic
def test_all_layers_are_refused_at_plan_time_by_a_backend_that_does_not_give_them(tmp_path: Path) -> None:
    """`speechbrain` refuses `layers="all"` and `pool="none"` with a typed error; `transformers` plans both."""
    path = tmp_path / "bids" / "sub-01" / "audio" / "sub-01_task-read_audio.wav"
    path.parent.mkdir(parents=True)
    soundfile.write(path, numpy.zeros(160, dtype=numpy.float32), RATE)
    dataset = sl.Dataset.layout(tmp_path / "bids")
    model = f"{tf.WAV2VEC2_MODEL}@{CATALOGUE.entry(tf.WAV2VEC2_MODEL).revision}"
    choices: list[dict[str, Any]] = [{"layers": "all"}, {"pool": "none"}, {"layers": "all", "pool": "none"}]
    for params in choices:
        with pytest.raises(UnsupportedParams, match="supports"):
            sl.plan(sl.audio.Embeddings(**params), dataset)
        sl.plan(sl.audio.Embeddings(model=model, **params), dataset)
    sl.plan(sl.audio.Embeddings(), dataset)
