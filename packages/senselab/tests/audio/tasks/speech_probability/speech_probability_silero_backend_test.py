"""The `silero` backend of `audio.speech_probability`: its track, state, faults and the isolated worker's contract."""

from typing import Any

import numpy
import pytest
from senselab._api.packaged import env_lock
from senselab.audio.tasks.speech_probability import silero as sil
from senselab.audio.tasks.speech_probability import (
    silero_backend,
)
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.signals import Audio, RegularRecording
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_worker.fake import FAULT_KEY
from senselab_worker.faults import ContentFault, ResourceFault

LOCK_RECORDS = packaged_lock_records("senselab")
RATE = 16_000


def _audio(samples: int, rate: int = RATE, channels: int = 1, seed: int = 0) -> Audio:
    x = (0.3 * numpy.random.default_rng(seed).uniform(-1, 1, samples)).astype(numpy.float32)
    return Audio.from_array(numpy.tile(x, (channels, 1)), rate)


def _samples(samples: int) -> numpy.ndarray:
    data = _audio(samples).group.data
    assert data is not None
    return numpy.asarray(data[0], dtype=numpy.float32)


def _item(name: str, audio: Audio) -> dict[str, Any]:
    return {"id": name, "inputs": {"audio": wire_form(audio)}}


def _run(
    items: list[dict[str, Any]],
    faults: dict[str, Any] | None = None,
    model: object | None = None,
    **backend: Any,  # noqa: ANN401
) -> list[dict[str, Any]]:
    state = sil.load({"stub": True, "device": "cpu"}) if model is None else sil.State(model)  # type: ignore[arg-type]
    return sil.handle(state, items, {"backend_params": backend, **({FAULT_KEY: faults} if faults else {})})


def _track(result: dict[str, Any]) -> RegularRecording:
    out = from_wire_form(result["outputs"]["probability"])
    assert isinstance(out, RegularRecording)
    return out


def _values(result: dict[str, Any]) -> numpy.ndarray:
    track = _track(result)
    assert len(track.channels) == 1 and track.group.data is not None
    return numpy.asarray(track.group.data[0])


class Stateful:
    """A stand-in for the outside model: a probability that depends on the chunks seen since its last reset."""

    chunk_samples = 256

    def __init__(self) -> None:
        """Start with no chunk seen."""
        self.resets = 0
        self._seen = 0

    def reset(self) -> None:
        """Forget the chunks seen."""
        self.resets += 1
        self._seen = 0

    def step(self, chunk: numpy.ndarray) -> float:
        """Return a probability from the chunk mean and the chunks seen since the reset."""
        value = 0.5 + 0.1 * float(chunk.mean()) + 0.02 * self._seen
        self._seen += 1
        return float(min(1.0, max(0.0, value)))


@pytest.mark.contract
def test_output_is_one_channel_on_the_input_clock_at_the_model_step() -> None:
    """The output round-trips as a regular recording on the input's clock, at the stub's step rate."""
    audio = _audio(16_000)
    out = _track(_run([_item("a", audio)])[0])
    assert out.anchor.clock_id == audio.anchor.clock_id
    assert out.channels[0].name == sil.CHANNEL_NAME and out.channels[0].units == sil.CHANNEL_UNITS
    assert out.sampling_rate == RATE / sil.StubModel.chunk_samples
    assert out.frames == -(-16_000 // sil.StubModel.chunk_samples)
    assert numpy.isfinite(_values(_run([_item("a", audio)])[0])).all()


@pytest.mark.logic
@pytest.mark.parametrize("samples", [256, 257, 512, 513, 1_000, 1_600])
def test_the_length_is_one_value_per_chunk_with_a_zero_padded_final_chunk(samples: int) -> None:
    """A final chunk shorter than one chunk gives one value, so the length is ceil(samples / chunk)."""
    [result] = _run([_item("a", _audio(samples))], model=Stateful())
    assert _track(result).frames == -(-samples // Stateful.chunk_samples)


@pytest.mark.logic
def test_a_final_chunk_is_zero_padded_not_dropped_or_repeated() -> None:
    """The value of a final short chunk is the one for the chunk padded with zeros."""
    model = Stateful()
    [result] = _run([_item("a", _audio(300))], model=model)
    values = _values(result)
    assert values.shape == (2,)
    expected = sil.probabilities(Stateful(), _samples(300))
    assert numpy.array_equal(values, expected.astype(numpy.float32))


@pytest.mark.logic
def test_the_state_resets_between_recordings_and_batch_mates_do_not_leak() -> None:
    """Each recording is run from its first chunk, so a batch gives what each recording gives alone."""
    first, second = _item("a", _audio(1_000, seed=1)), _item("b", _audio(1_000, seed=2))
    together_model = Stateful()
    together = _run([first, second], model=together_model)
    assert together_model.resets == 2
    for mate, item in zip(together, (first, second), strict=True):
        [alone] = _run([item], model=Stateful())
        assert numpy.array_equal(_values(mate), _values(alone))


@pytest.mark.logic
def test_a_recording_shorter_than_one_chunk_is_absent_with_a_reason() -> None:
    """One sample under one chunk is absent, of cause `too-short`; one chunk gives a value."""
    short, ok = _run(
        [_item("s", _audio(Stateful.chunk_samples - 1)), _item("o", _audio(Stateful.chunk_samples))],
        model=Stateful(),
    )
    assert short["outputs"]["probability"]["format"] == "absent@1.0"
    assert short["outputs"]["probability"]["cause"] == "too-short"
    assert "outputs" in ok


@pytest.mark.logic
@pytest.mark.parametrize(
    ("audio", "text"),
    [(_audio(1_000, channels=2), "mono"), (_audio(1_000, rate=8_000), "16000 Hz")],
    ids=["stereo", "rate"],
)
def test_unsupported_audio_is_a_content_fault(audio: Audio, text: str) -> None:
    """Stereo or a wrong rate fails that item as a typed content fault."""
    [result] = _run([_item("a", audio)])
    assert isinstance(result["error"], ContentFault) and text in str(result["error"])


@pytest.mark.logic
def test_faults_stay_with_their_item() -> None:
    """A content fault and an out of memory leave the third item unchanged, typed, never a gap."""
    items = [_item(i, _audio(2_000 + 100 * n, seed=n)) for n, i in enumerate("abc")]
    clean = _run(items)
    faulted = _run(items, faults={"fail_items": ["a"], "oom_items": ["b"]})
    assert isinstance(faulted[0]["error"], ContentFault) and isinstance(faulted[1]["error"], ResourceFault)
    assert numpy.array_equal(_values(faulted[2]), _values(clean[2]))


@pytest.mark.logic
def test_the_backend_takes_no_params() -> None:
    """A backend param is an error, not ignored: the backend declares none."""
    with pytest.raises(ValueError, match="bogus"):
        _run([_item("a", _audio(1_000))], bogus=1)
    spec = next(b for b in REGISTRY.backends("audio.speech_probability") if b.name == "silero")
    assert not spec.params.model_fields


@pytest.mark.logic
@pytest.mark.parametrize("bad", [numpy.nan, numpy.inf, -0.1, 1.1])
def test_a_model_value_that_is_not_a_probability_is_a_fault_not_a_value(bad: float) -> None:
    """A non-finite or out-of-range probability fails the item."""

    class Bad(Stateful):
        def step(self, chunk: numpy.ndarray) -> float:  # noqa: ARG002
            """Return the bad value for every chunk."""
            return bad

    [result] = _run([_item("a", _audio(1_000))], model=Bad())
    assert isinstance(result["error"], ValueError)


@pytest.mark.logic
def test_load_refuses_an_unpinned_file_an_unknown_key_and_both_stub_and_model() -> None:
    """A model is a file pinned by its sha256; init takes its documented keys."""
    model = {"source": "url", "id": silero_backend.MODEL_ID, "identity": "main"}
    pinned = model | {"identity": "0" * 64}
    inits: tuple[dict[str, Any], ...] = (
        {"model": model, "dtype": "float32"},
        {"stub": True, "bogus": 1},
        {"stub": True, "model": pinned, "dtype": "float32"},
        {},
    )
    for init in inits:
        with pytest.raises(ValueError):
            sil.load(init)
    assert sil.load({"stub": True, "device": "cpu"}).model.chunk_samples == sil.StubModel.chunk_samples


class Session:
    """A stand-in for the ONNX session: it keeps what it is fed and counts its state up by one."""

    def __init__(self) -> None:
        """Start with nothing fed."""
        self.fed: list[dict[str, numpy.ndarray]] = []

    def run(self, _names: object, feeds: dict[str, numpy.ndarray]) -> list[numpy.ndarray]:
        """Keep `feeds` and return a probability and the next state."""
        self.fed.append(feeds)
        return [numpy.array([[0.5]], dtype=numpy.float32), feeds["state"] + 1]


@pytest.mark.logic
def test_each_chunk_is_fed_behind_the_end_of_the_chunk_before_with_the_state_carried() -> None:
    """The feeds are those of silero-vad's `OnnxWrapper`: context and chunk, state, and the rate."""
    model = sil.Onnx.__new__(sil.Onnx)
    session = Session()
    model._session = session  # noqa: SLF001 - the outside session
    samples = _samples(1_100)
    for _ in range(2):
        session.fed.clear()
        assert sil.probabilities(model, samples).shape == (3,)
        padded = numpy.concatenate([numpy.zeros(64, numpy.float32), samples, numpy.zeros(436, numpy.float32)])
        for at, feeds in enumerate(session.fed):
            assert numpy.array_equal(feeds["input"], padded[None, at * 512 : at * 512 + 576])
            assert feeds["state"].shape == (2, 1, 128) and (feeds["state"] == at).all()
            assert feeds["sr"].dtype == numpy.int64 and feeds["sr"] == RATE


@pytest.mark.contract
def test_backend_declares_its_cpu_isolated_env_and_fixed_input() -> None:
    """One isolated backend `silero`, CPU only, over mono 16 kHz, in the env that holds ONNX Runtime."""
    spec = REGISTRY.spec("audio.speech_probability")
    assert dict(spec.inputs) == {"audio": "Audio"} and dict(spec.outputs) == {"probability": "RegularSeries"}
    (backend,) = [b for b in REGISTRY.backends("audio.speech_probability") if b.name == "silero"]
    assert backend.models == (silero_backend.MODEL_ID,) and backend.batch_invariant
    assert backend.audio_channels == 1 and backend.audio_rate == RATE
    assert backend.devices == ("cpu",) and backend.env.kind == "isolated" and backend.env.name == "body-pose"
    assert backend.worker in backend.worker_sources and env_lock(backend).is_file()
    assert backend.load_stub == {"stub": True, "device": "cpu"}


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("audio.speech_probability::", "silero::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a generated case
    """The task and backend satisfy the generated contract, the worker running on its load stub."""
    case()
