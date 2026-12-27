"""The `transformers` backend of `audio.classify`: its windows, scores, faults, model loading and declaration."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy
import pytest
import soundfile
from pydantic import ValidationError
from senselab._api.declarations import ClassifyParams
from senselab._api.packaged import CATALOGUE
from senselab.audio.tasks.classify import transformers as tf
from senselab.audio.tasks.classify import (
    transformers_backend,  # noqa: F401 - declares the backend
)
from senselab.transformers_classifier import apply_function, check_head
from senselab_core.kernel.declare import REGISTRY, UnsupportedParams
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.workers import fake_parameters
from senselab_worker.fake import FAULT_KEY
from senselab_worker.faults import ContentFault, ResourceFault

import senselab as sl

LOCK_RECORDS = packaged_lock_records("senselab")
RATE = 16_000
NS = 1_000_000_000
PARAMS: dict[str, Any] = {"win_length_s": None, "hop_length_s": None, "backend_params": {}}


def _ramp(seconds: float, rate: int = RATE, channels: int = 1) -> Audio:
    n = round(seconds * rate)
    x = (numpy.arange(n) / max(n, 1)).astype(numpy.float32)
    return Audio.from_array(numpy.tile(x, (channels, 1)), rate)


def _item(name: str, audio: Audio) -> dict[str, Any]:
    return {"id": name, "inputs": {"audio": wire_form(audio)}}


class Probe:
    """A model whose scores are the size and the sum of the window it is given, so each window's samples show."""

    names = ("size", "total")
    max_samples: int | None = None

    def __init__(self, max_samples: int | None = None) -> None:
        """Hold the longest window the model takes."""
        self.max_samples = max_samples
        self.windows: list[numpy.ndarray] = []

    def logits(self, samples: numpy.ndarray) -> numpy.ndarray:
        """Record the window and return its size and sum."""
        self.windows.append(samples)
        return numpy.array([samples.size, samples.sum(dtype=numpy.float64)], dtype=numpy.float32)


def _run(items: list[dict[str, Any]], model: Any = None, *, faults: dict[str, Any] | None = None, **params: Any) -> Any:  # noqa: ANN401
    state = tf.State(model) if model is not None else tf.load({"stub": True, "device": "cpu"})
    given = {**PARAMS, **params, **({FAULT_KEY: faults} if faults else {})}
    return tf.handle(state, items, given)


def _scores(result: dict[str, Any]) -> Intervals:
    out = from_wire_form(result["outputs"]["scores"])
    assert isinstance(out, Intervals)
    return out


@pytest.mark.contract
def test_output_is_intervals_with_every_labels_score_per_window() -> None:
    """The stub's one window over the whole audio holds a probability for each of its labels, in a column each."""
    out = _scores(_run([_item("a", _ramp(1.0))])[0])
    assert out.start_ns.tolist() == [0] and out.end_ns.tolist() == [NS] and out.label.tolist() == [0]
    assert out.value_names == tf.StubModel.names and out.value_units == ("1",) * len(tf.StubModel.names)
    assert out.values is not None and out.values.shape == (1, len(tf.StubModel.names))
    assert out.time_step_ns == NS // RATE and numpy.isclose(out.values.sum(), 1.0)


@pytest.mark.logic
def test_each_window_is_the_samples_of_its_span() -> None:
    """Windows of 1 s every 0.5 s over 2.2 s are cut at the sample, the last pinned to the end; scores read them."""
    audio = _ramp(2.2)
    samples = audio.read()[0]
    model = Probe()
    out = _scores(_run([_item("a", audio)], model, backend_params={"function_to_apply": "none"}, win_length_s=1.0)[0])
    starts = [0, 8000, 16000, 19200]
    assert out.start_ns.tolist() == [s * NS // RATE for s in starts]
    assert out.end_ns.tolist() == [(s + 16000) * NS // RATE for s in starts]
    assert out.label.tolist() == [0, 1, 2, 3] and out.time_step_ns == NS // RATE
    for window, start in zip(model.windows, starts, strict=True):
        assert numpy.array_equal(window, samples[start : start + 16000])
    assert out.values is not None and out.values[:, 0].tolist() == [16000.0] * 4


@pytest.mark.logic
def test_no_window_length_is_one_window_and_a_short_series_is_one_window_too() -> None:
    """Unwindowed, and shorter than its window, an item is one window over all of it."""
    audio = _ramp(0.7)
    for params in ({}, {"win_length_s": 1.0}):
        given: dict[str, Any] = params
        model = Probe()
        out = _scores(_run([_item("a", audio)], model, **given)[0])
        assert len(model.windows) == 1 and model.windows[0].size == 11200
        assert out.start_ns.tolist() == [0] and out.end_ns.tolist() == [round(0.7 * NS)]


@pytest.mark.logic
def test_an_item_may_carry_the_recording_itself_as_well_as_its_wire_form() -> None:
    """A host backend's item holds the recording or its wire form; the scores and the clock are the same."""
    audio = _ramp(1.5)
    live = _run([{"id": "a", "inputs": {"audio": audio}}], win_length_s=1.0)[0]
    wired = _run([_item("a", audio)], win_length_s=1.0)[0]
    assert numpy.array_equal(_scores(live).values, _scores(wired).values)  # type: ignore[arg-type]
    assert _scores(live).clock_id == _scores(wired).clock_id == audio.anchor.clock_id
    stereo = Audio.from_array(numpy.zeros((2, 16000), dtype=numpy.float32), RATE)
    assert isinstance(_run([{"id": "s", "inputs": {"audio": stereo}}])[0]["error"], ContentFault)


@pytest.mark.logic
def test_the_hop_is_half_the_window_when_not_given_and_the_given_one_otherwise() -> None:
    """`hop_length_s` None steps by half the window; a given hop steps by it."""
    audio = _ramp(3.0)
    half = _scores(_run([_item("a", audio)], Probe(), win_length_s=1.0)[0])
    assert half.start_ns.tolist() == [i * NS // 2 for i in range(5)]
    given = _scores(_run([_item("a", audio)], Probe(), win_length_s=1.0, hop_length_s=1.0)[0])
    assert given.start_ns.tolist() == [0, NS, 2 * NS]


@pytest.mark.logic
def test_a_hop_needs_a_window_and_both_must_be_positive() -> None:
    """The task refuses a hop with no window and a non-positive length."""
    with pytest.raises(ValidationError, match="win_length_s"):
        ClassifyParams(hop_length_s=0.5)
    for bad in ({"win_length_s": 0.0}, {"win_length_s": 1.0, "hop_length_s": -1.0}):
        with pytest.raises(ValidationError):
            ClassifyParams(**bad)
    assert ClassifyParams().win_length_s is None and ClassifyParams().hop_length_s is None


@pytest.mark.logic
def test_a_windows_scores_do_not_depend_on_its_batch_mates_or_its_neighbours() -> None:
    """The stub scores each window alone: an item's scores are the same alone and with others, and per window."""
    short, long = _item("s", _ramp(0.5)), _item("l", _ramp(3.0))
    together = _run([short, long], win_length_s=1.0)
    for result, item in zip(together, (short, long), strict=True):
        assert numpy.array_equal(_scores(result).values, _scores(_run([item], win_length_s=1.0)[0]).values)  # type: ignore[arg-type]
    whole = _scores(together[1]).values
    alone = _scores(_run([_item("w", Audio.from_array(_ramp(3.0).read()[:, :16000], RATE))])[0]).values
    assert whole is not None and alone is not None and numpy.array_equal(whole[0], alone[0])


@pytest.mark.logic
@pytest.mark.parametrize(
    ("audio", "text"), [(_ramp(1.0, channels=2), "mono"), (_ramp(1.0, rate=8000), "16000 Hz")], ids=["stereo", "rate"]
)
def test_unsupported_audio_is_a_content_fault(audio: Audio, text: str) -> None:
    """Stereo or a wrong rate fails that item as a typed content fault."""
    [result] = _run([_item("a", audio)])
    assert isinstance(result["error"], ContentFault) and text in str(result["error"])


@pytest.mark.logic
def test_input_shorter_than_the_minimum_and_a_window_shorter_than_it_are_content_faults() -> None:
    """One sample under 25 ms fails, 25 ms scores; a window under 25 ms fails its item whatever the audio."""
    n = tf.MIN_INPUT_NS * RATE // NS
    assert n == 400 and tf.MIN_INPUT_NS == 25_000_000
    short, ok = _run([_item("s", _ramp((n - 1) / RATE)), _item("o", _ramp(n / RATE))], Probe())
    assert isinstance(short["error"], ContentFault) and "outputs" in ok
    [narrow] = _run([_item("w", _ramp(1.0))], Probe(), win_length_s=0.01)
    assert isinstance(narrow["error"], ContentFault) and "shorter" in str(narrow["error"])


@pytest.mark.logic
def test_without_a_window_a_long_recording_is_scored_in_windows_of_the_models_input() -> None:
    """A model taking `max_samples` gets tiling windows of that length, the last pinned to the end; none is longer."""
    model = Probe(max_samples=164_080)
    out = _scores(_run([_item("a", _ramp(12.0))], model)[0])
    assert [w.size for w in model.windows] == [164_080, 164_080]
    assert out.start_ns.tolist() == [0, 1_745_000_000] and out.end_ns.tolist() == [10_255_000_000, 12_000_000_000]
    short = Probe(max_samples=164_080)
    assert (
        _scores(_run([_item("a", _ramp(5.0))], short)[0]).start_ns.tolist() == [0] and short.windows[0].size == 80_000
    )
    long = Probe(max_samples=164_080)
    tiled = _scores(_run([_item("a", _ramp(25.0))], long)[0])
    assert tiled.start_ns.tolist() == [0, 10_255_000_000, 14_745_000_000] and {w.size for w in long.windows} == {
        164_080
    }
    exact = Probe(max_samples=164_080)
    assert len(_scores(_run([_item("a", _ramp(10.255))], exact)[0]).start_ns) == 1


@pytest.mark.logic
def test_a_window_longer_than_the_models_input_is_refused_not_cut() -> None:
    """The worker refuses an explicit window past `max_samples`, naming the limit; at the limit it scores."""
    over, at = _run([_item("o", _ramp(1.5)), _item("a", _ramp(1.0))], Probe(max_samples=16000), win_length_s=1.0001)
    assert isinstance(over["error"], ContentFault) and "16000" in str(over["error"])
    assert "outputs" in at


@pytest.mark.logic
def test_faults_stay_with_their_item() -> None:
    """A content fault and an out of memory leave the third item unchanged, typed, never a gap."""
    items = [_item(i, _ramp(1.0 + n / 10)) for n, i in enumerate("abc")]
    clean = _run(items)
    faulted = _run(items, faults={"fail_items": ["a"], "oom_items": ["b"]})
    assert isinstance(faulted[0]["error"], ContentFault) and isinstance(faulted[1]["error"], ResourceFault)
    assert numpy.array_equal(_scores(faulted[2]).values, _scores(clean[2]).values)  # type: ignore[arg-type]


@pytest.mark.logic
def test_function_to_apply_chooses_the_score() -> None:
    """Softmax sums to 1, sigmoid is per label, none is the logits; an unknown name is refused."""
    logits = numpy.array([2.0, -1.0, 0.5], dtype=numpy.float32)
    shifted = numpy.exp(logits - logits.max())
    assert numpy.allclose(apply_function(logits, "softmax"), shifted / shifted.sum())
    assert numpy.allclose(apply_function(logits, "sigmoid"), 1 / (1 + numpy.exp(-logits)))
    assert numpy.array_equal(apply_function(logits, "none"), logits)
    assert numpy.isclose(apply_function(numpy.array([1e4, 0.0], dtype=numpy.float32), "softmax").sum(), 1.0)
    with pytest.raises(ValueError, match="function_to_apply"):
        _run([_item("a", _ramp(1.0))], backend_params={"function_to_apply": "relu"})
    out = _scores(_run([_item("a", _ramp(1.0))], Probe(), backend_params={"function_to_apply": "none"})[0])
    assert out.values is not None and out.values[0, 0] == 16000.0


@pytest.mark.logic
def test_unknown_backend_param_is_refused() -> None:
    """A param the backend does not declare is an error, not ignored."""
    with pytest.raises(ValueError, match="bogus"):
        _run([_item("a", _ramp(1.0))], backend_params={"bogus": 1})


@pytest.mark.logic
def test_load_refuses_a_ref_an_unknown_key_and_both_stub_and_model() -> None:
    """A model loads by commit only; init takes its documented keys."""
    model = {"source": "hf", "id": tf.AST_MODEL, "identity": "main"}
    for init in ({"model": model}, {"stub": True, "bogus": 1}, {"stub": True, "model": model}, {}):
        with pytest.raises(ValueError):
            tf.load(init)


@pytest.mark.logic
def test_a_head_the_checkpoint_did_not_fill_is_refused() -> None:
    """A classifier or projector weight missing or of another shape fails the load; encoder keys do not."""
    check_head({"missing_keys": {"wav2vec2.encoder.layers.0.weight"}, "mismatched_keys": set()}, "org/model")
    for info in (
        {"missing_keys": {"classifier.weight"}, "mismatched_keys": set()},
        {"missing_keys": set(), "mismatched_keys": {("projector.bias", (1,), (2,))}},
        {"missing_keys": set(), "mismatched_keys": {"classifier.bias"}},
    ):
        with pytest.raises(ValueError, match="org/model"):
            check_head(info, "org/model")


class FakeClassifierModel:
    """Stands in for `AutoModelForAudioClassification`: records its load, answers `logits`."""

    seen: dict[str, Any] = {}
    parameters = staticmethod(fake_parameters)

    def __init__(self) -> None:
        """Hold a config of three labels, given out of order."""
        self.config = SimpleNamespace(id2label={"1": "calm", "0": "angry", "2": "happy"})
        self.training = True
        self.device: str | None = None

    @classmethod
    def from_pretrained(cls, name: str, **kwargs: Any) -> tuple["FakeClassifierModel", dict[str, Any]]:  # noqa: ANN401
        """Record the load and return a model with clean loading info."""
        cls.seen = {"name": name, **kwargs}
        return cls(), {"missing_keys": set(), "mismatched_keys": set()}

    def to(self, device: str) -> "FakeClassifierModel":
        """Record the device."""
        self.device = device
        return self

    def eval(self) -> "FakeClassifierModel":
        """Leave training mode."""
        self.training = False
        return self


@pytest.mark.logic
def test_the_classifier_loads_float32_at_the_commit_and_names_its_labels_by_id(monkeypatch: pytest.MonkeyPatch) -> None:
    """The model loads by its 40-hex commit as float32 with its loading info checked; labels are in id order."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    seen: dict[str, Any] = {}
    monkeypatch.setattr(transformers, "AutoModelForAudioClassification", FakeClassifierModel)
    monkeypatch.setattr(
        transformers.AutoFeatureExtractor,
        "from_pretrained",
        classmethod(
            lambda cls, name, **kw: seen.update({"extractor": (name, kw)}) or SimpleNamespace(sampling_rate=RATE)
        ),
    )
    commit = "a" * 40
    classifier = tf.Classifier.pinned({"id": "org/m", "identity": commit}, "cpu", "float32")
    assert FakeClassifierModel.seen == {
        "name": "org/m",
        "revision": commit,
        "dtype": torch.float32,
        "output_loading_info": True,
    }
    assert seen["extractor"] == ("org/m", {"revision": commit})
    assert classifier.names == ("angry", "calm", "happy") and classifier.model.training is False
    assert classifier.model.device == "cpu" and classifier.max_samples is None
    assert tf.state_bytes(tf.load({"stub": True})) == 0
    ast = CATALOGUE.entry(tf.AST_MODEL)
    assert tf.Classifier.pinned({"id": tf.AST_MODEL, "identity": ast.revision}, "cpu", "float32").max_samples == 164_080
    emotion = CATALOGUE.entry(tf.EMOTION_MODEL)
    pinned = tf.Classifier.pinned({"id": tf.EMOTION_MODEL, "identity": emotion.revision}, "cpu", "float32")
    assert pinned.max_samples is None


@pytest.mark.logic
def test_an_extractor_at_another_rate_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """A model whose extractor does not take 16 kHz fails its load."""
    with pytest.raises(ValueError, match="8000"):
        tf.Classifier(FakeClassifierModel(), SimpleNamespace(sampling_rate=8000), "cpu")


@pytest.mark.contract
def test_backend_serves_the_ast_and_emotion_models_on_the_host() -> None:
    """One host backend `transformers` over the AST and emotion catalogue models, batch invariant, minimum 25 ms."""
    spec = next(b for b in REGISTRY.backends("audio.classify") if b.name == "transformers")
    assert spec.models == (tf.AST_MODEL, tf.EMOTION_MODEL) and spec.batch_invariant and spec.env.kind == "host"
    assert spec.min_input_ns == tf.MIN_INPUT_NS and spec.worker == tf.WORKER_MODULE and not spec.supports
    for model in spec.models:
        entry = CATALOGUE.entry(model)
        assert entry.tasks == ("audio.classify",) and "transformers" in entry.backends and entry.revision != "main"
        assert len(entry.revision) == 40 and entry.license.commercial_use == "yes"
    assert CATALOGUE.default("audio.classify").id == tf.AST_MODEL


@pytest.mark.contract
def test_licenses_are_the_readme_fields_at_the_pinned_commits() -> None:
    """Neither repo ships a license file, so each record cites its README at the commit it pins, dated."""
    expected = {tf.AST_MODEL: "BSD-3-Clause", tf.EMOTION_MODEL: "Apache-2.0"}
    for model, expression in expected.items():
        entry = CATALOGUE.entry(model)
        assert entry.license.expression == expression and entry.license.verified["how"] == "hf-card"
        assert str(entry.license.verified["date"]) == "2026-12-15" and not entry.license.gated
        assert entry.license.source == f"{model} README.md at {entry.revision}"


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("audio.classify::", "audio.classify/transformers::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract, the worker running on its load stub."""
    case()


@pytest.mark.contract
def test_the_catalogue_declares_ast_input_and_the_task_bounds_its_window_by_it() -> None:
    """AST takes 164 080 samples at 16 kHz; `win_length_s` is the param that bound limits, and says so."""
    limit = CATALOGUE.entry(tf.AST_MODEL).max_input
    assert limit is not None and (limit.samples, limit.sampling_rate) == (164_080, RATE)
    assert CATALOGUE.entry(tf.EMOTION_MODEL).max_input is None
    assert REGISTRY.spec("audio.classify").bounded_by_input == ("win_length_s",)
    assert "10.255" in str(ClassifyParams.model_fields["win_length_s"].description)


@pytest.mark.logic
def test_a_window_above_the_models_input_is_refused_at_plan_time(tmp_path: Path) -> None:
    """`win_length_s` over AST's 10.255 s is refused at plan time, naming the limit; at it, or unlimited, it plans."""
    path = tmp_path / "bids" / "sub-01" / "audio" / "sub-01_task-read_audio.wav"
    path.parent.mkdir(parents=True)
    soundfile.write(path, numpy.zeros(160, dtype=numpy.float32), RATE)
    dataset = sl.Dataset.layout(tmp_path / "bids")
    with pytest.raises(UnsupportedParams, match=r"win_length_s=11.*10\.255"):
        sl.plan(sl.audio.Classify(win_length_s=11.0), dataset)
    sl.plan(sl.audio.Classify(win_length_s=10.255), dataset)
    sl.plan(sl.audio.Classify(), dataset)
    sl.plan(
        sl.audio.Classify(win_length_s=30.0, model=f"{tf.EMOTION_MODEL}@{CATALOGUE.entry(tf.EMOTION_MODEL).revision}"),
        dataset,
    )
