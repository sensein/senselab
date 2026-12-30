"""`audio.vocal_affect`: its windows and spans, rows without sound, network, weights loading and declaration."""

from pathlib import Path
from typing import Any

import numpy
import pytest
from pydantic import ValidationError
from senselab._api.packaged import CATALOGUE
from senselab.audio.tasks.vocal_affect import (
    transformers as va,
)
from senselab.audio.tasks.vocal_affect import (
    transformers_backend,  # noqa: F401 - declares the backend
)
from senselab.audio.tasks.vocal_affect.api import VocalAffectParams
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_worker.faults import ContentFault

RATE = 16_000
NS = 1_000_000_000
PARAMS: dict[str, Any] = {"win_length_s": None, "hop_length_s": None, "backend_params": {}}


def _noise(seconds: float) -> Audio:
    x = numpy.random.default_rng(0).standard_normal(round(seconds * RATE)).astype(numpy.float32) * 0.1
    return Audio.from_array(x[None], RATE)


class Probe:
    """A model whose numbers are the size of its window, in the order the checkpoint names them."""

    names = ("arousal", "dominance", "valence")
    max_samples: int | None = 2 * RATE

    def __init__(self) -> None:
        """Start with no window seen."""
        self.windows: list[numpy.ndarray] = []

    def predict(self, samples: numpy.ndarray) -> numpy.ndarray:
        """Record the window and return its size plus 1, 2 and 3."""
        self.windows.append(samples)
        return numpy.array([samples.size + 1, samples.size + 2, samples.size + 3], dtype=numpy.float32)


def _spans(audio: Audio, rows: list[tuple[float, float, str]]) -> Intervals:
    return Intervals(
        start_ns=numpy.array([round(a * NS) for a, _, _ in rows], dtype=numpy.int64),
        end_ns=numpy.array([round(b * NS) for _, b, _ in rows], dtype=numpy.int64),
        label=numpy.array([c for _, _, c in rows], dtype=str),
        clock_id=audio.anchor.clock_id,
        time_step_ns=NS // RATE,
    )


def _run(audio: Audio, model: Any = None, spans: Intervals | None = None, **params: Any) -> dict[str, Any]:  # noqa: ANN401
    state = va.State(model) if model is not None else va.load({"stub": True, "device": "cpu"})
    inputs: dict[str, Any] = {"audio": wire_form(audio)}
    if spans is not None:
        inputs["spans"] = wire_form(spans)
    return va.handle(state, [{"id": "a", "inputs": inputs}], {**PARAMS, **params})[0]


def _affect(result: dict[str, Any]) -> Intervals:
    out = from_wire_form(result["outputs"]["affect"])
    assert isinstance(out, Intervals)
    return out


def _values(result: dict[str, Any]) -> numpy.ndarray:
    values = _affect(result).values
    assert values is not None
    return values


@pytest.mark.contract
def test_one_row_per_window_with_valence_arousal_and_dominance_by_name() -> None:
    """Without spans, windows of the model's longest input tile the audio; columns are ordered by name."""
    model = Probe()
    result = _run(_noise(5.0), model)
    out = _affect(result)
    assert out.value_names == ("valence", "arousal", "dominance") and out.value_units == ("1",) * 3
    assert out.start_ns.tolist() == [0, 2 * NS, 3 * NS] and out.end_ns.tolist() == [2 * NS, 4 * NS, 5 * NS]
    assert out.label.tolist() == [0, 1, 2]
    size = 2 * RATE
    assert _values(result)[0].tolist() == [size + 3, size + 1, size + 2]


@pytest.mark.logic
def test_windows_stay_inside_their_span_and_carry_its_label() -> None:
    """Each span is windowed alone; its rows have its label and times on the recording's clock."""
    audio, model = _noise(10.0), Probe()
    out = _affect(_run(audio, model, _spans(audio, [(1.0, 4.0, "A"), (6.0, 7.0, "B")]), win_length_s=2.0))
    assert out.start_ns.tolist() == [NS, 2 * NS, 6 * NS] and out.end_ns.tolist() == [3 * NS, 4 * NS, 7 * NS]
    assert out.label.tolist() == ["A", "A", "B"]
    assert numpy.array_equal(model.windows[-1], audio.read()[0][6 * RATE : 7 * RATE])


@pytest.mark.logic
def test_a_window_without_sound_is_a_row_of_missing_values_and_the_model_does_not_see_it() -> None:
    """All samples equal, or fewer than one frame of the model: NaN."""
    x = numpy.random.default_rng(0).standard_normal(3 * RATE).astype(numpy.float32)
    x[:RATE] = 0.0
    audio, model = Audio.from_array(x[None], RATE), Probe()
    spans = _spans(audio, [(0.0, 1.0, "silent"), (2.0, 2.01, "short"), (2.0, 2.0, "empty"), (1.0, 3.0, "ok")])
    result = _run(audio, model, spans)
    assert _affect(result).label.tolist() == ["silent", "short", "empty", "ok"]
    assert numpy.isnan(_values(result)).all(axis=1).tolist() == [True, True, True, False] and len(model.windows) == 1


@pytest.mark.logic
def test_no_spans_at_all_is_no_rows() -> None:
    """An empty `spans`, as from a recording where nobody speaks, gives an empty table."""
    audio = _noise(2.0)
    result = _run(audio, Probe(), _spans(audio, []))
    assert _affect(result).start_ns.size == 0 and _values(result).shape == (0, 3)


@pytest.mark.logic
def test_a_span_outside_the_audio_or_a_window_past_the_models_input_is_a_content_fault() -> None:
    """The item fails and says why; nothing is clamped."""
    audio = _noise(5.0)
    for bad in ((-1.0, 1.0, "a"), (4.0, 6.0, "a")):
        assert isinstance(_run(audio, Probe(), _spans(audio, [bad]))["error"], ContentFault)
    assert isinstance(_run(audio, Probe(), win_length_s=3.0)["error"], ContentFault)


@pytest.mark.logic
def test_the_stub_gives_finite_values_that_depend_on_the_audio_alone() -> None:
    """A window's values do not depend on the other spans of the call."""
    audio = _noise(5.0)
    alone = _values(_run(audio, spans=_spans(audio, [(1.0, 2.0, "a")])))
    together = _values(_run(audio, spans=_spans(audio, [(0.0, 5.0, "b"), (1.0, 2.0, "a")])))
    assert numpy.isfinite(alone).all() and numpy.array_equal(alone[0], together[-1])


@pytest.mark.logic
def test_a_hop_needs_a_window() -> None:
    """The params refuse a hop with no window length."""
    with pytest.raises(ValidationError, match="win_length_s"):
        VocalAffectParams(hop_length_s=1.0)


@pytest.mark.contract
def test_the_spans_are_optional_on_the_audios_clock_and_no_file_of_the_repository_is_run() -> None:
    """The declaration agrees on clocks, and the catalogue leaves out the repository's code and pickle."""
    (spec,) = (t for t in REGISTRY.tasks() if t.name == "audio.vocal_affect")
    assert list(spec.inputs) == ["audio", "spans"]
    (entry,) = (e for e in CATALOGUE.entries if e.id == va.MODEL_ID)
    assert set(entry.unused) >= {"pipeline_utils.py", "pytorch_model.bin"}
    assert entry.default_for == ("audio.vocal_affect",)


def _tiny() -> dict[str, Any]:
    return {
        "hidden_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_classes": 3,
        "classifier_hidden_layers": 1,
    }


@pytest.mark.logic
def test_the_network_loads_only_weights_that_are_exactly_its_own(tmp_path: Path) -> None:
    """A missing or an unexpected key is refused; the right file gives the same numbers as its source."""
    torch = pytest.importorskip("torch")
    save_file = pytest.importorskip("safetensors.torch").save_file
    from senselab.audio.tasks.vocal_affect import network

    architecture = {
        **network.WAVLM_LARGE,
        "intermediate_size": 64,
        "num_conv_pos_embeddings": 8,
        "num_conv_pos_embedding_groups": 4,
        "conv_dim": (8,) * 7,
    }
    torch.manual_seed(0)
    source = network.Regressor(_tiny(), architecture).eval()
    weights = {k: v.clone() for k, v in source.state_dict().items()}
    path = tmp_path / "model.safetensors"
    save_file(weights, path)
    loaded = network.load_weights(network.Regressor(_tiny(), architecture), path).eval()
    x = torch.randn(1, RATE)
    with torch.inference_mode():
        assert torch.equal(loaded(x), source(x)) and loaded(x).shape == (1, 3)
    for name, changed in (
        ("missing", {k: v for k, v in weights.items() if k != "pool_model.attention"}),
        ("unexpected", {**weights, "extra": torch.zeros(1)}),
    ):
        save_file(changed, tmp_path / name)
        with pytest.raises(RuntimeError, match=name.capitalize()):
            network.load_weights(network.Regressor(_tiny(), architecture), tmp_path / name)


@pytest.mark.logic
def test_the_model_is_given_the_window_normalized_by_the_checkpoints_mean_and_std() -> None:
    """`(samples - mean) / (std + 1e-6)`, as the model card says."""
    torch = pytest.importorskip("torch")
    seen: list[Any] = []

    class Net:
        def __call__(self, x: Any) -> Any:  # noqa: ANN401
            seen.append(x)
            return torch.zeros(1, 3)

        def to(self, device: str) -> "Net":
            return self

        def eval(self) -> "Net":
            return self

    config = {
        "sampling_rate": RATE,
        "mean": 1.0,
        "std": 2.0,
        "id2label": {"0": "arousal", "1": "dominance", "2": "valence"},
    }
    model = va.Checkpoint(Net(), config, "cpu", max_samples=None)
    model.predict(numpy.array([3.0, 5.0], dtype=numpy.float32))
    assert model.names == ("arousal", "dominance", "valence")
    numpy.testing.assert_allclose(seen[0].numpy(), [[2.0 / 2.000001, 4.0 / 2.000001]], rtol=1e-6)


@pytest.mark.logic
def test_a_window_shorter_than_min_length_is_missing_and_the_setting_moves_the_limit() -> None:
    """The default gives no value under 1 s; a lower `min_length_s` does, and no window may be shorter than it."""
    audio = _noise(3.0)
    spans = _spans(audio, [(0.0, 0.99, "under"), (1.0, 2.0, "at")])
    assert numpy.isnan(_values(_run(audio, Probe(), spans))).all(axis=1).tolist() == [True, False]
    assert numpy.isfinite(_values(_run(audio, Probe(), spans, min_length_s=0.5))).all()
    assert VocalAffectParams().min_length_s == 1.0
    with pytest.raises(ValidationError, match="min_length_s"):
        VocalAffectParams(win_length_s=0.5)
