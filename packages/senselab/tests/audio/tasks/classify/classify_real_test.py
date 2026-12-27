"""`audio.classify` on the pinned weights: AST's input limit, the default call on a long recording, YAMNet's frames."""

import numpy
import pytest
from senselab._api.packaged import CATALOGUE
from senselab.audio.tasks.classify import transformers as tf
from senselab.audio.tasks.classify import yamnet as ym
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.testing.workers import RealWorkers

RATE = 16_000
NS = 1_000_000_000


def _noise(seconds: float, seed: int = 0) -> numpy.ndarray:
    return (numpy.random.default_rng(seed).standard_normal(round(seconds * RATE)) * 0.1).astype(numpy.float32)


def _item(name: str, samples: numpy.ndarray) -> dict[str, object]:
    return {"id": name, "inputs": {"audio": wire_form(Audio.from_array(samples[None, :], RATE))}}


def _scores(result: dict[str, object]) -> Intervals:
    assert "outputs" in result, result.get("error")
    out = from_wire_form(result["outputs"]["scores"])  # type: ignore[index]
    assert isinstance(out, Intervals)
    return out


@pytest.mark.env
@pytest.mark.model
def test_the_catalogued_input_of_ast_is_where_its_extractor_cuts() -> None:
    """Features of longer input equal those of the first `max_input` samples, and one sample fewer differs."""
    transformers = pytest.importorskip("transformers")
    entry = CATALOGUE.entry(tf.AST_MODEL)
    assert entry.max_input is not None and entry.max_input.sampling_rate == RATE
    limit = entry.max_input.samples
    extractor = transformers.AutoFeatureExtractor.from_pretrained(tf.AST_MODEL, revision=entry.revision)
    long = _noise(limit / RATE + 1)

    def features(samples: numpy.ndarray) -> numpy.ndarray:
        return numpy.asarray(extractor(samples, sampling_rate=RATE, return_tensors="np")["input_values"])

    assert numpy.array_equal(features(long), features(long[:limit]))
    assert numpy.array_equal(features(long[: limit + 1]), features(long[:limit]))
    assert not numpy.array_equal(features(long[: limit - 1]), features(long[:limit]))


@pytest.mark.env
@pytest.mark.model
@pytest.mark.parametrize("model", [tf.AST_MODEL, tf.EMOTION_MODEL])
def test_the_default_call_scores_twelve_seconds_without_a_fault(model: str) -> None:
    """With no params a 12 s recording gets scores: AST in two windows of its input, the emotion model in one."""
    entry = CATALOGUE.entry(model)
    state = tf.load(
        {"model": {"source": "hf", "id": model, "identity": entry.revision}, "device": "cpu", "dtype": "float32"}
    )
    params: dict[str, object] = {"win_length_s": None, "hop_length_s": None, "backend_params": {}}
    out = _scores(tf.handle(state, [_item("a", _noise(12.0))], params)[0])
    assert out.end_ns[-1] == 12 * NS and out.values is not None
    assert len(out.start_ns) == (2 if entry.max_input else 1)
    assert numpy.allclose(out.values.sum(axis=1), 1.0, atol=1e-5)
    if entry.max_input:
        assert out.start_ns.tolist() == [0, 12 * NS - entry.max_input.seconds_ns]


@pytest.mark.env
@pytest.mark.model
def test_yamnet_gives_the_frame_count_the_formula_does_at_each_edge(real_worker: RealWorkers) -> None:
    """On the real model the frames are `frame_count` at the minimum, one patch, a hop past it and lengths between."""
    worker = real_worker("audio.classify", "yamnet")
    task: dict[str, object] = {"win_length_s": None, "hop_length_s": None, "backend_params": {}}
    for samples in (1, 400, 15_359, 15_600, 15_601, 23_280, 23_281, 35_200, 78_741):
        out = _scores(worker.run([_item(f"n{samples}", _noise(samples / RATE))], task)[0])
        assert len(out.start_ns) == ym.frame_count(samples), samples
        assert len(out.value_names) == 521 and out.values is not None
        assert (out.values >= 0).all() and (out.values <= 1).all()
