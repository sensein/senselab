"""`text.classify` and `text.valence` on their real models, against 1.x and on texts whose reading is plain."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy
import pytest
from senselab._api.packaged import CATALOGUE
from senselab.text.tasks.classify import transformers as tf
from senselab.text.tasks.valence import ValenceParams, valence_of
from senselab_core.kernel.results import TextSpans
from senselab_core.kernel.signals import PlainText
from senselab_core.kernel.wire import from_wire_form
from senselab_core.runtime.compare import RunConfigFile, Threshold
from senselab_core.runtime.fetch import DataManifest, default_cache_root, fetch
from senselab_core.testing.golden import reference_python, run_golden

ROOT = Path(__file__).resolve().parents[6]
LIBRISPEECH = ROOT / "benchmarks" / "manifests" / "librispeech-test-clean.yaml"
GENERATOR = ROOT / "benchmarks" / "text_classify_golden_1x.py"
CHAPTERS = 3
"""How many LibriSpeech chapters each parity run compares."""
ONE_X_PYTHON = "TEXT_CLASSIFY_1X_PYTHON"
"""The variable naming the interpreter of the synced 1.x checkout of `REFERENCE_1X`."""
MODULE_1X = "senselab.text.tasks.sentiment_analysis"
"""The 1.x module a reference interpreter imports and a 2.x one lacks."""
REFERENCE_1X = "156acfc2a3befcca4d38fb44d240e61bd89c0ca5"
"""The alpha commit the parity runs against."""
MODELS = {"sentiment": tf.SENTIMENT_MODEL, "emotion": tf.EMOTION_MODEL}
LABELS = {
    "sentiment": ["negative", "neutral", "positive"],
    "emotion": ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"],
}


def _device_params() -> list[str]:
    torch = pytest.importorskip("torch")
    return ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]


def _state(kind: str, device: str = "cpu") -> tf.State:
    entry = CATALOGUE.entry(MODELS[kind])
    return tf.load(
        {"model": {"source": "hf", "id": entry.id, "identity": entry.revision}, "device": device, "dtype": "float32"}
    )


def _run(state: tf.State, texts: Sequence[str], params: Mapping[str, Any]) -> list[tuple[TextSpans, TextSpans]]:
    items = [{"id": str(i), "inputs": {"text": PlainText(content=text).model_dump()}} for i, text in enumerate(texts)]
    found = []
    for result in tf.handle(state, items, dict(params)):
        assert "outputs" in result, result.get("error")
        scores, windows = (from_wire_form(result["outputs"][port]) for port in ("scores", "windows"))
        assert isinstance(scores, TextSpans) and isinstance(windows, TextSpans)
        found.append((scores, windows))
    return found


def _by_label(rows: TextSpans) -> dict[str, float]:
    assert rows.score is not None
    return dict(zip(rows.label.tolist(), rows.score.tolist(), strict=True))


def compare(golden: Mapping[str, Any], scores: TextSpans, windows: TextSpans, bound: Threshold) -> None:
    """Check the outputs for one text against its 1.x result: labels, scores, windows, truncation and valence.

    Raises:
        AssertionError: on another label order or window count, a cut 1.x did not make, or a score outside `bound`.
    """
    got = _by_label(scores)
    assert list(got) == list(golden["scores"])
    for label, score in golden["scores"].items():
        assert numpy.isclose(got[label], score, rtol=bound.rtol, atol=bound.atol), (label, got[label], score)
    assert len(windows.start) == golden["n_windows"] * len(got)
    assert (int(scores.end[0]) < scores.length) == golden["truncated"]
    if golden.get("valence") is not None:
        [valence] = _by_label(valence_of(scores, ValenceParams())).values()
        assert numpy.isclose(valence, golden["valence"], rtol=bound.rtol, atol=2 * bound.atol)


@pytest.mark.usecase
@pytest.mark.model
@pytest.mark.parametrize("device", _device_params())
@pytest.mark.parametrize("kind", ["sentiment", "emotion"])
def test_scores_equal_1x_on_short_and_long_texts(kind: str, device: str, tmp_path: Path) -> None:
    """Over an utterance and a chapter, whole and truncated, 2.x gives 1.x's scores, window count, cut and valence."""
    python = reference_python(ONE_X_PYTHON, REFERENCE_1X, MODULE_1X)
    archive = fetch(DataManifest.load(LIBRISPEECH), cache_root=default_cache_root())["test-clean.tar.gz"]
    entry = CATALOGUE.entry(MODELS[kind])
    out = tmp_path / "golden.json"
    golden = run_golden(
        python, GENERATOR, archive, CHAPTERS, out, kind, entry.id, entry.revision, device, device=device
    )
    assert golden["dtype"] == "torch.float32"
    state, bound = _state(kind, device), RunConfigFile.load().thresholds.by_name["probability"]
    rules = {"window": {"overlap_tokens": golden["overlap"]}, "truncate": {}}
    for item in golden["items"]:
        for rule, params in rules.items():
            found = _run(state, item["texts"], {"long_text": rule, **params})
            for one, (scores, windows) in zip(item[rule], found, strict=True):
                compare(one, scores, windows, bound)
    assert any(r["n_windows"] > 1 for item in golden["items"] for r in item["window"])


@pytest.mark.usecase
@pytest.mark.model
@pytest.mark.parametrize(
    ("kind", "texts"),
    [
        (
            "sentiment",
            {
                "positive": "I am so happy, this is wonderful news and I love it.",
                "negative": "This is terrible, I hate it and I am deeply disappointed.",
            },
        ),
        (
            "emotion",
            {
                "joy": "I just won the lottery, I am so happy!",
                "anger": "How dare you, I am furious with you!",
            },
        ),
    ],
)
def test_a_plain_text_gets_its_label(kind: str, texts: dict[str, str]) -> None:
    """Each text's largest score is the label it plainly carries, among the labels the model's config names."""
    for wanted, (scores, _) in zip(texts, _run(_state(kind), list(texts.values()), {}), strict=True):
        got = _by_label(scores)
        assert list(got) == LABELS[kind] and max(got, key=lambda name: got[name]) == wanted
        assert sum(got.values()) == pytest.approx(1.0, abs=1e-6)


@pytest.mark.limits
@pytest.mark.model
@pytest.mark.parametrize("kind", ["sentiment", "emotion"])
def test_the_model_reads_512_tokens_and_a_longer_text_in_windows(kind: str) -> None:
    """The limit is 512 tokens on both models, one with no stated tokenizer limit; one word more adds a window."""
    state = _state(kind)
    assert state.model.max_tokens == 512 and state.model.body_tokens == 510
    word = len(state.model.tokenizer(" good", add_special_tokens=False)["input_ids"])
    assert word == 1
    fits, over = "good" + " good" * 509, "good" + " good" * 510
    assert [len(w.label) // len(LABELS[kind]) for _, w in _run(state, [fits, over], {})] == [1, 2]
    [(cut, _)] = _run(state, [over], {"long_text": "truncate"})
    assert int(cut.end[0]) == len(fits) < cut.length


GOLDEN = {"scores": {"negative": 0.2, "positive": 0.8}, "n_windows": 1, "truncated": False, "valence": 0.6}


@pytest.mark.logic
@pytest.mark.parametrize(
    "changed",
    [
        {"scores": {"negative": 0.3, "positive": 0.7}},
        {"scores": {"positive": 0.8, "negative": 0.2}},
        {"n_windows": 2},
        {"truncated": True},
        {"valence": 0.5},
    ],
)
def test_the_comparison_refuses_each_difference_from_1x(changed: dict[str, Any]) -> None:
    """Equal results pass; another score, label order, window count, cut or valence fails."""
    text = PlainText(content="a day")
    rows = TextSpans.over(text, start=[0, 0], end=[5, 5], label=["negative", "positive"], score=[0.2, 0.8])
    bound = Threshold(rtol=0.0, atol=0.01)
    compare(GOLDEN, rows, rows, bound)
    with pytest.raises(AssertionError):
        compare({**GOLDEN, **changed}, rows, rows, bound)
