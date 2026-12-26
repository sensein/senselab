"""The `transformers` backend of `text.classify`: its windows, mean scores, faults, model loading and declaration."""

from types import SimpleNamespace
from typing import Any

import numpy
import pytest
from classify_text_fixture import BODY_TOKENS, LABELS, MAX_TOKENS, tiny_model, word_tokenizer, words
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from senselab._api.packaged import CATALOGUE
from senselab.text.tasks.classify import transformers as tf
from senselab.text.tasks.classify import (
    transformers_backend,  # noqa: F401 - declares the backend
)
from senselab.text.tasks.classify.api import TextClassifyParams
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import TextSpans
from senselab_core.kernel.signals import PlainText
from senselab_core.kernel.wire import from_wire_form
from senselab_core.runtime.compare import RunConfigFile
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_worker.fake import FAULT_KEY
from senselab_worker.faults import ContentFault, ResourceFault

LOCK_RECORDS = packaged_lock_records("senselab")


def _item(name: str, text: str) -> dict[str, Any]:
    return {"id": name, "inputs": {"text": PlainText(content=text).model_dump()}}


def _state(**config: Any) -> tf.State:  # noqa: ANN401 - fields of a transformers config
    return tf.State(tf.Classifier(tiny_model(**config), word_tokenizer(), "cpu"))


def _run(state: tf.State, text: str, **params: Any) -> tuple[TextSpans, TextSpans]:  # noqa: ANN401 - task params
    [result] = tf.handle(state, [_item("a", text)], {"overlap_tokens": 2, **params})
    assert "outputs" in result, result.get("error")
    scores, windows = (from_wire_form(result["outputs"][port]) for port in ("scores", "windows"))
    assert isinstance(scores, TextSpans) and isinstance(windows, TextSpans)
    return scores, windows


def _spans(rows: TextSpans) -> list[tuple[int, int]]:
    return list(zip(rows.start.tolist(), rows.end.tolist(), strict=True))[:: len(LABELS)]


def _matrix(rows: TextSpans) -> numpy.ndarray:
    assert rows.score is not None
    return rows.score.reshape(-1, len(LABELS))


@pytest.mark.logic
def test_a_short_text_is_one_window_with_a_probability_per_label() -> None:
    """Both outputs hold a row per label in the model's order over the whole text, and the scores sum to one."""
    text = f"  {words(5)} "
    scores, windows = _run(_state(), text)
    assert scores == windows and scores.label.tolist() == list(LABELS)
    assert _spans(scores) == [(0, len(text))] and scores.length == len(text)
    assert numpy.isclose(_matrix(scores).sum(), 1.0)


@pytest.mark.logic
def test_a_long_text_is_scored_in_overlapping_windows_and_their_token_weighted_mean() -> None:
    """Windows of the model's length share `overlap_tokens` words; the scores are their mean weighted by tokens."""
    state, text = _state(), words(BODY_TOKENS + 5)
    scores, windows = _run(state, text)
    spans = _spans(windows)
    assert [text[s:e].split() for s, e in spans] == [text.split()[:8], text.split()[6:]]
    assert _spans(scores) == [(0, len(text))]
    lone = [_matrix(_run(state, text[s:e])[0])[0] for s, e in spans]
    assert numpy.allclose(_matrix(windows), lone, atol=1e-6)
    assert numpy.allclose(_matrix(scores)[0], numpy.average(lone, axis=0, weights=[8 + 2, 7 + 2]), atol=1e-6)


@pytest.mark.logic
@pytest.mark.parametrize("count", [6 * 9 + 2 + 1, 6 * 9 + 2 + 6], ids=["short-last-window", "full-last-window"])
def test_windows_scored_together_equal_windows_scored_alone(count: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """A pass takes at most `windows_per_pass` windows, and padding a short one changes no score or mean."""
    state, text = _state(initializer_range=1.0), words(count)
    read: list[list[int]] = []
    state.model.model.register_forward_pre_hook(
        lambda _, __, kw: read.append(kw["attention_mask"].sum(dim=1).tolist()), with_kwargs=True
    )
    monkeypatch.setattr(tf, "WINDOWS_PER_PASS", 1)
    alone = _run(state, text)
    lengths = [tokens for [tokens] in read]
    assert len(lengths) == 10 and lengths[-1] == count - 6 * 9 + 2
    read.clear()
    monkeypatch.setattr(tf, "WINDOWS_PER_PASS", 4)
    together = _run(state, text)
    assert read == [lengths[:4], lengths[4:8], lengths[8:]]
    bound = RunConfigFile.load().thresholds.by_name["probability"]
    assert numpy.ptp(_matrix(alone[1]), axis=0).max() > 10 * bound.atol
    for one, many in zip(alone, together, strict=True):
        assert _spans(one) == _spans(many) and one.label.tolist() == many.label.tolist()
        assert numpy.allclose(_matrix(many), _matrix(one), rtol=bound.rtol, atol=bound.atol)


@pytest.mark.logic
def test_truncate_scores_the_first_window_and_its_span_says_what_was_read() -> None:
    """With `long_text="truncate"` the scores cover the first window only, and end before the text does."""
    state, text = _state(), words(BODY_TOKENS + 5)
    scores, windows = _run(state, text, long_text="truncate", overlap_tokens=None)
    cut = len(words(BODY_TOKENS))
    assert scores == windows and _spans(scores) == [(0, cut)] and scores.length == len(text) > cut
    fits = words(BODY_TOKENS)
    assert _spans(_run(state, fits, long_text="truncate", overlap_tokens=None)[0]) == [(0, len(fits))]


@pytest.mark.logic
@settings(max_examples=40, deadline=None)
@given(count=st.integers(1, 40), overlap=st.integers(0, BODY_TOKENS - 1))
def test_windows_cover_every_word_and_fit_the_model(count: int, overlap: int) -> None:
    """For any length and overlap, windows start at 0, end at the text's end, leave no word out and fit the model."""
    model = tf.Classifier(_TINY, word_tokenizer(), "cpu")
    text = words(count)
    found = model.windows(text, overlap)
    assert found[0].start == 0 and found[-1].end == len(text)
    assert all(len(w.ids) <= MAX_TOKENS for w in found)
    held = [len(text[: w.start].split()) for w in found], [len(text[: w.end].split()) for w in found]
    assert all(later <= end for later, end in zip(held[0][1:], held[1], strict=False))
    assert len(found) == 1 or all(end - later == overlap for later, end in zip(held[0][1:], held[1], strict=False))


_TINY = tiny_model()


@pytest.mark.logic
@pytest.mark.parametrize("text", ["", "  \n\t "])
def test_a_blank_text_has_no_rows(text: str) -> None:
    """A text with nothing to read gives empty outputs over that text."""
    scores, windows = _run(_state(), text)
    assert scores == windows and len(scores.start) == 0 and scores.length == len(PlainText(content=text).content)


@pytest.mark.logic
def test_a_text_is_read_as_a_value_or_a_wire_form() -> None:
    """A host worker is given the `PlainText` itself; its outputs equal those of the wire form."""
    state, text = _state(), PlainText(content=words(BODY_TOKENS + 5))
    items = [{"id": "a", "inputs": {"text": given}} for given in (text, text.model_dump())]
    held, wired = tf.handle(state, items, {"overlap_tokens": 2})
    assert "outputs" in held, held["error"]
    for port in ("scores", "windows"):
        assert from_wire_form(held["outputs"][port]) == from_wire_form(wired["outputs"][port])


@pytest.mark.logic
def test_an_overlap_no_window_can_hold_is_refused() -> None:
    """An overlap of a window's own length would never advance, so the call is refused naming the limit."""
    with pytest.raises(ValueError, match=f"overlap_tokens.*{BODY_TOKENS}"):
        tf.handle(_state(), [_item("a", words(3))], {"overlap_tokens": BODY_TOKENS})


@pytest.mark.logic
def test_params_are_checked() -> None:
    """A negative overlap, an unknown rule or param, and an overlap given with `truncate` are refused."""
    for bad in (
        {"overlap_tokens": -1},
        {"long_text": "drop"},
        {"bogus": 1},
        {"long_text": "truncate", "overlap_tokens": 5},
        {"long_text": "truncate", "overlap_tokens": 64},
    ):
        with pytest.raises(ValidationError):
            TextClassifyParams.model_validate(bad)
    with pytest.raises(ValueError, match="bogus"):
        tf.handle(_state(), [], {"backend_params": {"bogus": 1}})


@pytest.mark.logic
@pytest.mark.parametrize(
    ("given", "overlap"), [({}, 64), ({"overlap_tokens": 5}, 5), ({"long_text": "truncate"}, None)]
)
def test_the_overlap_is_64_for_windows_and_none_when_truncating(given: dict[str, Any], overlap: int | None) -> None:
    """An overlap left out is resolved, and the resolved params, as a call sends them, are valid and equal."""
    params = TextClassifyParams.model_validate(given)
    assert params.overlap_tokens == overlap
    assert TextClassifyParams.model_validate(params.model_dump(mode="json")) == params


@pytest.mark.logic
def test_the_limit_is_the_smaller_of_the_positions_and_the_tokenizers() -> None:
    """RoBERTa's first positions are its padding's, so they hold no token; a tokenizer may state a smaller limit."""
    assert tf.token_limit(_TINY, word_tokenizer()) == MAX_TOKENS
    assert tf.token_limit(_TINY, word_tokenizer(model_max_length=6)) == 6
    bert = SimpleNamespace(
        base_model=SimpleNamespace(
            embeddings=SimpleNamespace(position_embeddings=SimpleNamespace(num_embeddings=512, padding_idx=None))
        )
    )
    assert tf.token_limit(bert, word_tokenizer()) == 512


@pytest.mark.logic
def test_an_injected_fault_fails_its_item_alone() -> None:
    """A content and a resource fault are each their item's error; the other item is scored."""
    items = [_item(i, words(3)) for i in "abc"]
    params = {"overlap_tokens": 2, FAULT_KEY: {"fail_items": ["a"], "oom_items": ["b"]}}
    a, b, c = tf.handle(_state(), items, params)
    assert isinstance(a["error"], ContentFault) and isinstance(b["error"], ResourceFault) and "outputs" in c


@pytest.mark.logic
def test_load_refuses_a_ref_an_unknown_key_and_both_stub_and_model() -> None:
    """A model loads by commit only; init takes its documented keys."""
    model = {"source": "hf", "id": tf.SENTIMENT_MODEL, "identity": "main"}
    for init in ({"model": model}, {"stub": True, "bogus": 1}, {"stub": True, "model": model}, {}):
        with pytest.raises(ValueError):
            tf.load(init)


@pytest.mark.logic
def test_the_model_and_tokenizer_load_float32_at_the_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both load by the 40-hex commit, the loading info is checked, and an unfilled head is refused."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    seen: dict[str, Any] = {}
    missing: set[str] = set()

    def model(name: str, **kw: Any) -> tuple[Any, dict[str, Any]]:  # noqa: ANN401 - the third-party signature
        seen["model"] = (name, kw)
        return tiny_model(), {"missing_keys": missing, "mismatched_keys": set()}

    def tokenizer(name: str, **kw: Any) -> Any:  # noqa: ANN401 - as above
        seen["tokenizer"] = (name, kw)
        return word_tokenizer()

    monkeypatch.setattr(transformers.AutoModelForSequenceClassification, "from_pretrained", model)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", tokenizer)
    commit = "a" * 40
    init = {"model": {"source": "hf", "id": "org/m", "identity": commit}, "device": "cpu"}
    classifier = tf.load(init).model
    assert seen["model"] == ("org/m", {"revision": commit, "dtype": torch.float32, "output_loading_info": True})
    assert seen["tokenizer"] == ("org/m", {"revision": commit})
    assert classifier.names == LABELS and classifier.model.training is False
    assert tf.state_bytes(tf.State(classifier)) > 0 and tf.state_bytes(tf.load({"stub": True})) == 0
    missing.add("classifier.dense.weight")
    with pytest.raises(ValueError, match="org/m"):
        tf.load(init)


@pytest.mark.logic
def test_a_model_whose_labels_do_not_exclude_each_other_is_refused() -> None:
    """A multi-label head has no distribution over its labels, so its load fails."""
    with pytest.raises(ValueError, match="multi_label_classification"):
        _state(problem_type="multi_label_classification")


@pytest.mark.contract
def test_backend_serves_both_catalogue_models_on_the_host() -> None:
    """One host backend over the sentiment and emotion models, batch invariant; sentiment is the task's default."""
    [spec] = REGISTRY.backends("text.classify")
    assert (spec.name, spec.env.kind, spec.worker) == ("transformers", "host", tf.WORKER_MODULE)
    assert spec.models == (tf.SENTIMENT_MODEL, tf.EMOTION_MODEL) and spec.batch_invariant
    assert CATALOGUE.default("text.classify").id == tf.SENTIMENT_MODEL
    for model in spec.models:
        entry = CATALOGUE.entry(model)
        assert entry.tasks == ("text.classify",) and entry.backends == ("transformers",) and len(entry.revision) == 40


@pytest.mark.contract
def test_licenses_say_what_each_card_states() -> None:
    """The sentiment card states CC-BY-4.0; the emotion card states no license, so its commercial use is unknown."""
    sentiment, emotion = (CATALOGUE.entry(m).license for m in (tf.SENTIMENT_MODEL, tf.EMOTION_MODEL))
    assert (sentiment.expression, sentiment.commercial_use) == ("CC-BY-4.0", "yes")
    assert (emotion.expression, emotion.commercial_use) == ("LicenseRef-none-stated", "unknown")
    assert not sentiment.gated and not emotion.gated


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("text.classify::", "text.classify/transformers::", "transformers::text.classify"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract, the worker running on its load stub."""
    case()
