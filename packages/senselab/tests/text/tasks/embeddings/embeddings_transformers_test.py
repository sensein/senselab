"""The `transformers` backend of `text.embeddings`: pooling, windows, faults, model loading and declaration."""

import ast
import json
from pathlib import Path
from typing import Any

import numpy
import pytest
from pydantic import ValidationError
from senselab.audio.tasks.speaker_similarity import similarity as speaker_similarity
from senselab.text.tasks.classify.transformers import WINDOWS_PER_PASS
from senselab.text.tasks.embeddings import transformers as tf
from senselab.text.tasks.embeddings import transformers_backend  # noqa: F401 - declares the backend
from senselab.text.tasks.embeddings.api import TextEmbeddingsParams
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Annotation, Embedding, EmbeddingRows
from senselab_core.kernel.signals import PlainText
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.execution.absence import check_cause
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_worker.fake import FAULT_KEY
from senselab_worker.faults import ContentFault, ResourceFault

LOCK_RECORDS = packaged_lock_records("senselab")
MAX_TOKENS = 12
"""The tokens the tiny model takes, the two special ones included."""
BODY_TOKENS = 10
"""The tokens of text a window of the tiny model holds."""
HIDDEN = 8


def word_tokenizer() -> Any:  # noqa: ANN401 - a transformers object
    """Return a fast tokenizer with a token per word between `<s>` and `</s>`."""
    tokenizers = pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")
    special = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3}
    words_map = {f"w{i}": i + len(special) for i in range(60)}
    core = tokenizers.Tokenizer(tokenizers.models.WordLevel({**special, **words_map}, unk_token="<unk>"))
    core.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    core.post_processor = tokenizers.processors.TemplateProcessing(
        single="<s> $A </s>", special_tokens=[("<s>", 0), ("</s>", 2)]
    )
    return transformers.PreTrainedTokenizerFast(
        tokenizer_object=core, bos_token="<s>", eos_token="</s>", pad_token="<pad>", unk_token="<unk>"
    )


def tiny_model() -> Any:  # noqa: ANN401 - a transformers object
    """Return a random one-layer Bert model that takes `MAX_TOKENS` tokens."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    config = transformers.BertConfig(
        vocab_size=64,
        hidden_size=HIDDEN,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=16,
        max_position_embeddings=MAX_TOKENS,
        pad_token_id=1,
    )
    with torch.random.fork_rng():
        torch.manual_seed(0)
        return transformers.BertModel(config)


def words(count: int) -> str:
    """Return a text of `count` words, one token each."""
    return " ".join(f"w{i % 60}" for i in range(count))


def _item(name: str, text: str) -> dict[str, Any]:
    return {"id": name, "inputs": {"text": PlainText(content=text).model_dump()}}


def _encoder() -> tf.Encoder:
    return tf.Encoder(tiny_model(), word_tokenizer(), "cpu", own=("mean", True))


MODULES = [
    {"path": "", "type": "sentence_transformers.models.Transformer"},
    {"path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
]
NORMALIZE = {"path": "2_Normalize", "type": "sentence_transformers.models.Normalize"}
DENSE = {"path": "2_Dense", "type": "sentence_transformers.models.Dense"}
CLS = {"pooling_mode_cls_token": True, "pooling_mode_mean_tokens": False}


def _state() -> tf.State:
    return tf.State(_encoder(), "tiny:bert")


def _run(state: tf.State, text: str, **params: Any) -> dict[str, Any]:  # noqa: ANN401 - task params
    [result] = tf.handle(state, [_item("a", text)], {"overlap_tokens": 2, **params})
    assert "outputs" in result, result.get("error")
    outputs: dict[str, Any] = result["outputs"]
    return outputs


def _cause(outputs: dict[str, Any], port: str) -> str:
    out = from_wire_form(outputs[port])
    assert isinstance(out, Absent)
    return out.cause


def _vector(outputs: dict[str, Any]) -> numpy.ndarray:
    out = from_wire_form(outputs["embedding"])
    assert isinstance(out, Embedding)
    return out.vector


def _rows(outputs: dict[str, Any]) -> numpy.ndarray:
    out = from_wire_form(outputs["tokens"])
    assert isinstance(out, EmbeddingRows)
    return out.vectors


@pytest.mark.logic
def test_a_short_text_is_one_embedding_in_the_models_space() -> None:
    """The pooled output round-trips as `embedding@1.0`, finite, and `tokens` is not requested."""
    outputs = _run(_state(), words(5))
    out = from_wire_form(outputs["embedding"])
    assert isinstance(out, Embedding) and out.space == "tiny:bert"
    assert out.vector.ndim == 1 and out.vector.dtype == numpy.float32 and numpy.isfinite(out.vector).all()
    assert _cause(outputs, "tokens") == "not-requested"


@pytest.mark.logic
def test_mean_pooling_is_over_the_real_tokens_and_cls_is_the_first_token() -> None:
    """`mean` divides by the real tokens only; `cls` is the first token's state."""
    encoder, text = _encoder(), words(5)
    [window] = encoder.windows(text, 2)
    states, mask = encoder.hidden([window])
    assert mask.tolist() == [[1] * (len(window.ids))]
    assert numpy.allclose(
        _vector(_run(tf.State(encoder, "tiny:bert"), text, normalize=False)), tf._pooled(states[0], mask[0], "mean")
    )
    assert numpy.array_equal(
        _vector(_run(tf.State(encoder, "tiny:bert"), text, pool="cls", normalize=False)), states[0, 0]
    )


@pytest.mark.logic
def test_pool_none_gives_one_vector_per_real_token() -> None:
    """`none` fills `tokens` with the real tokens' states in order, and `embedding` is not requested."""
    encoder, text = _encoder(), words(5)
    [window] = encoder.windows(text, 2)
    states, mask = encoder.hidden([window])
    outputs = _run(tf.State(encoder, "tiny:bert"), text, pool="none")
    assert _cause(outputs, "embedding") == "not-requested"
    assert numpy.array_equal(_rows(outputs), states[0][mask[0].astype(bool)])


@pytest.mark.logic
@pytest.mark.parametrize(
    ("modules", "pooling", "own"),
    [
        (MODULES, CLS, ("cls", False)),
        ([*MODULES, NORMALIZE], {"pooling_mode_mean_tokens": True}, ("mean", True)),
        (MODULES, {"pooling_mode": "mean"}, ("mean", False)),
        ([*MODULES, NORMALIZE], {"pooling_mode_lasttoken": True}, ("last", True)),
        (MODULES, {"pooling_mode": "lasttoken"}, ("last", False)),
        (MODULES, {"pooling_mode_max_tokens": True}, (None, False)),
        (MODULES, {**CLS, "pooling_mode_mean_tokens": True}, (None, False)),
        ([*MODULES, DENSE], CLS, (None, None)),
        (None, None, (None, None)),
    ],
)
def test_a_repository_states_its_pooling_and_normalization(
    modules: Any,  # noqa: ANN401 - parsed JSON
    pooling: Any,  # noqa: ANN401 - as above
    own: tuple[str | None, bool | None],
) -> None:
    """The text vector's `pool` and `normalize` come from the modules and the pooling module's config."""
    files = {"modules.json": modules, "1_Pooling/config.json": pooling}
    assert tf.own_settings(files.get) == own


@pytest.mark.logic
def test_params_not_given_are_the_models_own_and_given_ones_win() -> None:
    """A `cls` model without normalization gives its first token as it is, and token rows stay unnormalized."""
    encoder = tf.Encoder(tiny_model(), word_tokenizer(), "cpu", own=("cls", False))
    state, text = tf.State(encoder, "tiny:bert"), words(5)
    [window] = encoder.windows(text, 2)
    states, _ = encoder.hidden([window])
    assert numpy.array_equal(_vector(_run(state, text)), states[0, 0])
    assert numpy.isclose(numpy.linalg.norm(_vector(_run(state, text, normalize=True))), 1.0)
    assert numpy.array_equal(_rows(_run(state, text, pool="none")), states[0])
    assert not numpy.allclose(_vector(_run(state, text, pool="mean")), states[0, 0])


@pytest.mark.logic
def test_last_pooling_takes_the_last_real_token_of_a_padded_window() -> None:
    """A short window padded beside a long one gives the state of its own last token."""
    encoder = _encoder()
    windows = [encoder.windows(t, 2)[0] for t in (words(3), words(8))]
    states, mask = encoder.hidden(windows)
    for i, window in enumerate(windows):
        assert numpy.array_equal(tf._pooled(states[i], mask[i], "last"), states[i, len(window.ids) - 1])
    text = words(3)
    alone, _ = encoder.hidden(windows[:1])
    assert numpy.allclose(_vector(_run(_state(), text, pool="last", normalize=False)), alone[0, -1], atol=1e-6)


@pytest.mark.logic
def test_a_pass_holds_one_window_of_a_long_model_and_several_of_a_short_one() -> None:
    """The windows of one pass are bounded by their tokens, and never fewer than one."""
    for budget, held in ((MAX_TOKENS - 1, 1), (3 * MAX_TOKENS, 3), (10**9, WINDOWS_PER_PASS)):
        assert tf.windows_of_a_pass(MAX_TOKENS, budget) == held
    assert _encoder().windows_per_pass == tf.windows_of_a_pass(_encoder().max_tokens)


@pytest.mark.logic
def test_an_instruction_is_read_before_the_text() -> None:
    """The vector is that of the two joined; a blank text stays without one."""
    state = _state()
    assert numpy.array_equal(_vector(_run(state, "w2 w3", instruction="w1 ")), _vector(_run(state, "w1 w2 w3")))
    assert _cause(_run(state, "  ", instruction="w1 "), "embedding") == "too-short"


@pytest.mark.logic
def test_a_model_that_states_none_is_refused_until_given() -> None:
    """Without the model's own `pool` or `normalize`, the call names what to give."""
    state = tf.State(tf.Encoder(tiny_model(), word_tokenizer(), "cpu"), "tiny:bert")
    with pytest.raises(ValueError, match="give `pool`"):
        tf.handle(state, [_item("a", "w1")], {"overlap_tokens": 2})
    with pytest.raises(ValueError, match="give `normalize`"):
        tf.handle(state, [_item("a", "w1")], {"overlap_tokens": 2, "pool": "mean"})
    assert _vector(_run(state, "w1", pool="mean", normalize=False)).shape == (HIDDEN,)


@pytest.mark.logic
@pytest.mark.parametrize(("pool", "normalize"), [("mean", True), ("cls", True), ("none", True)])
def test_normalize_gives_unit_vectors(pool: str, normalize: bool) -> None:
    """With `normalize`, each pooled vector and each token row has length one."""
    outputs = _run(_state(), words(5), pool=pool, normalize=normalize)
    rows = [_vector(outputs)] if pool != "none" else _rows(outputs)
    assert all(numpy.isclose(numpy.linalg.norm(row), 1.0) for row in rows)


@pytest.mark.logic
def test_two_texts_of_different_length_in_one_batch_equal_each_alone() -> None:
    """Padding a short window with a long one changes no pooled vector."""
    encoder = _encoder()
    short, long = words(3), words(8)
    batched = tf.handle(tf.State(encoder, "tiny:bert"), [_item("s", short), _item("l", long)], {"overlap_tokens": 2})
    for item, result in zip((_item("s", short), _item("l", long)), batched, strict=True):
        [alone] = tf.handle(tf.State(encoder, "tiny:bert"), [item], {"overlap_tokens": 2})
        assert numpy.allclose(_vector(result["outputs"]), _vector(alone["outputs"]), atol=1e-6, rtol=1e-6)
    windows = [encoder.windows(t, 2)[0] for t in (short, long)]
    states, mask = encoder.hidden(windows)
    for i in range(2):
        single_states, single_mask = encoder.hidden([windows[i]])
        assert numpy.allclose(
            tf._pooled(states[i], mask[i], "mean"),
            tf._pooled(single_states[0], single_mask[0], "mean"),
            atol=1e-6,
            rtol=1e-6,
        )


@pytest.mark.logic
def test_a_long_text_is_embedded_in_windows_combined_by_token_counts() -> None:
    """Windows of the model's length share `overlap_tokens` words; the vector is their token-weighted mean."""
    state, text = _state(), words(BODY_TOKENS + 5)
    found = state.model.windows(text, 2)
    spans = [(text[s:e]) for s, e in ((w.start, w.end) for w in found)]
    assert [s.split() for s in spans] == [text.split()[:10], text.split()[8:]]
    lone = [_vector(_run(state, s, normalize=False)) for s in spans]
    assert numpy.allclose(
        _vector(_run(state, text, normalize=False)), numpy.average(lone, axis=0, weights=[len(w.ids) for w in found])
    )


@pytest.mark.logic
def test_truncate_embeds_the_first_window_only() -> None:
    """With `long_text="truncate"` the vector is the first window's alone."""
    state, text = _state(), words(BODY_TOKENS + 5)
    first = words(BODY_TOKENS)
    assert numpy.array_equal(
        _vector(_run(state, text, long_text="truncate", overlap_tokens=None)), _vector(_run(state, first))
    )


@pytest.mark.logic
@pytest.mark.parametrize("text", ["", "  \n\t "])
def test_a_blank_text_has_no_vector(text: str) -> None:
    """A text with nothing to read gives `Absent` in both outputs, with a cause the runtime takes."""
    outputs = _run(_state(), text)
    for port in ("embedding", "tokens"):
        out = from_wire_form(outputs[port])
        assert isinstance(out, Absent)
        check_cause(out)
        assert _cause(outputs, port) == "too-short"


@pytest.mark.logic
def test_a_text_is_read_as_a_value_or_a_wire_form() -> None:
    """A host worker is given the `PlainText` itself; its outputs equal those of the wire form."""
    state, text = _state(), PlainText(content=words(5))
    items = [{"id": "a", "inputs": {"text": given}} for given in (text, text.model_dump())]
    held, wired = tf.handle(state, items, {"overlap_tokens": 2})
    assert "outputs" in held, held["error"]
    assert numpy.array_equal(_vector(held["outputs"]), _vector(wired["outputs"]))


@pytest.mark.logic
def test_an_overlap_no_window_can_hold_is_refused() -> None:
    """An overlap of a window's own length would never advance, so the call is refused naming the limit."""
    with pytest.raises(ValueError, match=f"overlap_tokens.*{BODY_TOKENS}"):
        tf.handle(_state(), [_item("a", words(3))], {"overlap_tokens": BODY_TOKENS})


@pytest.mark.logic
def test_params_are_checked() -> None:
    """A negative overlap, an unknown pool or rule, and an overlap given with `truncate` are refused."""
    for bad in (
        {"overlap_tokens": -1},
        {"pool": "max"},
        {"long_text": "drop"},
        {"long_text": "truncate", "overlap_tokens": 5},
    ):
        with pytest.raises(ValidationError):
            TextEmbeddingsParams.model_validate(bad)
    with pytest.raises(ValueError, match="bogus"):
        tf.handle(tf.load({"stub": True}), [], {"backend_params": {"bogus": 1}})


@pytest.mark.logic
def test_the_stub_gives_deterministic_vectors_and_tokens() -> None:
    """The load stub answers pooled and unpooled calls, the same text the same vector."""
    state = tf.load({"stub": True})
    first = _run(state, "hello world")
    again = _run(state, "hello world")
    assert numpy.array_equal(_vector(first), _vector(again)) and _vector(first).shape == (tf.STUB_DIMENSION,)
    rows = _rows(_run(state, "hi", pool="none"))
    assert rows.shape == (len("hi"), tf.STUB_DIMENSION) and numpy.isfinite(rows).all()


@pytest.mark.logic
def test_an_injected_fault_fails_its_item_alone() -> None:
    """A content and a resource fault are each their item's error; the other item is embedded."""
    items = [_item(i, words(3)) for i in "abc"]
    params = {"overlap_tokens": 2, FAULT_KEY: {"fail_items": ["a"], "oom_items": ["b"]}}
    a, b, c = tf.handle(tf.load({"stub": True}), items, params)
    assert isinstance(a["error"], ContentFault) and isinstance(b["error"], ResourceFault) and "outputs" in c


@pytest.mark.logic
def test_load_refuses_a_ref_an_unknown_key_and_both_stub_and_model() -> None:
    """A model loads by commit only; init takes its documented keys."""
    model = {"source": "hf", "id": tf.MINILM_MODEL, "identity": "main"}
    for init in ({"model": model}, {"stub": True, "bogus": 1}, {"stub": True, "model": model}, {}):
        with pytest.raises(ValueError):
            tf.load(init)


@pytest.mark.logic
def test_the_model_and_tokenizer_load_at_the_commit(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Both load by the 40-hex commit, in the dtype given, and the space names the model at it."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    seen: dict[str, Any] = {}

    def model(name: str, **kw: Any) -> Any:  # noqa: ANN401 - the third-party signature
        seen["model"] = (name, kw)
        return tiny_model()

    def tokenizer(name: str, **kw: Any) -> Any:  # noqa: ANN401 - as above
        seen["tokenizer"] = (name, kw)
        return word_tokenizer()

    files = {"sentence_bert_config.json": {"max_seq_length": 7}, "modules.json": MODULES, "1_Pooling/config.json": CLS}

    def settings(name: str, filename: str, **kw: Any) -> str:  # noqa: ANN401 - as above
        seen.setdefault("read", set()).add((name, filename, kw["revision"]))
        held = tmp_path / filename.replace("/", "_")
        held.write_text(json.dumps(files[filename]), "utf-8")
        return str(held)

    monkeypatch.setattr(transformers.utils.hub, "cached_file", settings)
    monkeypatch.setattr(transformers.AutoModel, "from_pretrained", model)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", tokenizer)
    commit = "a" * 40
    init = {"model": {"source": "hf", "id": "org/m", "identity": commit}, "device": "cpu", "dtype": "float32"}
    state = tf.load(init)
    assert seen["model"] == ("org/m", {"revision": commit, "dtype": torch.float32})
    assert seen["tokenizer"] == ("org/m", {"revision": commit})
    assert state.space == f"org/m@{commit}" and state.model.model.training is False
    assert seen["read"] == {("org/m", filename, commit) for filename in files}
    assert (state.model.max_tokens, state.model.own_pool, state.model.own_normalize) == (7, "cls", False)
    assert tf.state_bytes(state) > 0 and tf.state_bytes(tf.load({"stub": True})) == 0


@pytest.mark.logic
def test_the_limit_is_the_position_table_or_the_models_smaller_setting() -> None:
    """A bare encoder's limit is its position table; a smaller `max_seq_length` lowers it, a larger one does not."""
    encoder = _encoder()
    assert (encoder.max_tokens, encoder.body_tokens) == (MAX_TOKENS, BODY_TOKENS)
    for given, held in ((MAX_TOKENS - 4, MAX_TOKENS - 4), (MAX_TOKENS + 4, MAX_TOKENS)):
        assert tf.Encoder(tiny_model(), word_tokenizer(), "cpu", given).max_tokens == held


@pytest.mark.logic
def test_two_models_vectors_are_refused_together() -> None:
    """Embeddings of two models live in different spaces, so a cosine refuses them; one space scores."""
    vectors: list[Embedding] = []
    for commit in ("a" * 40, "b" * 40):
        [result] = tf.handle(tf.State(tf.StubModel(), f"org/m@{commit}"), [_item("a", "hi")], {})
        assert "outputs" in result
        out = from_wire_form(result["outputs"]["embedding"])
        assert isinstance(out, Embedding)
        vectors.append(out)
    left, right = vectors
    assert left.space != right.space
    [faulted] = speaker_similarity.handle(
        None, [{"id": "p", "inputs": {"left": wire_form(left), "right": wire_form(right)}}], {}
    )
    assert isinstance(faulted["error"], ContentFault) and "space" in str(faulted["error"])
    [scored] = speaker_similarity.handle(
        None, [{"id": "p", "inputs": {"left": wire_form(left), "right": wire_form(left)}}], {}
    )
    similarity = from_wire_form(scored["outputs"]["similarity"])
    assert isinstance(similarity, Annotation) and similarity.score == 1.0


@pytest.mark.logic
def test_the_worker_imports_no_sentence_transformers() -> None:
    """The model loads through transformers alone; no `sentence_transformers` module is imported."""
    source = Path(tf.__file__).read_text("utf-8")
    imported = {node.module or "" for node in ast.walk(ast.parse(source)) if isinstance(node, ast.ImportFrom)}
    assert not any(name.split(".")[0] == "sentence_transformers" for name in imported)
    assert "sentence_transformers" not in source


@pytest.mark.contract
def test_the_transformers_backend_is_declared_for_the_default_model_on_the_host() -> None:
    """One host backend over the five models, batch invariant, in the `transformers` env."""
    [spec] = REGISTRY.backends("text.embeddings")
    assert (spec.name, spec.env.kind, spec.worker) == ("transformers", "host", tf.WORKER_MODULE)
    assert spec.models[0] == tf.GEMMA_MODEL and len(spec.models) == 5 and spec.batch_invariant
    assert spec.precision == {"cuda": "float32/tf32-conv", "cpu": "float32"}


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("text.embeddings::", "text.embeddings/transformers::", "transformers::text.embeddings"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract, the worker running on its load stub."""
    case()
