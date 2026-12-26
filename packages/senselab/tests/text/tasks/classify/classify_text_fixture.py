"""A word tokenizer and a tiny random RoBERTa classifier, built in memory: the real worker's path with no download."""

from typing import Any

import pytest

LABELS = ("negative", "neutral", "positive")
MAX_TOKENS = 10
"""The tokens the tiny model takes, the two special ones included."""
BODY_TOKENS = 8
"""The tokens of text a window of the tiny model holds."""


def word_tokenizer(model_max_length: int | None = None) -> Any:  # noqa: ANN401 - a transformers object
    """Return a fast tokenizer with a token per word between `<s>` and `</s>`, stating a maximum length or none."""
    tokenizers = pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")
    special = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3}
    words = {f"w{i}": i + len(special) for i in range(60)}
    core = tokenizers.Tokenizer(tokenizers.models.WordLevel({**special, **words}, unk_token="<unk>"))
    core.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    core.post_processor = tokenizers.processors.TemplateProcessing(
        single="<s> $A </s>", special_tokens=[("<s>", 0), ("</s>", 2)]
    )
    stated = {} if model_max_length is None else {"model_max_length": model_max_length}
    return transformers.PreTrainedTokenizerFast(
        tokenizer_object=core, bos_token="<s>", eos_token="</s>", pad_token="<pad>", unk_token="<unk>", **stated
    )


def tiny_model(**config: Any) -> Any:  # noqa: ANN401 - a transformers object
    """Return a random one-layer RoBERTa classifier over `LABELS` that takes `MAX_TOKENS` tokens."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    settings = {
        "vocab_size": 64,
        "hidden_size": 8,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "intermediate_size": 16,
        "max_position_embeddings": MAX_TOKENS + 2,
        "pad_token_id": 1,
        "type_vocab_size": 1,
        "id2label": dict(enumerate(LABELS)),
        "label2id": {name: i for i, name in enumerate(LABELS)},
    }
    with torch.random.fork_rng():
        torch.manual_seed(0)
        return transformers.RobertaForSequenceClassification(transformers.RobertaConfig(**{**settings, **config}))


def words(count: int) -> str:
    """Return a text of `count` words, one token each."""
    return " ".join(f"w{i % 60}" for i in range(count))
