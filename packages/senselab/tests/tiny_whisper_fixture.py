"""A Whisper small enough to run in a test, with random weights and no download."""

import importlib
from typing import Any

import pytest


def tiny_whisper(language: str | None) -> Any:  # noqa: ANN401 - a randomly initialized transformers Whisper
    """Return a random-init Whisper with CrisperWhisper's multilingual generation config; no `language` detects one."""
    transformers = pytest.importorskip("transformers")
    torch = importlib.import_module("torch")
    torch.manual_seed(0)
    config = transformers.WhisperConfig(
        d_model=16,
        encoder_layers=1,
        decoder_layers=1,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=32,
        decoder_ffn_dim=32,
        max_source_positions=8,
        max_target_positions=64,
        num_mel_bins=80,
    )
    model = transformers.WhisperForConditionalGeneration(config).eval()
    generation = model.generation_config
    generation.lang_to_id = {"<|en|>": 50259, "<|de|>": 50261}
    generation.task_to_id = {"transcribe": 50360, "translate": 50359}
    generation.is_multilingual = True
    generation.no_timestamps_token_id = 50364
    generation.forced_decoder_ids = None
    generation.language = language
    generation.alignment_heads = [[0, 0]]
    return model
