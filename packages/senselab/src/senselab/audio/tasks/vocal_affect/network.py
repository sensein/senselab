"""The network of 3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes: WavLM, attentive statistics pooling, three outputs.

Written after `pipeline_utils.py` of that model's repository at commit 00d0e12ba9bf957f5aeea36e8663c8c61cb50ac9, which
is under the MIT license. The module names are the checkpoint's weight names. Imports `torch` and `transformers`.
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file
from torch import nn
from transformers import WavLMConfig, WavLMModel

WAVLM_LARGE: Mapping[str, Any] = {
    "intermediate_size": 4096,
    "feat_extract_norm": "layer",
    "do_stable_layer_norm": True,
    "conv_bias": False,
    "num_conv_pos_embeddings": 128,
    "num_conv_pos_embedding_groups": 16,
    "num_buckets": 320,
    "max_bucket_distance": 800,
}
"""Invariants: what `config.json` of microsoft/wavlm-large sets, at c1423ed94bb01d80a3f5ce5bc39f6026a0f4828c."""
FROM_CHECKPOINT = ("hidden_size", "num_hidden_layers", "num_attention_heads")
"""The sizes read from the checkpoint's own `config.json`."""
MIN_VARIANCE = 1e-5  # invariant: the floor under the pooled variance in the model's own code


class AttentiveStatisticsPooling(nn.Module):
    """The attention-weighted mean and standard deviation of the frames, joined."""

    def __init__(self, size: int) -> None:
        """Hold the attention of frames of `size` numbers."""
        super().__init__()
        self.sap_linear = nn.Linear(size, size)
        self.attention = nn.Parameter(torch.empty(size, 1).normal_())

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """Return `(batch, 2 * size)` of `frames` `(batch, time, size)`, none of them padding."""
        weights = torch.softmax(torch.tanh(self.sap_linear(frames)) @ self.attention, dim=1)
        mean = (frames * weights).sum(dim=1)
        variance = (frames**2 * weights).sum(dim=1) - mean**2
        return torch.cat((mean, variance.clamp(min=MIN_VARIANCE).sqrt()), dim=1)


class Head(nn.Module):
    """Hidden layers of linear, layer norm, and ReLU, then a linear output."""

    def __init__(self, size: int, hidden: int, layers: int, outputs: int) -> None:
        """Build `layers` hidden layers of `hidden` numbers from `size` inputs to `outputs`."""
        super().__init__()
        self.fc = nn.ModuleList(
            nn.Sequential(nn.Linear(size if i == 0 else hidden, hidden), nn.LayerNorm(hidden), nn.ReLU())
            for i in range(layers)
        )
        self.out = nn.Sequential(nn.Linear(hidden, outputs))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return `(batch, outputs)`."""
        for layer in self.fc:
            x = layer(x)
        return self.out(x)  # type: ignore[no-any-return]


class Regressor(nn.Module):
    """The model: the outputs of a waveform `(batch, samples)`, normalized, and with no padding."""

    def __init__(self, config: Mapping[str, Any], architecture: Mapping[str, Any] = WAVLM_LARGE) -> None:
        """Build it from the checkpoint's `config` and the WavLM `architecture`, with random weights."""
        super().__init__()
        size = int(config["hidden_size"])
        sizes = {name: int(config[name]) for name in FROM_CHECKPOINT}
        self.ssl_model = WavLMModel(WavLMConfig(**{**architecture, **sizes}))
        self.pool_model = AttentiveStatisticsPooling(size)
        self.ser_model = Head(2 * size, size, int(config["classifier_hidden_layers"]), int(config["num_classes"]))

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """Return `(batch, num_classes)`."""
        return self.ser_model(self.pool_model(self.ssl_model(waveform).last_hidden_state))  # type: ignore[no-any-return]


def load_weights(network: Regressor, path: str | Path) -> Regressor:
    """Fill `network` from the safetensors file at `path` and return it.

    Raises:
        RuntimeError: the file has a key too few, a key too many, or another shape.
    """
    network.load_state_dict(load_file(path), strict=True)
    return network
