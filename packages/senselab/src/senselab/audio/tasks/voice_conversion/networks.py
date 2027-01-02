"""The two networks of kNN-VC as `transformers` modules, filled from the authors' checkpoint files.

`encoder` gives WavLM-Large cut after the layer whose output is matched; `vocoder` gives the HiFi-GAN that turns
those features into sound. A checkpoint is read with `weights_only=True`, and every weight must have a place in the
module and every place a weight. `torch` and `transformers` load when a network is built.
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

MATCHED_LAYER: Final = 6  # invariant: the WavLM layer the vocoder was trained on
FEATURES: Final = 1024  # invariant: the width of WavLM-Large
VOCODER_WIDTH: Final = 512  # invariant: `hifi_dim` of the authors' `config_v1_wavlm.json`, as are the next four
UPSAMPLE_RATES: Final = (10, 8, 2, 2)  # invariant: their product is the 320 samples of one feature frame
UPSAMPLE_KERNELS: Final = (20, 16, 4, 4)  # invariant: `upsample_kernel_sizes` there
RESBLOCK_KERNELS: Final = (3, 7, 11)  # invariant: `resblock_kernel_sizes` there
RESBLOCK_DILATIONS: Final = (1, 3, 5)  # invariant: `resblock_dilation_sizes` there, the same for each kernel
LEAKY_SLOPE: Final = 0.1  # invariant: `LRELU_SLOPE` of the authors' `hifigan/models.py`

_LAYER_NAMES = {
    "self_attn.k_proj": "attention.k_proj",
    "self_attn.v_proj": "attention.v_proj",
    "self_attn.q_proj": "attention.q_proj",
    "self_attn.out_proj": "attention.out_proj",
    "self_attn.relative_attention_bias": "attention.rel_attn_embed",
    "self_attn.grep_linear": "attention.gru_rel_pos_linear",
    "self_attn.grep_a": "attention.gru_rel_pos_const",
    "self_attn_layer_norm": "layer_norm",
    "fc1": "feed_forward.intermediate_dense",
    "fc2": "feed_forward.output_dense",
    "final_layer_norm": "final_layer_norm",
}
_OTHER_NAMES = {
    "mask_emb": "masked_spec_embed",
    "post_extract_proj": "feature_projection.projection",
    "layer_norm": "feature_projection.layer_norm",
    "encoder.pos_conv.0.weight_g": "encoder.pos_conv_embed.conv.parametrizations.weight.original0",
    "encoder.pos_conv.0.weight_v": "encoder.pos_conv_embed.conv.parametrizations.weight.original1",
    "encoder.pos_conv.0.bias": "encoder.pos_conv_embed.conv.bias",
}


def wavlm_name(name: str) -> str | None:
    """Return the `transformers` name of the weight `name` of a WavLM checkpoint, None for one past the cut."""
    parts = name.split(".")
    if name.startswith("encoder.layers."):
        layer, rest = int(parts[2]), ".".join(parts[3:])
        if layer >= MATCHED_LAYER:
            return None
        for old, new in _LAYER_NAMES.items():
            if rest == old or rest.startswith(f"{old}."):
                return f"encoder.layers.{layer}.{new}{rest[len(old) :]}"
    if name.startswith("feature_extractor.conv_layers."):
        # a block is (convolution, dropout, (transpose, layer norm, transpose), GELU)
        kind = "conv" if parts[3] == "0" else "layer_norm"
        return f"feature_extractor.conv_layers.{parts[2]}.{kind}.{parts[-1]}"
    if name.startswith("encoder.layer_norm."):
        return None
    for old, new in _OTHER_NAMES.items():
        if name == old or name.startswith(f"{old}."):
            return f"{new}{name[len(old) :]}"
    return name


def vocoder_weights(held: Mapping[str, Any]) -> dict[str, Any]:
    """Return the `SpeechT5HifiGan` weights of a generator checkpoint, its weight norms folded in.

    The checkpoint's first linear layer, which the module does not have, keeps its name `lin_pre`.
    """
    found: dict[str, Any] = {}
    for name, value in held.items():
        if name.endswith(".weight_g"):
            continue
        weight, placed = value, name
        if name.endswith(".weight_v"):
            stem = name.removesuffix(".weight_v")
            norms = value.flatten(1).norm(dim=1).view(-1, *[1] * (value.dim() - 1))
            placed, weight = f"{stem}.weight", value * (held[f"{stem}.weight_g"] / norms)
        found[f"upsampler.{placed[4:]}" if placed.startswith("ups.") else placed] = weight
    return found


def _read(path: Path) -> Any:  # noqa: ANN401 - a checkpoint
    """Return what the checkpoint at `path` holds, running no code from it."""
    import torch  # noqa: PLC0415 - loads when a network is built

    return torch.load(path, map_location="cpu", weights_only=True)


def encoder(path: Path) -> Any:  # noqa: ANN401 - a torch module
    """Return WavLM from the checkpoint at `path`: its output is that of layer `MATCHED_LAYER`, without a final norm."""
    import torch  # noqa: PLC0415 - loads when a network is built
    from transformers import WavLMConfig, WavLMModel  # noqa: PLC0415 - as above

    held = _read(path)
    stated = held["cfg"]
    config = WavLMConfig(
        hidden_size=stated["encoder_embed_dim"],
        num_hidden_layers=MATCHED_LAYER,
        num_attention_heads=stated["encoder_attention_heads"],
        intermediate_size=stated["encoder_ffn_embed_dim"],
        feat_extract_norm=stated["extractor_mode"].removesuffix("_norm"),
        do_stable_layer_norm=stated["layer_norm_first"],
        conv_bias=stated["conv_bias"],
        num_buckets=stated["num_buckets"],
        max_bucket_distance=stated["max_distance"],
        apply_spec_augment=False,
    )
    model = WavLMModel(config)
    model.encoder.register_module("layer_norm", torch.nn.Identity())
    named = {new: value for name, value in held["model"].items() if (new := wavlm_name(name)) is not None}
    model.load_state_dict(named)
    torch.nn.Module.eval(model)
    return model


def vocoder(path: Path) -> Any:  # noqa: ANN401 - a torch module
    """Return the generator of the checkpoint at `path`: features `(frames, FEATURES)` to samples."""
    import torch  # noqa: PLC0415 - loads when a network is built
    from transformers import SpeechT5HifiGan, SpeechT5HifiGanConfig  # noqa: PLC0415 - as above

    config = SpeechT5HifiGanConfig(
        model_in_dim=VOCODER_WIDTH,
        upsample_initial_channel=VOCODER_WIDTH,
        upsample_rates=list(UPSAMPLE_RATES),
        upsample_kernel_sizes=list(UPSAMPLE_KERNELS),
        resblock_kernel_sizes=list(RESBLOCK_KERNELS),
        resblock_dilation_sizes=[list(RESBLOCK_DILATIONS)] * len(RESBLOCK_KERNELS),
        leaky_relu_slope=LEAKY_SLOPE,
        normalize_before=False,
    )
    held = vocoder_weights(_read(path)["generator"])
    first = torch.nn.Linear(FEATURES, VOCODER_WIDTH)
    first.load_state_dict({name: held.pop(f"lin_pre.{name}") for name in ("weight", "bias")})
    generator = SpeechT5HifiGan(config)
    held |= {"mean": generator.mean, "scale": generator.scale}
    generator.load_state_dict(held)
    return torch.nn.Sequential(first, generator).eval()
