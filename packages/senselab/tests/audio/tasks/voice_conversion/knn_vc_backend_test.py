"""The `knn-vc` backend of `audio.convert_voice`: its converted audio, references, windows, and declaration."""

import math
from typing import Any

import numpy
import pytest
import torch
from pydantic import ValidationError
from senselab._api.packaged import CATALOGUE
from senselab.audio.tasks.voice_conversion import knn_vc as kv
from senselab.audio.tasks.voice_conversion import knn_vc_backend as kb
from senselab.audio.tasks.voice_conversion import networks
from senselab.audio.tasks.voice_conversion.settings import packaged
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.envs import EnvHandle
from senselab_core.runtime.execution.providers import HostState, Loader
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.contracts import contract_cases
from senselab_worker.faults import ContentFault

RATE = 16_000
FRAME = kv.FRAME_SAMPLES
WIDTH = kv.FRAME_WIDTH


def _audio(samples: int, rate: int = RATE, channels: int = 1, seed: int = 0) -> Audio:
    x = (0.3 * numpy.random.default_rng(seed).uniform(-1, 1, samples)).astype(numpy.float32)
    return Audio.from_array(numpy.tile(x, (channels, 1)), rate)


def _item(source: Audio, references: list[Audio] | None = None) -> dict[str, Any]:
    held = [_audio(2_000, seed=1)] if references is None else references
    return {"id": "a", "inputs": {"source": wire_form(source), "references": [wire_form(r) for r in held]}}


def _run(source: Audio, references: list[Audio] | None = None, **backend: Any) -> dict[str, Any]:  # noqa: ANN401
    state = kv.load({"stub": True, "device": "cpu"})
    return kv.handle(state, [_item(source, references)], {"backend_params": backend})[0]


def _error(result: dict[str, Any]) -> str:
    assert isinstance(result["error"], ContentFault), result
    return str(result["error"])


class _Encoder(torch.nn.Module):
    """Gives each frame the samples it reads as its features, and records the samples of each call."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[int] = []

    def forward(self, samples: torch.Tensor) -> Any:  # noqa: ANN401 - an object with `last_hidden_state`
        self.calls.append(samples.shape[1])
        frames = samples[0].unfold(0, WIDTH, FRAME)
        return type("Out", (), {"last_hidden_state": frames[None]})


class _Vocoder(torch.nn.Module):
    """Gives the first `FRAME` numbers of each feature as its samples."""

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return features[:, :FRAME].reshape(-1)


def _convert(source: numpy.ndarray, core: int, context: int) -> tuple[numpy.ndarray, list[int]]:
    encoder = _Encoder()
    model = kv.KnnVc(encoder, _Vocoder(), "cpu", core, context)
    reference = numpy.pad(source, (0, (math.ceil(source.size / FRAME) - 1) * FRAME + WIDTH - source.size))
    return model.convert(source, [reference], 1), encoder.calls


@pytest.mark.logic
@pytest.mark.parametrize("samples", [WIDTH, 16_000, 16_001, 16_319])
def test_windows_give_what_one_pass_gives_at_the_sources_length(samples: int) -> None:
    """Each frame matching itself, the windows give the source back whole, and no pass is longer than a window."""
    source = numpy.random.default_rng(0).uniform(-1, 1, samples).astype(numpy.float32)
    whole, _ = _convert(source, 1_000, 2)
    windowed, calls = _convert(source, 7, 2)
    assert windowed.size == whole.size == samples
    assert numpy.allclose(windowed, source) and numpy.allclose(whole, source)
    assert max(calls) <= (7 + 2 * 2 - 1) * FRAME + WIDTH


@pytest.mark.logic
def test_windows_partition_the_frames() -> None:
    """The windows' own frames cover each frame once, with context inside the recording."""
    found = list(kv.windows(10, 4, 3))
    assert found == [(0, 4, 0, 7), (4, 8, 1, 10), (8, 10, 5, 10)]


@pytest.mark.contract
def test_output_is_audio_of_the_sources_rate_length_and_clock() -> None:
    """The output round-trips as `audio@5.0`: the source's rate, length and clock."""
    source = _audio(5_001)
    out = from_wire_form(_run(source)["outputs"]["converted"])
    assert isinstance(out, Audio)
    assert out.sampling_rate == source.sampling_rate and out.frames == source.frames
    assert out.channels == source.channels and out.anchor == source.anchor


@pytest.mark.logic
@pytest.mark.parametrize(
    ("source", "text"),
    [(_audio(2_000, channels=2), "mono"), (_audio(2_000, rate=8_000), "16000 Hz"), (_audio(WIDTH - 1), "0.025 s")],
    ids=["stereo", "rate", "short"],
)
def test_an_unsupported_source_is_a_content_fault(source: Audio, text: str) -> None:
    """Stereo, a wrong rate, or less than one frame fails that item, naming what is needed."""
    assert text in _error(_run(source))


@pytest.mark.logic
def test_references_the_model_cannot_take_are_content_faults() -> None:
    """No reference, a stereo one, one under a frame, too few frames, or too long a set each names the fix."""
    source = _audio(2_000)
    assert "at least one reference" in _error(_run(source, []))
    assert "mono" in _error(_run(source, [_audio(2_000, channels=2)]))
    assert "reference 1 has" in _error(_run(source, [_audio(2_000), _audio(WIDTH - 1)]))
    assert "4 neighbours, got 3" in _error(_run(source, [_audio(WIDTH + 2 * FRAME)]))
    assert "outputs" in _run(source, [_audio(WIDTH + 3 * FRAME)])
    longest = packaged()["max_reference_s"]
    assert f"at most {longest} s" in _error(_run(source, [_audio(longest * RATE + 1)]))


@pytest.mark.logic
def test_unknown_backend_param_and_bad_neighbours_are_refused() -> None:
    """A backend param the backend does not declare, or a neighbour count under 1, is an error."""
    with pytest.raises(ValueError, match="bogus"):
        _run(_audio(1_000), bogus=1)
    with pytest.raises(ValueError, match="neighbours"):
        _run(_audio(1_000), neighbours=0)
    with pytest.raises(ValidationError, match="neighbours"):
        kb.KnnVcParams(neighbours=0)
    assert kb.KnnVcParams().neighbours == 4


@pytest.mark.logic
def test_load_takes_pinned_files_only() -> None:
    """Init takes `stub`, or a URL pinned by its sha256 with its companion and dtype."""
    model = {"source": "url", "id": kb.PREMATCHED_MODEL, "identity": "0" * 64}
    for init in ({"model": model}, {"model": model, "dtype": "float32"}, {"stub": True, "model": model}, {"x": 1}, {}):
        with pytest.raises(ValueError):
            kv.load(init)


@pytest.mark.logic
def test_a_checkpoints_weights_are_named_for_transformers() -> None:
    """WavLM weights up to the matched layer have a place; later layers and the final norm have none."""
    assert networks.wavlm_name("encoder.layers.0.self_attn.grep_a") == "encoder.layers.0.attention.gru_rel_pos_const"
    assert networks.wavlm_name("encoder.layers.5.fc1.bias") == "encoder.layers.5.feed_forward.intermediate_dense.bias"
    assert networks.wavlm_name("encoder.layers.6.fc1.bias") is None
    assert networks.wavlm_name("encoder.layer_norm.weight") is None
    block = "feature_extractor.conv_layers.3"
    assert networks.wavlm_name(f"{block}.0.weight") == f"{block}.conv.weight"
    assert networks.wavlm_name(f"{block}.2.1.bias") == f"{block}.layer_norm.bias"
    assert networks.wavlm_name("layer_norm.weight") == "feature_projection.layer_norm.weight"


@pytest.mark.logic
def test_a_vocoders_weight_norms_are_folded_in() -> None:
    """The folded weight is `g * v / |v|` per output channel, and `ups` becomes `upsampler`."""
    v = torch.randn(3, 2, 5)
    held = {"ups.0.weight_g": torch.full((3, 1, 1), 2.0), "ups.0.weight_v": v, "lin_pre.bias": torch.zeros(2)}
    found = networks.vocoder_weights(held)
    assert set(found) == {"upsampler.0.weight", "lin_pre.bias"}
    assert torch.allclose(found["upsampler.0.weight"].flatten(1).norm(dim=1), torch.full((3,), 2.0))


@pytest.mark.contract
def test_task_takes_a_source_and_references_and_returns_converted() -> None:
    """`audio.convert_voice` reads one `Audio` and a list of `Audio`, and returns the `converted` one."""
    spec = REGISTRY.spec("audio.convert_voice")
    assert dict(spec.inputs) == {"source": "Audio", "references": "list[Audio]"}
    assert dict(spec.outputs) == {"converted": "Audio"}


@pytest.mark.contract
def test_backend_serves_both_vocoders_with_the_pinned_encoder() -> None:
    """One backend `knn-vc` on the host over both vocoders, each file pinned by the sha256 of the catalogue."""
    (spec,) = REGISTRY.backends("audio.convert_voice")
    assert spec.models == (kb.PREMATCHED_MODEL, kb.PLAIN_MODEL) and spec.env.kind == "host"
    assert spec.audio_channels == 1 and spec.audio_rate == kv.EXPECTED_RATE and spec.devices == ("cuda", "cpu")
    encoder = kb.ENCODER_PIN.removeprefix("url:").split("#sha256=")
    assert CATALOGUE.entry(encoder[0]).revision == encoder[1]
    assert CATALOGUE.default("audio.convert_voice").id == kb.PREMATCHED_MODEL


@pytest.mark.contract
def test_the_host_load_is_given_the_encoder() -> None:
    """The init of the host state, and of the state its spec rebuilds, names the backend's companion."""
    (spec,) = REGISTRY.backends("audio.convert_voice")
    env = EnvHandle(python="python", python_version="3", lock_sha=None, wheel_set=None, torch_index=None, lock=None)
    loader = Loader(spec, env, None, "cpu", ExecutionProfile.load())
    state = HostState.of_loader(loader)
    for each in (state, HostState.of(state.spec)):
        assert each.init["companions"]["encoder"]["id"] == kb.ENCODER_PIN.removeprefix("url:").split("#")[0]


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY)
        if name.startswith(("audio.convert_voice::", "knn-vc::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract, the worker running on its load stub."""
    case()
