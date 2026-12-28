"""The length limit of `audio.embeddings` (`transformers`): from a measured memory profile and a worker's memory."""

from typing import Any

import numpy
import pytest
from senselab.audio.tasks.embeddings import memory
from senselab.audio.tasks.embeddings import transformers as tf
from senselab.audio.tasks.embeddings.common import State
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import wire_form
from senselab_worker.faults import ContentFault

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

RATE = 16_000
COST = memory.Cost(fixed_bytes=100, bytes_per_second=10.0)


def _item(seconds: float) -> dict[str, Any]:
    samples = (numpy.random.default_rng(0).standard_normal(round(seconds * RATE)) * 0.1).astype(numpy.float32)
    return {"id": "a", "inputs": {"audio": wire_form(Audio.from_array(samples[None, :], RATE))}}


def _encoder(costs: dict[str, memory.Cost] | None) -> tf.Encoder:
    torch.manual_seed(0)
    config = transformers.Wav2Vec2Config(
        hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=32,
        conv_dim=(16, 16, 16, 16, 16, 16, 16), conv_stride=(5, 2, 2, 2, 2, 2, 2),
        conv_kernel=(10, 3, 3, 3, 3, 2, 2), num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=2,
    )  # fmt: skip
    extractor = transformers.Wav2Vec2FeatureExtractor(sampling_rate=RATE, feature_size=1, do_normalize=True)
    return tf.Encoder(transformers.Wav2Vec2Model(config), extractor, "cpu", costs)


@pytest.mark.logic
def test_the_longest_item_is_the_longest_whose_cost_fits_the_pass_bytes() -> None:
    """At the limit the cost is within the bytes; one sample more is not."""
    limit = memory.limit_samples(COST, RATE, 1100)
    assert limit == 100 * RATE
    assert COST.fixed_bytes + COST.bytes_per_second * limit / RATE <= 1100
    assert COST.fixed_bytes + COST.bytes_per_second * (limit + 1) / RATE > 1100
    assert memory.limit_samples(COST, RATE, 50) == 0


@pytest.mark.logic
def test_the_limit_never_passes_the_longest_item_the_cost_was_measured_at() -> None:
    """A line is trusted over the lengths it was measured at; past them the limit stops, whatever the bytes allow."""
    measured = memory.Cost(fixed_bytes=100, bytes_per_second=10.0, measured=((50.0, 600), (80.0, 900)))
    assert memory.limit_samples(measured, RATE, 100_000) == 80 * RATE
    assert memory.limit_samples(measured, RATE, 700) == 60 * RATE
    assert memory.limit_samples(COST, RATE, 100_000) > 80 * RATE


@pytest.mark.logic
def test_an_encoder_limits_the_modes_it_has_a_cost_for_under_the_default_pass_bytes() -> None:
    """A mode without a cost is unlimited; a mode with one is limited to what the profile's pass bytes allow."""
    encoder = _encoder({"all": COST})
    encoder.profile = memory.MemoryProfile(default_pass_bytes=1100, costs={})
    assert encoder.max_samples("output") is None
    assert encoder.max_samples("all") == 100 * RATE


@pytest.mark.logic
def test_an_item_over_the_limit_of_its_mode_is_a_content_fault_for_the_default_mode_too() -> None:
    """With a cost for `output`, the one-vector path refuses a long item and names the limit; shorter items run."""
    encoder = _encoder({"output": memory.Cost(fixed_bytes=0, bytes_per_second=1.0)})
    encoder.profile = memory.MemoryProfile(default_pass_bytes=1, costs={})
    state = State(encoder, "tiny")
    params = {"layers": "output", "pool": "mean", "backend_params": {}}
    over, under = tf.handle(state, [_item(1.5), _item(0.5)], params)
    assert isinstance(over["error"], ContentFault) and "at most 1 s of audio" in str(over["error"])
    assert "outputs" in under


@pytest.mark.logic
def test_when_the_measured_range_binds_the_fault_says_the_cost_is_measured_to_it() -> None:
    """Past the longest measured length the fault names that length and says to split the audio, with no param."""
    measured = memory.Cost(fixed_bytes=0, bytes_per_second=1.0, measured=((0.5, 1), (1.0, 1)))
    encoder = _encoder({"all": measured})
    encoder.profile = memory.MemoryProfile(default_pass_bytes=10**9, costs={})
    [result] = tf.handle(State(encoder, "tiny"), [_item(1.5)], {"layers": "all", "pool": "mean", "backend_params": {}})
    message = str(result["error"])
    assert isinstance(result["error"], ContentFault)
    assert "the cost is measured to 1 s; split the audio" in message and "memory_bytes" not in message


@pytest.mark.logic
def test_the_backend_has_no_params_and_refuses_one() -> None:
    """A backend param is an unknown key: the limit comes from the profile alone, so no param splits the call key."""
    encoder = _encoder({"all": COST})
    with pytest.raises(ValueError, match="unknown backend params"):
        tf.handle(
            State(encoder, "tiny"),
            [_item(0.5)],
            {"layers": "all", "pool": "mean", "backend_params": {"memory_bytes": 1}},
        )
    (spec,) = [b for b in REGISTRY.backends("audio.embeddings") if b.name == "transformers"]
    assert not spec.params.model_fields


@pytest.mark.contract
def test_the_packaged_profile_covers_exactly_the_backends_models_with_costs_that_cover_their_measurements() -> None:
    """Each model has a cpu and a cuda entry whose line is above every measured point; the defaults are sane."""
    (spec,) = [b for b in REGISTRY.backends("audio.embeddings") if b.name == "transformers"]
    profile = memory.memory_profile()
    assert set(profile.costs) == set(spec.models)
    assert profile.default_pass_bytes > 0
    for model, devices in profile.costs.items():
        assert set(devices) == {"cpu", "cuda"}, model
        for device, modes in devices.items():
            assert "all" in modes, (model, device)
            for layers, cost in modes.items():
                assert cost.bytes_per_second > 0 and cost.fixed_bytes >= 0, (model, device, layers)
                assert cost.measured, (model, device, layers)
                for seconds, peak in cost.measured:
                    line = cost.fixed_bytes + cost.bytes_per_second * seconds
                    assert peak <= line + 1e-6, (model, device, layers, seconds)  # invariant: float error


@pytest.mark.contract
def test_the_backend_declares_the_memory_profile_as_a_data_source() -> None:
    """The profile file is a declared data source of the backend."""
    (spec,) = [b for b in REGISTRY.backends("audio.embeddings") if b.name == "transformers"]
    assert "data/embedding_memory.yaml" in spec.data_sources
