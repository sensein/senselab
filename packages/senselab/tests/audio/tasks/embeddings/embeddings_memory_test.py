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
def test_the_pass_bytes_are_the_default_or_the_memory_less_weights_times_the_headroom() -> None:
    """No worker memory takes the default; a given memory gives `(memory - weights) * headroom`, at least 0."""
    profile = memory.MemoryProfile(default_pass_bytes=1000, headroom=0.5, costs={})
    assert memory.pass_bytes(profile, None, weights_bytes=300) == 1000
    assert memory.pass_bytes(profile, 2300, weights_bytes=300) == 1000
    assert memory.pass_bytes(profile, 4300, weights_bytes=300) == 2000
    assert memory.pass_bytes(profile, 200, weights_bytes=300) == 0


@pytest.mark.logic
def test_an_encoder_limits_the_modes_it_has_a_cost_for_and_follows_the_memory_it_is_given() -> None:
    """A mode without a cost is unlimited; the limit grows with the worker's memory."""
    encoder = _encoder({"all": COST})
    weights = tf.state_bytes(State(encoder, "tiny"))
    assert encoder.max_samples("output", None) is None
    small, large = encoder.max_samples("all", weights + 10_000), encoder.max_samples("all", weights + 40_000)
    assert small is not None and large is not None and 0 < small < large


@pytest.mark.logic
def test_an_item_over_the_limit_of_its_mode_is_a_content_fault_for_the_default_mode_too() -> None:
    """With a cost for `output`, the one-vector path refuses a long item and names the limit; shorter items run."""
    encoder = _encoder({"output": memory.Cost(fixed_bytes=0, bytes_per_second=1.0), "all": COST})
    state = State(encoder, "tiny")
    weights = tf.state_bytes(state)
    # One second of audio is the limit of `output` under this worker memory (headroom 1 in the test profile).
    encoder.profile = memory.MemoryProfile(default_pass_bytes=1, headroom=1.0, costs={})
    params = {"layers": "output", "pool": "mean", "backend_params": {"memory_bytes": weights + 1}}
    over, under = tf.handle(state, [_item(1.5), _item(0.5)], params)
    assert isinstance(over["error"], ContentFault) and "1000000000 ns" in str(over["error"])
    assert "outputs" in under


@pytest.mark.logic
def test_the_backend_param_raises_the_limit_and_is_validated() -> None:
    """`memory_bytes` lets a longer item through; a non-positive or unknown backend param is refused."""
    encoder = _encoder({"all": memory.Cost(fixed_bytes=0, bytes_per_second=1.0)})
    encoder.profile = memory.MemoryProfile(default_pass_bytes=1, headroom=1.0, costs={})
    state = State(encoder, "tiny")
    weights = tf.state_bytes(state)
    base = {"layers": "all", "pool": "mean"}
    [refused] = tf.handle(state, [_item(1.5)], {**base, "backend_params": {}})
    [allowed] = tf.handle(state, [_item(1.5)], {**base, "backend_params": {"memory_bytes": weights + 2}})
    assert isinstance(refused["error"], ContentFault) and "outputs" in allowed
    for bad in ({"memory_bytes": 0}, {"memory_bytes": -5}, {"memory": 1}):
        with pytest.raises(ValueError, match="memory"):
            tf.handle(state, [_item(0.5)], {**base, "backend_params": bad})


@pytest.mark.contract
def test_the_packaged_profile_covers_exactly_the_backends_models_with_costs_that_cover_their_measurements() -> None:
    """Each model has a cpu and a cuda entry whose line is above every measured point; the defaults are sane."""
    (spec,) = [b for b in REGISTRY.backends("audio.embeddings") if b.name == "transformers"]
    profile = memory.memory_profile()
    assert set(profile.costs) == set(spec.models)
    assert profile.default_pass_bytes > 0 and 0 < profile.headroom <= 1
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
def test_the_backend_declares_the_memory_profile_as_a_data_source_and_the_param() -> None:
    """The profile file is a declared data source of the backend, and `memory_bytes` is its one backend param."""
    (spec,) = [b for b in REGISTRY.backends("audio.embeddings") if b.name == "transformers"]
    assert "data/embedding_memory.yaml" in spec.data_sources
    assert set(spec.params.model_fields) == {"memory_bytes"}
