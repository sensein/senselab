"""`audio.embeddings` (`transformers`) against 1.x `extract_ssl_embeddings_from_audios` on LibriSpeech utterances."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy
import pytest
from senselab._api.packaged import CATALOGUE
from senselab.audio.tasks.embeddings import transformers as tf
from senselab.audio.tasks.embeddings.common import State
from senselab_core.kernel.results import Embedding, LayerEmbeddings
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.compare import RunConfigFile
from senselab_core.runtime.fetch import DataManifest, default_cache_root, fetch
from senselab_core.testing.consolidation import load_inventory
from senselab_core.testing.golden import check_resolved, reference_python, run_golden

torch = pytest.importorskip("torch")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
MEMBERS = HERE.parents[2] / "consolidation" / "members.yaml"
LIBRISPEECH = ROOT / "benchmarks" / "manifests" / "librispeech-test-clean.yaml"
GENERATOR = ROOT / "benchmarks" / "ssl_embeddings_golden_1x.py"
UTTERANCES = 3
"""How many LibriSpeech utterances the parity run compares."""
DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
ONE_X = {
    tf.WAV2VEC2_MODEL: ("SSL_EMBEDDINGS_1X_PYTHON", "c4bb902b71725dd758dfad92b9f6fc182c71fef6"),
    tf.WHISPER_MODEL: ("SSL_EMBEDDINGS_1X_WHISPER_PYTHON", "e785d91580676a880976f6461ceaa4505d4952d2"),
}
"""Per model, the variable naming the interpreter of the synced 1.x checkout that runs it and that checkout's commit:
`alpha`, and the head of the pull request that makes 1.x run a Whisper-style model's encoder only."""
ONE_X_MODULE = "senselab.audio.tasks.ssl_embeddings"


def _golden(model: str, device: str, tmp_path: Path) -> dict[str, Any]:
    """Return the 1.x record of the first utterances on `device`, its model resolved to the pin and loaded float32."""
    variable, commit = ONE_X[model]
    python = reference_python(variable, commit, ONE_X_MODULE)
    revision = CATALOGUE.entry(model).revision
    archive = fetch(DataManifest.load(LIBRISPEECH), cache_root=default_cache_root())["test-clean.tar.gz"]
    golden = run_golden(
        python, GENERATOR, archive, UTTERANCES, tmp_path / "reference.json", model, revision, device, device=device
    )
    check_resolved(golden, {model: revision})
    assert golden["dtype"] == "torch.float32" and golden["device"] == device
    assert golden["tf32"] == {"cudnn": False, "matmul": False}, "1.x ran with TF32 on"
    assert "allow_tf32" in golden["quirks_disabled"].split(","), "speechbrain left TF32 on"
    return golden


def _samples(item: dict[str, Any]) -> numpy.ndarray:
    return numpy.frombuffer(bytes.fromhex(item["samples"]), dtype="<f8").astype(numpy.float32)


def _loaded(model: str, device: str) -> State:
    return tf.load(
        {
            "model": {"source": "hf", "id": model, "identity": CATALOGUE.entry(model).revision},
            "device": device,
            "dtype": "float32",
        }
    )


def _result(state: State, item: dict[str, Any], **params: str) -> dict[str, Any]:
    wire = {
        "id": item["id"],
        "inputs": {"audio": wire_form(Audio.from_array(_samples(item)[None, :], tf.EXPECTED_RATE))},
    }
    [result] = tf.handle(state, [wire], {"layers": "output", "pool": "mean", **params, "backend_params": {}})
    assert "outputs" in result, result
    outputs: dict[str, Any] = result["outputs"]
    return outputs


@pytest.mark.usecase
@pytest.mark.model
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("model", list(ONE_X))
def test_member_ssl_embeddings_parity(
    model: str, device: str, tmp_path: Path, record_property: Callable[[str, object], None]
) -> None:
    """The vector is the time mean of 1.x's output layer, on each device, within the run config's threshold."""
    golden = _golden(model, device, tmp_path)
    bound = RunConfigFile.load().thresholds.by_name["embedding"]
    state, worst_abs, worst_rel = _loaded(model, device), 0.0, 0.0
    for item in golden["items"]:
        got = from_wire_form(_result(state, item)["embedding"])
        assert isinstance(got, Embedding)
        expected = numpy.frombuffer(bytes.fromhex(item["vector"]), dtype="<f8")
        worst_abs = max(worst_abs, float(numpy.abs(got.vector - expected).max()))
        worst_rel = max(worst_rel, float((numpy.abs(got.vector - expected) / numpy.abs(expected)).max()))
        assert numpy.isclose(got.vector, expected, rtol=bound.rtol, atol=bound.atol).all(), item["id"]
    record_property("max_abs_difference", worst_abs)
    record_property("max_rel_difference", worst_rel)
    print(f"parity {model} {device}: max abs {worst_abs:.3e}, max rel {worst_rel:.3e}")


@pytest.mark.usecase
@pytest.mark.model
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("model", list(ONE_X))
def test_member_extract_ssl_embeddings_parity(
    model: str, device: str, tmp_path: Path, record_property: Callable[[str, object], None]
) -> None:
    """Every hidden layer at every frame equals 1.x's `(layers, frames, hidden)` tensor, float32 against float32.

    The 2.x frames are 1.x's, the layer indices are `0..N`, and the frame grid is the model's step in exact ns.
    """
    (member,) = [m for g in load_inventory(MEMBERS).groups for m in g.members if m.name == "extract_ssl_embeddings"]
    assert (member.task, member.backend, member.params) == (
        "audio.embeddings",
        "transformers",
        {"layers": "all", "pool": "none"},
    )
    golden = _golden(model, device, tmp_path)
    bound = RunConfigFile.load().thresholds.by_name["embedding"]
    state, worst = _loaded(model, device), numpy.zeros(0)
    for item in golden["items"]:
        got = from_wire_form(_result(state, item, layers="all", pool="none")["layer_embeddings"])
        assert isinstance(got, LayerEmbeddings)
        assert item["states_dtype"] == "torch.float32" and got.states.dtype == numpy.float32
        expected = numpy.load(tmp_path / item["states_file"], mmap_mode="r")
        assert got.states.shape == expected.shape and got.states.shape[1] == item["frames"], item["id"]
        assert got.layers == tuple(range(expected.shape[0])) and got.time_step_ns == got.start_ns[1] - got.start_ns[0]
        per_layer = numpy.abs(got.states - expected).max(axis=(1, 2))
        worst = per_layer if worst.size == 0 else numpy.maximum(worst, per_layer)
        agree = numpy.isclose(got.states, expected, rtol=bound.rtol, atol=bound.atol).all()
        scale = numpy.abs(expected).max(axis=(1, 2))
        assert agree, (
            f"{item['id']}: max abs difference by layer {numpy.round(per_layer, 6).tolist()}, "
            f"largest magnitude by layer {numpy.round(scale, 3).tolist()}"
        )
    record_property("max_abs_difference", float(worst.max()))
    record_property("max_abs_difference_layer", int(worst.argmax()))
    print(f"all-layers parity {model} {device}: max abs {worst.max():.3e} at layer {worst.argmax()} of {worst.size}")
