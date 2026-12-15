"""`audio.embeddings` (`transformers`) against 1.x `extract_ssl_embeddings_from_audios` on LibriSpeech utterances."""

import json
import os
import subprocess
from collections.abc import Callable
from pathlib import Path

import numpy
import pytest
from senselab._api.packaged import CATALOGUE
from senselab.audio.tasks.embeddings import transformers as tf
from senselab_core.kernel.results import Embedding
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.compare import RunConfigFile
from senselab_core.runtime.fetch import DataManifest, default_cache_root, fetch
from senselab_core.testing.consolidation import load_inventory

torch = pytest.importorskip("torch")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
MEMBERS = HERE.parents[2] / "consolidation" / "members.yaml"
LIBRISPEECH = ROOT / "benchmarks" / "manifests" / "librispeech-test-clean.yaml"
GENERATOR = ROOT / "benchmarks" / "ssl_embeddings_golden_1x.py"
UTTERANCES = 3
"""How many LibriSpeech utterances the parity run compares."""
DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
ONE_X_PYTHON = {
    tf.WAV2VEC2_MODEL: "SSL_EMBEDDINGS_1X_PYTHON",
    tf.WHISPER_MODEL: "SSL_EMBEDDINGS_1X_WHISPER_PYTHON",
}
"""The variable naming the interpreter of the synced 1.x checkout that runs each model: `alpha`, and the head of the
pull request that makes 1.x run a Whisper-style model's encoder only."""


@pytest.mark.usecase
@pytest.mark.model
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("model", list(ONE_X_PYTHON))
def test_member_ssl_embeddings_parity(
    model: str, device: str, tmp_path: Path, record_property: Callable[[str, object], None]
) -> None:
    """The vector is the time mean of the output layer 1.x returns, on each device, within the run config's threshold.

    1.x gives every layer's frames of the item. `extract_ssl_embeddings` is the member this reduces: its last layer's
    mean over frames is the one vector `audio.embeddings` returns, and its frame count is the frame count here.
    """
    python = os.environ.get(ONE_X_PYTHON[model])
    assert python, f"set {ONE_X_PYTHON[model]} to the interpreter of a synced 1.x checkout"
    (member,) = [m for g in load_inventory(MEMBERS).groups for m in g.members if m.name == "extract_ssl_embeddings"]
    assert (member.task, member.backend) == ("audio.embeddings", "transformers")
    entry = CATALOGUE.entry(model)
    archive = fetch(DataManifest.load(LIBRISPEECH), cache_root=default_cache_root())["test-clean.tar.gz"]
    reference = tmp_path / "reference.json"
    subprocess.run(  # noqa: S603 - the 1.x interpreter and our generator, both named by the run
        [python, str(GENERATOR), str(reference), str(archive), str(UTTERANCES), model, entry.revision, device],
        check=True,
    )
    golden = json.loads(reference.read_text())
    assert golden["dtype"] == "torch.float32"
    items = golden["items"]
    assert len(items) == UTTERANCES
    state = tf.load({"model": {"source": "hf", "id": model, "identity": entry.revision}, "device": device})
    bound = RunConfigFile.load().thresholds.by_name["embedding"]
    worst_abs = worst_rel = 0.0
    for item in items:
        samples = numpy.frombuffer(bytes.fromhex(item["samples"]), dtype="<f8").astype(numpy.float32)
        assert state.model.states(samples).shape[0] == item["frames"], item["id"]
        [result] = tf.handle(
            state,
            [{"id": item["id"], "inputs": {"audio": wire_form(Audio.from_array(samples[None, :], tf.EXPECTED_RATE))}}],
            {"backend_params": {}},
        )
        got = from_wire_form(result["outputs"]["embedding"])
        assert isinstance(got, Embedding)
        expected = numpy.frombuffer(bytes.fromhex(item["vector"]), dtype="<f8")
        worst_abs = max(worst_abs, float(numpy.abs(got.vector - expected).max()))
        worst_rel = max(worst_rel, float((numpy.abs(got.vector - expected) / numpy.abs(expected)).max()))
        assert numpy.isclose(got.vector, expected, rtol=bound.rtol, atol=bound.atol).all(), item["id"]
    record_property("max_abs_difference", worst_abs)
    record_property("max_rel_difference", worst_rel)
    print(f"parity {model} {device}: max abs {worst_abs:.3e}, max rel {worst_rel:.3e}")
