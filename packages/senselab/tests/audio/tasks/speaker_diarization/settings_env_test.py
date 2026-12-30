"""Each setting of the diarizers changes what the real model says of a public recording of many people."""

from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
import soundfile
from senselab.audio.tasks.speaker_diarization import (
    pyannote_backend,  # noqa: F401 - declares the backend
    sortformer_backend,  # noqa: F401 - declares the backend
)
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import wire_form
from senselab_core.runtime.fetch import DataManifest, default_cache_root, fetch
from senselab_core.testing.workers import RealWorkers

MANIFEST = Path(__file__).resolve().parents[6] / "benchmarks" / "manifests" / "voxconverse-test-mirror.yaml"
SHARD, RECORDING = "test-00000-of-00011.parquet", "ralnu.wav"
"""A video of 175 s, whose reference has eight speakers of 1 to 56 s."""
VALUES = {
    "pyannote": {
        "evidence_weight": 0.02,
        "speaker_penalty": 0.1,
        "min_active_ratio": 0.05,
    },
    "sortformer": {"onset": 0.8, "offset": 0.2},
}
"""A value of each setting far from its default."""
CHUNKED = {"chunk_len": 6, "chunk_right_context": 0, "fifo_len": 188, "spkcache_len": 40}
"""The same for the settings only the streaming model reads."""
STREAMING = "nvidia/diar_streaming_sortformer_4spk-v2"
CASES = [
    pytest.param("pyannote", None, VALUES["pyannote"], id="pyannote"),
    pytest.param("sortformer", "nvidia/diar_sortformer_4spk-v1", VALUES["sortformer"], id="sortformer-v1"),
    pytest.param("sortformer", STREAMING, {**VALUES["sortformer"], **CHUNKED}, id="sortformer-v2"),
]


@pytest.mark.usecase
@pytest.mark.model
@pytest.mark.network
@pytest.mark.parametrize(("backend", "model", "values"), CASES)
def test_each_setting_changes_the_turns(
    real_worker: RealWorkers, backend: str, model: str | None, values: dict[str, float]
) -> None:
    """No setting is lost on its way to the model."""
    parquet = pytest.importorskip("pyarrow.parquet")
    path = fetch(DataManifest.load(MANIFEST), cache_root=default_cache_root())[SHARD]
    rows = parquet.ParquetFile(path).iter_batches(batch_size=1, columns=["audio"])
    sounds = (row["audio"] for batch in rows for row in batch.to_pylist())
    samples, rate = soundfile.read(BytesIO(next(s["bytes"] for s in sounds if s["path"] == RECORDING)), dtype="float32")
    item = {"id": "a", "inputs": {"audio": wire_form(Audio.from_array(samples[None], rate))}}
    worker = real_worker("audio.diarize", backend, model)
    [declared] = [b for b in REGISTRY.backends("audio.diarize") if b.name == backend]

    def turns(**given: float) -> tuple[Any, ...]:
        params = {
            "num_speakers": None,
            "min_speakers": None,
            "max_speakers": None,
            "backend_params": declared.params(**given).model_dump(),
        }
        [result] = worker.run([item], params)
        assert "outputs" in result, result.get("error")
        got = result["outputs"]["turns"]
        return tuple(tuple(got[column].tolist()) for column in ("start_ns", "end_ns", "label"))

    default = turns()
    without = [name for name, value in values.items() if turns(**{name: value}) == default]
    assert not without, f"these settings changed nothing: {without}"
