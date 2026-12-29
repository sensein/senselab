"""Each setting of the diarizers changes what the real model says of a public recording of many people."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy
import pyarrow.parquet
import pytest
import soundfile
from senselab.audio.tasks.speaker_diarization import (
    pyannote_backend,  # noqa: F401 - declares the backend
    sortformer_backend,  # noqa: F401 - declares the backend
)
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import wire_form
from senselab_core.runtime.fetch import DataManifest, default_cache_root, fetch
from senselab_core.testing.workers import RealWorkers

MANIFEST = Path(__file__).resolve().parents[6] / "benchmarks" / "manifests" / "voxconverse-test-mirror.yaml"
SHARD, RECORDING = "test-00000-of-00011.parquet", "ralnu.wav"
"""A video of 175 s, whose reference has eight speakers of 1 to 56 s."""
VALUES: dict[str, dict[str, tuple[float, float]]] = {
    "pyannote": {
        "clustering_threshold": (0.4, 0.9),
        "evidence_weight": (0.02, 0.4),
        "speaker_penalty": (0.1, 10.0),
        "min_active_ratio": (0.05, 0.6),
    },
    "sortformer": {"onset": (0.2, 0.8), "offset": (0.2, 0.8)},
}
"""Two values of each setting, on either side of its default."""


@pytest.mark.usecase
@pytest.mark.model
@pytest.mark.network
@pytest.mark.parametrize("backend", list(VALUES))
def test_each_setting_changes_the_turns(real_worker: RealWorkers, backend: str) -> None:
    """One value of each setting at least gives other turns than the default; the table is printed."""
    path = fetch(DataManifest.load(MANIFEST), cache_root=default_cache_root())[SHARD]
    rows = pyarrow.parquet.ParquetFile(path).iter_batches(batch_size=1, columns=["audio"])
    sounds = (row["audio"] for batch in rows for row in batch.to_pylist())
    samples, rate = soundfile.read(BytesIO(next(s["bytes"] for s in sounds if s["path"] == RECORDING)), dtype="float32")
    item = {"id": "a", "inputs": {"audio": wire_form(Audio.from_array(samples[None], rate))}}
    worker = real_worker("audio.diarize", backend)

    def turns(**given: float) -> tuple[Any, ...]:
        params = {"num_speakers": None, "min_speakers": None, "max_speakers": None, "backend_params": given}
        [result] = worker.run([item], params)
        assert "outputs" in result, result.get("error")
        got = result["outputs"]["turns"]
        said = [int((got["end_ns"] - got["start_ns"])[got["label"] == who].sum()) for who in numpy.unique(got["label"])]
        seconds = " ".join(f"{ns / 1e9:.1f}" for ns in sorted(said, reverse=True))
        counts = [note["counts"] for note in result.get("notes", [])]
        found = tuple(tuple(got[column].tolist()) for column in ("start_ns", "end_ns", "label"))
        same = sha256(repr(found).encode()).hexdigest()[:8]
        print(
            f"| {backend} {given or 'defaults'} | {len(said)} | {sum(said) / 1e9:.1f} | {seconds} | {counts} | {same} |"
        )
        return found

    default, without = turns(), []
    for name, values in VALUES[backend].items():
        if all(turns(**{name: value}) == default for value in values):
            without.append(name)
    assert not without, f"these settings changed nothing: {without}"
