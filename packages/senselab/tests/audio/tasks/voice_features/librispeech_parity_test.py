"""`audio.voice_features` against 1.x on LibriSpeech utterances: the 1.x side runs in a synced 1.x checkout."""

import json
import os
import subprocess
from pathlib import Path

import numpy
import pytest
from senselab.audio.tasks.voice_features import common
from senselab.audio.tasks.voice_features import praat as pr
from senselab_core.runtime.fetch import DataManifest, default_cache_root, fetch
from senselab_core.testing.workers import RealWorkers
from voice_features_test import _audio, _group, _intervals, _real, golden_array

HERE = Path(__file__).resolve().parent
LIBRISPEECH = HERE.parents[5] / "benchmarks" / "manifests" / "librispeech-test-clean.yaml"
GENERATOR = HERE.parents[5] / "benchmarks" / "voice_features_golden_1x.py"
UTTERANCES = 3
"""How many LibriSpeech utterances the parity run compares."""
HOP = 0.005
TRACKS = [("f0_hz", "f0_times"), ("f0_strength", "f0_times"), ("hnr_db", "hnr_times")] + [
    (f"{p}{k}_hz", "formant_times") for p in ("f", "b") for k in range(1, 5)
]
"""Each track and the frame times 1.x gives it."""


@pytest.mark.usecase
def test_member_features_librispeech_parity(real_worker: RealWorkers, tmp_path: Path) -> None:
    """On the first LibriSpeech utterances, every summary feature and track equals 1.x's, run in a 1.x env.

    `VOICE_FEATURES_1X_PYTHON` is the interpreter of a synced 1.x checkout and `VOICE_FEATURES_1X_CHECKOUT` its root.
    """
    python, checkout = os.environ.get("VOICE_FEATURES_1X_PYTHON"), os.environ.get("VOICE_FEATURES_1X_CHECKOUT")
    assert python and checkout, "set VOICE_FEATURES_1X_PYTHON and VOICE_FEATURES_1X_CHECKOUT to a synced 1.x checkout"
    archive = fetch(DataManifest.load(LIBRISPEECH), cache_root=default_cache_root())["test-clean.tar.gz"]
    reference = tmp_path / "reference.json"
    subprocess.run(  # noqa: S603 - the 1.x interpreter and our generator, both named by the run
        [python, str(GENERATOR), checkout, str(reference), str(archive), str(UTTERANCES)], check=True
    )
    items = json.loads(reference.read_text())["items"]
    assert len(items) == UTTERANCES
    for item in items:
        samples = golden_array(item["samples"]).astype(numpy.float32)
        audio = _audio(samples)
        summary = _intervals(_real(real_worker, "praat", audio)["features"])
        assert summary.values is not None
        got = dict(zip(summary.value_names, summary.values[0].tolist(), strict=True))
        assert got == pytest.approx({f: item["summary"][f] for f in pr.SUMMARY}, rel=1e-9), item["id"]
        count = common.grid_length(samples.size, 16000.0, HOP)
        for name, frames in TRACKS:
            track = _group(_real(real_worker, "praat", audio, output="track", features=[name])["tracks"][0])
            assert track.data is not None
            want = common.on_grid(
                golden_array(item["tracks"][frames]),
                numpy.nan_to_num(golden_array(item["tracks"][name]), nan=0.0),
                HOP,
                count,
            )
            assert numpy.array_equal(track.data[0], want.astype(numpy.float32)), (item["id"], name)
