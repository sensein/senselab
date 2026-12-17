"""`audio.voice_features` against 1.x on LibriSpeech utterances: the 1.x side runs in a synced 1.x checkout."""

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy
import pytest
from senselab.audio.tasks.voice_features import common
from senselab.audio.tasks.voice_features import praat as pr
from senselab_core.kernel.signals import IrregularGroup
from senselab_core.runtime.fetch import DataManifest, default_cache_root, fetch
from senselab_core.testing.workers import RealWorkers
from voice_features_test import (
    _audio,
    _intervals,
    _irregular,
    _ported,
    _real,
    _recording,
    golden_array,
)

HERE = Path(__file__).resolve().parent
LIBRISPEECH = HERE.parents[5] / "benchmarks" / "manifests" / "librispeech-test-clean.yaml"
GENERATOR = HERE.parents[5] / "benchmarks" / "voice_features_golden_1x.py"
UTTERANCES = 3
"""How many LibriSpeech utterances the parity run compares."""
PASS_2 = _ported(list(pr.SUMMARY))
"""The Praat features that follow the f0 range, which 1.x gives over the range it is handed."""


def _generate(python: str, checkout: str, out: Path, archive: Path, *ranges: Path) -> list[dict[str, Any]]:
    subprocess.run(  # noqa: S603 - the 1.x interpreter and our generator, both named by the run
        [python, str(GENERATOR), checkout, str(out), str(archive), str(UTTERANCES), *map(str, ranges)], check=True
    )
    items: list[dict[str, Any]] = json.loads(out.read_text())["items"]
    assert len(items) == UTTERANCES
    return items


@pytest.mark.usecase
def test_member_features_librispeech_parity(real_worker: RealWorkers, tmp_path: Path) -> None:
    """On the first LibriSpeech utterances 2.x's Praat measures equal 1.x's pass 2 over the range 2.x derived from FCPE.

    The range comes from FCPE's voiced f0; 1.x, run in a 1.x env, measures over it, and every Praat summary feature and
    the hnr track equal 1.x's. `VOICE_FEATURES_1X_PYTHON` is the interpreter of a synced 1.x checkout and
    `VOICE_FEATURES_1X_CHECKOUT` its root.
    """
    python, checkout = os.environ.get("VOICE_FEATURES_1X_PYTHON"), os.environ.get("VOICE_FEATURES_1X_CHECKOUT")
    assert python and checkout, "set VOICE_FEATURES_1X_PYTHON and VOICE_FEATURES_1X_CHECKOUT to a synced 1.x checkout"
    archive = fetch(DataManifest.load(LIBRISPEECH), cache_root=default_cache_root())["test-clean.tar.gz"]
    items = _generate(python, checkout, tmp_path / "reference.json", archive)
    derived = {}
    for item in items:
        audio = _audio(golden_array(item["samples"]).astype(numpy.float32))
        summary = _intervals(_real(real_worker, "praat", audio)["features"])
        assert summary.values is not None
        got = dict(zip(summary.value_names, summary.values[0].tolist(), strict=True))
        assert got["pitch_range_from_fcpe"] == 1.0
        derived[item["id"]] = [got["pitch_floor"], got["pitch_ceiling"]]
    ranges = tmp_path / "ranges.json"
    ranges.write_text(json.dumps(derived))
    for item in _generate(python, checkout, tmp_path / "ranged.json", archive, ranges):
        audio = _audio(golden_array(item["samples"]).astype(numpy.float32))
        summary = _intervals(_real(real_worker, "praat", audio)["features"])
        assert summary.values is not None
        got = dict(zip(summary.value_names, summary.values[0].tolist(), strict=True))
        ranged = item["ranged"]["summary"]
        shared = [f for f in PASS_2 if f in ranged]
        assert set(shared) == set(PASS_2), sorted(set(PASS_2) - set(shared))
        assert {f: got[f] for f in shared} == pytest.approx({f: ranged[f] for f in shared}, rel=1e-9, nan_ok=True)
        track = _irregular(
            _recording(_real(real_worker, "praat", audio, output="track", features=["hnr_db"])["tracks"]), "hnr"
        )
        assert _same_hnr(track, item["ranged"]["tracks"]), item["id"]


def _same_hnr(group: IrregularGroup, tracks: dict[str, str]) -> bool:
    """Whether 2.x's hnr track over its derived range has 1.x's frame times and values over that range."""
    times = [common.ns_of(float(t)) for t in golden_array(tracks["hnr_times"])]
    reference = numpy.where(
        golden_array(tracks["hnr_db"]) == pr.HNR_UNDEFINED_DB, numpy.nan, golden_array(tracks["hnr_db"])
    )
    return group.timestamps_ns.tolist() == times and bool(numpy.array_equal(group.data[0], reference, equal_nan=True))
