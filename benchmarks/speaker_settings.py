"""What each setting of `audio.diarize` does to the speakers found in three public recordings.

    python benchmarks/speaker_settings.py [--profile FILE] [--recordings ralnu.wav] [--defaults-only]

It downloads a part of VoxConverse (527 MB) to the data cache, and the models, whose terms you must have accepted. Use a
GPU: a CPU takes about a minute for each run. `--profile FILE` is an execution profile, which says where the tools'
environments are built. The last column is equal for equal turns.
"""

import argparse
import hashlib
from collections.abc import Iterator, Mapping
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy
import pyarrow.parquet
import soundfile
from senselab._api.packaged import CATALOGUE
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio
from senselab_core.runtime.fetch import DataManifest, default_cache_root, fetch
from senselab_core.runtime.profiles import ExecutionProfile

import senselab as sl

MANIFEST = Path(__file__).resolve().parent / "manifests" / "voxconverse-test-mirror.yaml"
RECORDINGS = ("ralnu.wav", "xmyyy.wav", "ytmef.wav")
MODELS = {"pyannote": "pyannote/speaker-diarization-community-1", "sortformer": "nvidia/diar_sortformer_4spk-v1"}
GIVEN: dict[str, list[dict[str, float]]] = {
    "pyannote": [
        *({"evidence_weight": value} for value in (0.02, 0.04, 0.15, 0.4)),
        *({"speaker_penalty": value} for value in (0.1, 0.4, 2.0, 10.0)),
        *({"min_active_ratio": value} for value in (0.01, 0.05, 0.1, 0.4, 0.6)),
    ],
    "sortformer": [
        {"onset": 0.2, "offset": 0.2},
        {"onset": 0.5, "offset": 0.2},
        {"onset": 0.8, "offset": 0.5},
        {"onset": 0.8, "offset": 0.8},
    ],
}
"""The settings of each run beside the one with none."""


def recordings(names: list[str]) -> Iterator[tuple[str, int, Audio]]:
    """Give the name, the number of speakers in the reference, and the sound of each recording of `names`."""
    [path] = fetch(DataManifest.load(MANIFEST), cache_root=default_cache_root()).values()
    for batch in pyarrow.parquet.ParquetFile(path).iter_batches(batch_size=1, columns=["audio", "speakers"]):
        for row in batch.to_pylist():
            if row["audio"]["path"] in names:
                samples, rate = soundfile.read(BytesIO(row["audio"]["bytes"]), dtype="float32")
                yield row["audio"]["path"], len(set(row["speakers"])), Audio.from_array(samples[None], rate)


def described(audio: Audio, backend: str, given: Mapping[str, float]) -> str:
    """Return the number of speakers, their seconds of speech, and the digest of the turns, as cells of a table."""
    params: dict[str, Any] = {"backend_params": {backend: dict(given)}} if given else {}
    model = f"{MODELS[backend]}@{CATALOGUE.entry(MODELS[backend]).revision}"
    turns = sl.audio.diarize(audio, model=model, **params).outputs["turns"]
    if not isinstance(turns, Intervals):
        raise TypeError(f"the turns are {type(turns).__name__}, not Intervals")
    start, end, label = (numpy.asarray(column) for column in (turns.start_ns, turns.end_ns, turns.label))
    each = sorted((float((end - start)[label == who].sum()) / 1e9 for who in numpy.unique(label)), reverse=True)
    digest = hashlib.sha256(repr((start.tolist(), end.tolist(), label.tolist())).encode()).hexdigest()[:8]
    return f"{len(each)} | {sum(each):.1f} | {', '.join(f'{s:.1f}' for s in each)} | {digest}"


def main() -> None:
    """Print a row for each recording, backend, setting, and value."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--recordings", nargs="+", default=list(RECORDINGS))
    parser.add_argument("--defaults-only", action="store_true", help="run without any setting alone")
    args = parser.parse_args()
    profile = ExecutionProfile.load(args.profile) if args.profile else None
    config = sl.RunConfig(licenses=sl.LicensePolicy(accept=frozenset(MODELS.values())))
    print("| recording (speakers) | backend | setting | speakers | speech, s | of each, s | turns |\n|" + "---|" * 7)
    with sl.use(execution=profile, config=config):
        for name, speakers, audio in recordings(args.recordings):
            for backend, settings in GIVEN.items():
                for given in ({}, *([] if args.defaults_only else settings)):
                    said = " ".join(f"{s} {v:g}" for s, v in given.items()) or "defaults"
                    print(
                        f"| {name} ({speakers}) | {backend} | {said} | {described(audio, backend, given)} |", flush=True
                    )


if __name__ == "__main__":
    main()
