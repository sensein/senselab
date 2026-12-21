"""Write the 1.x speaker enrolment, verification and centred cosine, the goldens C-10 and C-19 meet.

Usage, in the environment of a synced 1.x checkout::

    python benchmarks/speaker_enrollment_golden_1x.py OUT.json ARCHIVE SPEAKERS PER_SPEAKER MODEL REVISION DEVICE

The first `PER_SPEAKER` utterances of each of the first `SPEAKERS` speakers of the LibriSpeech tarball `ARCHIVE` are the
record's `items`, one per speaker. Each holds its utterances' 16 kHz samples and per-window embeddings (the vectors
`extract_per_window_embeddings` gives on its grid), and the centroid `estimate_speaker_embedding_from_audios` returns
for the default aggregator and, through `describe_embedding_distribution` on the same windows, the other two,
as the hex of little-endian float64 so every digit survives. `pairs` hold `verify_speaker`'s score and the two
embeddings it compared (as one batch) for pairs of utterances cropped to the shortest utterance's whole seconds, so
no pair is padded. `contaminated` holds the centroid with `reject_contamination` of the last speaker's utterances
and the second speaker's first `INTRUDER_UTTERANCES`. `centred` holds HeAR-sized vectors and the
`centred_cosine_similarity` of them against their mean.

1.x loads the model by its `main` ref, so the run gets a job-private Hugging Face home whose `main` of `MODEL` is
`REVISION` and which holds that snapshot alone. The run has TF32 off: 1.x's speechbrain turns it on at import unless its
`allow_tf32` quirk is disabled, so the quirk is disabled before any import and the flags are cleared after them.
"""

import argparse
import itertools
import json
import os
from pathlib import Path
from typing import Any

QUIRKS = "SB_DISABLE_QUIRKS"
os.environ[QUIRKS] = ",".join(filter(None, [os.environ.get(QUIRKS), "allow_tf32"]))

import numpy  # noqa: E402 - after the quirk is disabled
import torch  # noqa: E402
from golden_1x import (  # noqa: E402
    RATE,
    bind_private_hf_home,
    hex_of,
    require_worker_device,
    utterances_by_speaker,
)

AGGREGATORS = ("spherical_mean", "trimmed_mean", "medoid")
HEAR_DIM = 512
"""The size 1.x's `centred_cosine_similarity` accepts."""
INTRUDER_UTTERANCES = 2
"""How many utterances of a second speaker join the last speaker's, enough for 1.x to split them off."""
CENTRED_VECTORS = 6
"""How many vectors the centred cosine is taken over."""
CENTRED_SHARED = 5.0
"""The scale of the component every centred-cosine vector shares, so the centring matters."""


def _speaker(
    name: str, utterances: list[tuple[str, numpy.ndarray]], model: str, revision: str, device: str
) -> dict[str, Any]:
    from senselab.audio.tasks.speaker_embeddings.windowing import extract_per_window_embeddings  # noqa: PLC0415 - 1.x

    from senselab.audio.data_structures import Audio  # noqa: PLC0415 - 1.x
    from senselab.audio.tasks.speaker_embeddings.api import (  # noqa: PLC0415 - 1.x
        PROFILE_HOP_S,
        PROFILE_WINDOW_S,
        estimate_speaker_embedding_from_audios,
    )
    from senselab.utils.data_structures import DeviceType  # noqa: PLC0415 - 1.x
    from senselab.utils.tasks.embedding_distribution import describe_embedding_distribution  # noqa: PLC0415 - 1.x

    audios = [Audio(waveform=torch.from_numpy(s)[None, :], sampling_rate=RATE) for _, s in utterances]
    assert all(len(s) >= PROFILE_WINDOW_S * RATE for _, s in utterances), "an utterance is shorter than one window"
    found = estimate_speaker_embedding_from_audios(
        audios, device=DeviceType(device), file_ids=[n for n, _ in utterances]
    )
    centroids, sha = {AGGREGATORS[0]: hex_of(found.vector)}, found.provenance.model_commit_sha
    items = []
    for (utterance, samples), audio in zip(utterances, audios, strict=True):
        windows = extract_per_window_embeddings(
            audio=audio,
            models=[model],
            window_s=PROFILE_WINDOW_S,
            hop_s=PROFILE_HOP_S,
            device=DeviceType(device),
            revision=revision,
        )[model]
        items.append(
            {
                "id": utterance,
                "samples": hex_of(samples),
                "windows": [{"start_s": w.start_s, "end_s": w.end_s, "vector": hex_of(w.vector)} for w in windows],
            }
        )
    pooled = numpy.vstack([_floats(w["vector"]) for i in items for w in i["windows"]])
    ids = [i["id"] for i in items for _ in i["windows"]]
    starts = [w["start_s"] for i in items for w in i["windows"]]
    for aggregator in AGGREGATORS[1:]:
        vector, _ = describe_embedding_distribution(
            pooled,
            ids,
            aggregator=aggregator,
            window_s=PROFILE_WINDOW_S,
            hop_s=PROFILE_HOP_S,
            window_starts_s=starts,
        )
        centroids[aggregator] = hex_of(vector)
    return {
        "id": name,
        "utterances": items,
        "centroids": centroids,
        "model_commit_sha": sha,
        "window_s": PROFILE_WINDOW_S,
        "hop_s": PROFILE_HOP_S,
    }


def _contaminated(by_speaker: dict[str, list[tuple[str, numpy.ndarray]]], device: str) -> dict[str, Any]:
    from senselab.audio.data_structures import Audio  # noqa: PLC0415 - 1.x
    from senselab.audio.tasks.speaker_embeddings.api import estimate_speaker_embedding_from_audios  # noqa: PLC0415
    from senselab.utils.data_structures import DeviceType  # noqa: PLC0415 - 1.x

    own, other = list(by_speaker)[-1], list(by_speaker)[1]
    utterances = [*by_speaker[own], *by_speaker[other][:INTRUDER_UTTERANCES]]
    found = estimate_speaker_embedding_from_audios(
        [Audio(waveform=torch.from_numpy(s)[None, :], sampling_rate=RATE) for _, s in utterances],
        device=DeviceType(device),
        reject_contamination=True,
        file_ids=[n for n, _ in utterances],
    )
    return {
        "utterances": [n for n, _ in utterances],
        "centroid": hex_of(found.vector),
        "n_windows_dropped": found.provenance.n_windows_dropped,
        "method": found.provenance.method,
    }


def _floats(form: str) -> numpy.ndarray:
    return numpy.frombuffer(bytes.fromhex(form), dtype="<f8")


def _pairs(
    by_speaker: dict[str, list[tuple[str, numpy.ndarray]]], model: str, revision: str, device: str
) -> list[dict[str, Any]]:
    from senselab.audio.tasks.speaker_embeddings.speechbrain import SpeechBrainEmbeddings  # noqa: PLC0415 - 1.x

    from senselab.audio.data_structures import Audio  # noqa: PLC0415 - 1.x
    from senselab.audio.tasks.speaker_verification.speaker_verification import verify_speaker  # noqa: PLC0415 - 1.x
    from senselab.utils.data_structures import DeviceType, SpeechBrainModel  # noqa: PLC0415 - 1.x

    crop_s = min(len(s) for utterances in by_speaker.values() for _, s in utterances) // RATE
    assert crop_s >= 1, "an utterance is shorter than one second"
    heads = [(f"{n}", s[: crop_s * RATE]) for utterances in by_speaker.values() for n, s in utterances]
    found = []
    for (name_a, a), (name_b, b) in itertools.combinations(heads, 2):
        pair = [Audio(waveform=torch.from_numpy(x)[None, :], sampling_rate=RATE) for x in (a, b)]
        [(score, prediction)] = verify_speaker([(pair[0], pair[1])])
        embedded = SpeechBrainEmbeddings.extract_speechbrain_speaker_embeddings_from_audios(
            audios=pair, model=SpeechBrainModel(path_or_uri=model, revision=revision), device=DeviceType(device)
        )
        found.append(
            {
                "a": name_a,
                "b": name_b,
                "same": name_a.split("-")[0] == name_b.split("-")[0],
                "crop": crop_s,
                "score": score,
                "embeddings": [hex_of(e) for e in embedded],
                "prediction": bool(prediction),
            }
        )
    return found


def _centred() -> dict[str, Any]:
    from senselab.audio.tasks.health_acoustics.api import centred_cosine_similarity  # noqa: PLC0415 - 1.x

    rng = numpy.random.default_rng(0)
    pool = (CENTRED_SHARED * rng.standard_normal(HEAR_DIM) + rng.standard_normal((CENTRED_VECTORS, HEAR_DIM))).astype(
        numpy.float32
    )
    tensor = torch.from_numpy(pool)
    mean = tensor.mean(dim=0)
    return {
        "vectors": hex_of(pool),
        "shape": list(pool.shape),
        "mean": hex_of(mean),
        "matrix": hex_of(centred_cosine_similarity(tensor)),
        "with_mean": hex_of(centred_cosine_similarity(tensor[:2], reference=tensor[2:4], mean=mean)),
    }


def main(  # noqa: PLR0913 - the output, the archive and its counts, the model and its revision, and the device
    out: Path, archive: Path, speakers: int, per_speaker: int, model: str, revision: str, device: str
) -> None:
    """Write the record of the first utterances of `archive` to `out`."""
    require_worker_device(device, torch.cuda.is_available())
    resolved = bind_private_hf_home({model: revision})
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    by_speaker = utterances_by_speaker(archive, speakers, per_speaker)
    pairs, centred = _pairs(by_speaker, model, revision, device), _centred()
    record = {
        "model": model,
        "revision": revision,
        "device": device,
        "resolved": resolved,
        "tf32": {"cudnn": torch.backends.cudnn.allow_tf32, "matmul": torch.backends.cuda.matmul.allow_tf32},
        "quirks_disabled": os.environ[QUIRKS],
        "items": [_speaker(name, utterances, model, revision, device) for name, utterances in by_speaker.items()],
        "pairs": pairs,
        "centred": centred,
        "contaminated": _contaminated(by_speaker, device),
    }
    out.write_text(json.dumps(record, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("speakers", type=int)
    parser.add_argument("per_speaker", type=int)
    parser.add_argument("model")
    parser.add_argument("revision")
    parser.add_argument("device", choices=("cpu", "cuda"))
    arguments = parser.parse_args()
    main(
        arguments.out,
        arguments.archive,
        arguments.speakers,
        arguments.per_speaker,
        arguments.model,
        arguments.revision,
        arguments.device,
    )
