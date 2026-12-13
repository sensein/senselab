"""A synthetic cohort of recordings (tones, noise, a two-voice mix), as a BIDS-like tree and as an in-memory dataset.

Its entities are `pt`, `vis` and `act` in file names; the `synthetic-cohort` dataset profile names them `participant`,
`visit` and `activity`. `write_tree` lays the files, `dataset` reads the same files as in-memory records, so one
recording has one content, id and entity set in both.
"""

import json
from collections.abc import Iterator
from pathlib import Path

import numpy
import soundfile

from senselab_core.kernel._base import value_digest
from senselab_core.kernel.dataset import Dataset
from senselab_core.runtime.datasets import from_records

RATE = 16_000
DURATION_SECONDS = 0.5
"""The length of each recording: enough periods of the lowest voice to read its pitch from a spectrum."""
PARTICIPANTS = ("001", "002", "003")
VISITS = ("1", "2")
ACTIVITIES = ("tone", "noise", "mix")
VOICE_BASE_HZ = 110.0
"""The pitch of the first participant's voice, in the speech band."""
VOICE_STEP_HZ = 15.0
"""The pitch step between consecutive participants."""
VISIT_STEP_HZ = 4.0
"""The pitch step between visits, so no two recordings of one activity share content."""
SECOND_VOICE_RATIO = 1.5
"""The second voice of a mix sounds at this multiple of the first, a fifth above."""
PEAK = 0.5
"""Each recording's peak amplitude."""
HARMONICS = 4
"""The harmonics a voice holds, each at 1/k of the fundamental."""


def cells() -> Iterator[tuple[str, str, str]]:
    """Yield each recording's `(participant, visit, activity)` label, in sorted order."""
    for participant in PARTICIPANTS:
        for visit in VISITS:
            for activity in ACTIVITIES:
                yield participant, visit, activity


def relative_path(participant: str, visit: str, activity: str) -> str:
    """Return the root-relative POSIX path of a recording's file."""
    stem = f"pt-{participant}_vis-{visit}_act-{activity}_audio"
    return f"pt-{participant}/vis-{visit}/act-{activity}/audio/{stem}.wav"


def _voice(f0_hz: float, frames: int) -> numpy.ndarray:
    t = numpy.arange(frames) / RATE
    return numpy.sum([numpy.sin(2 * numpy.pi * f0_hz * k * t) / k for k in range(1, HARMONICS + 1)], axis=0)


def recording(participant: str, visit: str, activity: str) -> numpy.ndarray:
    """Return the mono float32 samples of a recording: deterministic in its label, peak `PEAK`.

    Raises:
        ValueError: if `activity` is not one of `ACTIVITIES`.
    """
    frames = round(DURATION_SECONDS * RATE)
    f0 = VOICE_BASE_HZ + VOICE_STEP_HZ * PARTICIPANTS.index(participant) + VISIT_STEP_HZ * VISITS.index(visit)
    if activity == "tone":
        wave = numpy.sin(2 * numpy.pi * f0 * numpy.arange(frames) / RATE)
    elif activity == "noise":
        seed = int(value_digest("synth-cohort", {"participant": participant, "visit": visit})[:16], 16)
        wave = numpy.random.default_rng(seed).standard_normal(frames)
    elif activity == "mix":
        wave = _voice(f0, frames) + _voice(f0 * SECOND_VOICE_RATIO, frames)
    else:
        raise ValueError(f"activity {activity!r} is not one of {ACTIVITIES}")
    scaled: numpy.ndarray = PEAK * wave / numpy.abs(wave).max()
    return scaled.astype(numpy.float32)


def write_tree(root: Path) -> Path:
    """Write the cohort as a BIDS-like tree at `root`, each recording with a JSON sidecar of its `Gain`; return it."""
    root.mkdir(parents=True, exist_ok=True)
    for cell in cells():
        path = root / relative_path(*cell)
        path.parent.mkdir(parents=True, exist_ok=True)
        soundfile.write(path, recording(*cell), RATE, subtype="PCM_16", format="WAV")
        path.with_suffix(".json").write_text(json.dumps({"Gain": PEAK}), encoding="utf-8")
    return root


def dataset(root: Path) -> Dataset:
    """Return the cohort written at `root` as in-memory records, one per recording, input `recording`."""
    return from_records(
        {
            "id": relative_path(*cell),
            "entities": {
                "participant": cell[0],
                "visit": cell[1],
                "activity": cell[2],
                "datatype": "audio",
                "suffix": "audio",
                "extension": ".wav",
            },
            "inputs": {"recording": root / relative_path(*cell)},
            "sidecar": {"gain": PEAK},
        }
        for cell in cells()
    )
