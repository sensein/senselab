"""Write the 1.x redaction plan and masked audio of LibriSpeech utterances, the golden of `audio.redact`.

Usage, in the environment of a synced 1.x checkout of alpha `c4bb902b71725dd758dfad92b9f6fc182c71fef6`::

    python benchmarks/redact_golden_1x.py OUT.json ARCHIVE COUNT PADDING_MS BLEEP_HZ

Each of the first `COUNT` utterances of the LibriSpeech tarball `ARCHIVE` (16 kHz mono) gets `EXTENTS`, fractions of
a sample past a whole one so that no boundary lies on a sample: `plan_redactions(extents, padding_ms=PADDING_MS)`, then
`apply_redactions` of that plan with `fill="silence"` and with `fill="bleep"` at `BLEEP_HZ`. The record holds each
utterance's samples, the extents, the plan and both masked recordings, as the hex of little-endian float64.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from golden_1x import RATE, hex_of, utterances

FRACTION = 0.37
"""The part of a sample every boundary lies past a whole one, so float and exact arithmetic round alike."""
EXTENTS: list[tuple[str, float, float]] = [
    ("EARLY", 0.003, 0.05),
    ("NAME", 0.12, 0.26),
    ("DATE", 0.30, 0.36),
    ("PHONE", 0.60, 0.66),
    ("NAME", 0.64, 0.72),
    ("LATE", 0.93, 0.995),
]
"""A category and the start and end as fractions of an utterance: the first reaches the padding to 0 s; the second and
third overlap once padded; the fourth and fifth overlap; the last reaches the padding past the end."""


def _boundaries(samples: int) -> list[tuple[str, float, float]]:
    return [
        (category, (int(a * samples) + FRACTION) / RATE, (int(b * samples) + FRACTION) / RATE)
        for category, a, b in EXTENTS
    ]


def main(out: Path, archive: Path, count: int, padding_ms: int, bleep_hz: float) -> None:
    """Redact `count` utterances of `archive` with 1.x and write the record to `out`."""
    from senselab.audio.data_structures import Audio  # noqa: PLC0415 - 1.x
    from senselab.audio.tasks.redaction.api import RedactionExtent, apply_redactions, plan_redactions  # noqa: PLC0415

    items: list[dict[str, Any]] = []
    for name, samples in utterances(archive, count):
        extents = _boundaries(samples.size)
        found = [RedactionExtent(start, end, category) for category, start, end in extents]
        plan = plan_redactions(found, padding_ms=padding_ms)
        audio = Audio(waveform=torch.from_numpy(samples)[None, :], sampling_rate=RATE)
        silent = apply_redactions(audio, plan, fill="silence")
        beeped = apply_redactions(audio, plan, fill="bleep", bleep_hz=bleep_hz)
        items.append(
            {
                "id": name,
                "samples": hex_of(samples),
                "extents": [[c, s, e] for c, s, e in extents],
                "plan": [[p.category, p.start, p.end] for p in plan],
                "silence": hex_of(silent.waveform[0]),
                "bleep": hex_of(beeped.waveform[0]),
            }
        )
    record = {"padding_ms": padding_ms, "bleep_hz": bleep_hz, "rate": RATE, "items": items}
    out.write_text(json.dumps(record, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("count", type=int)
    parser.add_argument("padding_ms", type=int)
    parser.add_argument("bleep_hz", type=float)
    arguments = parser.parse_args()
    main(arguments.out, arguments.archive, arguments.count, arguments.padding_ms, arguments.bleep_hz)
