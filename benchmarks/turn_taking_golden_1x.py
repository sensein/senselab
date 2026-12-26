"""Write what 1.x reads of dyads made of LibriSpeech speakers, the golden of the turn-taking tasks.

Usage, in the environment of a synced 1.x checkout of alpha `156acfc2a3befcca4d38fb44d240e61bd89c0ca5`::

    python benchmarks/turn_taking_golden_1x.py OUT.json ARCHIVE COUNT

Each of the `COUNT` dyads takes two utterances of each of two speakers of the LibriSpeech tarball `ARCHIVE` (16 kHz
mono) in turns, `GAPS_S` apart, and a cut of the second speaker's speech inside the first's last turn. The record holds
the mix and 1.x `separate_dyad`'s channels as the hex of little-endian float64, the turns and units, the frames of
`project_voice_activity` on the CPU, and the events and summaries of `summarize_projection`.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy
import torch
from golden_1x import RATE, hex_of, utterances_by_speaker

GAPS_S = (0.6004, -0.3003, 0.9007)
"""Seconds between the turns, one an overlap, none ending a turn on a frame of the projection."""
LISTENER_CUT_S = 0.5
"""Seconds of the second speaker's speech heard inside the first's last turn."""
LISTENER_AT_S = 1.5003
"""Seconds into that turn it starts."""
Rows = list[tuple[str, float, float]]


def dyad(speech: dict[str, list[numpy.ndarray]]) -> tuple[numpy.ndarray, Rows, Rows]:
    """Return the mix of two speakers' two utterances each, its turns and its interpausal units."""
    (a, first), (b, second) = speech.items()
    placed: list[tuple[str, int, numpy.ndarray]] = []
    at = 0
    for (who, samples), gap in zip(((a, first[0]), (b, second[0]), (a, first[1]), (b, second[1])), (*GAPS_S, 0.0)):
        placed.append((who, at, samples))
        at += samples.size + round(gap * RATE)
    turns = [(who, start / RATE, (start + x.size) / RATE) for who, start, x in placed]
    middle = second[0].size // 2
    heard = second[0][middle : middle + round(LISTENER_CUT_S * RATE)]
    inside = placed[2][1] + round(LISTENER_AT_S * RATE)
    mix = numpy.zeros(max(start + x.size for _, start, x in placed), dtype=numpy.float32)
    for _, start, x in [*placed, (b, inside, heard)]:
        mix[start : start + x.size] += x
    units = sorted([*turns, (b, inside / RATE, (inside + heard.size) / RATE)], key=lambda row: row[1])
    return mix, turns, units


def main(out: Path, archive: Path, count: int) -> None:
    """Project `count` dyads of `archive` with 1.x and write the record to `out`."""
    from senselab.audio.data_structures import Audio  # noqa: PLC0415 - 1.x
    from senselab.audio.tasks.turn_taking_projection import (  # noqa: PLC0415 - 1.x
        project_voice_activity,
        separate_dyad,
        summarize_projection,
    )
    from senselab.utils.data_structures import ScriptLine  # noqa: PLC0415 - 1.x

    speech = list(utterances_by_speaker(archive, 2 * count, 2).items())
    items: list[dict[str, Any]] = []
    for pair in zip(speech[::2], speech[1::2]):
        mix, turns, units = dyad({who: [x for _, x in said] for who, said in pair})
        lines = [[ScriptLine(speaker=s, start=a, end=b) for s, a, b in rows] for rows in (turns, units)]
        channels = separate_dyad(Audio(waveform=torch.from_numpy(mix)[None, :], sampling_rate=RATE), lines[0])
        found = project_voice_activity(channels)
        read = summarize_projection(found, *lines)
        items.append(
            {
                "id": "-".join(who for who, _ in pair),
                "samples": hex_of(mix),
                "turns": turns,
                "ipus": units,
                "speakers": list(found.speakers),
                "channels": [hex_of(c.waveform[0]) for c in channels],
                "frames": {c: hex_of(found.frames[c].to_numpy()) for c in found.frames.columns},
                "read": {part: read[part] for part in ("events", "speakers", "overall")},
            }
        )
    out.write_text(json.dumps({"rate": RATE, "items": items}, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("count", type=int)
    arguments = parser.parse_args()
    main(arguments.out, arguments.archive, arguments.count)
