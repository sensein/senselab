"""Write what 1.x estimates on random synthetic words, the golden of `metrics.asr_accuracy_estimate`.

Usage, in the environment of a synced 1.x checkout of alpha `156acfc2a3befcca4d38fb44d240e61bd89c0ca5`::

    python benchmarks/asr_accuracy_golden_1x.py OUT.json

Each of `CASES` pairs is a primary of random words of `VOCABULARY` and a secondary that drops and replaces some of them,
drawn from `random.Random(SEED)`. Every fourth primary has no confidences; in the others a word in ten has none. The
record holds the words (text, start and end in seconds, confidence), three spans (the first third, the rest and one past
the end), and 1.x's measures and estimates over the whole and over each span.
"""

import argparse
import json
import random
from pathlib import Path
from typing import Any

SEED = 799
CASES = 12
WORDS = (1, 5, 20, 60)
"""The numbers of primary words a case draws from."""
VOCABULARY = (
    "So I think, we should go. Yes don't [UM] uh, Hmm <unk> (maybe) well-known café twenty 20 rock'n'roll - it’s"
).split()
"""Words, fillers, markers, numbers and punctuation the normalisation treats differently."""
GAPS_S = (0.0, 0.1, 0.5)
LENGTHS_S = (0.1, 0.2, 0.35)
DROPPED, REPLACED = 0.15, 0.35
"""A secondary word is dropped below the first of a uniform draw, and replaced between the two."""
SCORED = 0.9
"""The share of words with a confidence in a primary that has any."""
UNSCORED_EVERY = 4
"""One primary in this many has no confidences."""
COLUMNS = (
    "n_primary_words",
    "n_secondary_words",
    "inter_system_wer",
    "inter_system_disagreement",
    "mean_confidence",
    "min_confidence",
    "low_confidence_fraction",
    "estimated_wer",
    "estimated_wer_low",
    "estimated_wer_high",
)
SOURCE = (
    "senselab 1.x estimate_transcript_accuracy at 156acfc2a3befcca4d38fb44d240e61bd89c0ca5, "
    "on random synthetic words (text, start s, end s, confidence)"
)

Row = list[Any]


def _primary(rng: random.Random, count: int) -> list[Row]:
    at, rows = 0.0, []
    for _ in range(count):
        at += rng.choice(GAPS_S)
        length = rng.choice(LENGTHS_S)
        rows.append([rng.choice(VOCABULARY), round(at, 3), round(at + length, 3)])
        at += length
    return rows


def _secondary(rng: random.Random, primary: list[Row]) -> list[Row]:
    rows = []
    for text, start, end in primary:
        draw = rng.random()
        if draw >= DROPPED:
            rows.append([rng.choice(VOCABULARY) if draw < REPLACED else text, start, end])
    return rows or [["Yes", 0.0, 0.1]]


def _scored(rng: random.Random, rows: list[Row]) -> list[Row]:
    return [[*row, round(rng.random(), 3) if rng.random() < SCORED else None] for row in rows]


def _line(rows: list[Row]) -> Any:  # noqa: ANN401 - 1.x's `ScriptLine`
    from senselab.utils.data_structures import ScriptLine  # noqa: PLC0415 - 1.x

    chunks = [ScriptLine(text=t, start=a, end=b, score=next(iter(score), None)) for t, a, b, *score in rows]
    return ScriptLine(text=" ".join(row[0] for row in rows), chunks=chunks)


def main(out: Path) -> None:
    """Estimate every case with 1.x and write the record to `out`."""
    from senselab.audio.tasks.speech_to_text_evaluation.accuracy_estimate import (  # noqa: PLC0415 - 1.x
        estimate_transcript_accuracy,
    )

    rng = random.Random(SEED)  # noqa: S311 - synthetic words, not a secret
    cases = []
    for i in range(CASES):
        primary = _primary(rng, rng.choice(WORDS))
        secondary = _secondary(rng, primary)
        if (i + 1) % UNSCORED_EVERY:
            primary = _scored(rng, primary)
        end = max(row[2] for row in primary + secondary)
        third = round(end / 3, 3)
        spans = [[0.0, third], [third, round(end + 1, 3)], [round(end + 5, 3), round(end + 6, 3)]]
        found = estimate_transcript_accuracy(_line(primary), _line(secondary), segments=spans)
        overall, *by_span = ([getattr(e, c) for c in COLUMNS] for e in (found.overall, *found.segments))
        cases.append(
            {"primary": primary, "secondary": secondary, "spans": spans, "overall": overall, "by_span": by_span}
        )
    record = {"source": SOURCE, "columns": COLUMNS, "cases": cases}
    out.write_text(json.dumps(record, indent=4) + "\n", "utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
