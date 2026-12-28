"""Write the consensus that 1.x makes of random synthetic transcripts, the golden of `audio.word_consensus`.

Usage, in the environment of a synced 1.x checkout of alpha `a7150058f4`::

    python benchmarks/word_consensus_golden_1x.py OUT.json

Each of `CASES` is a text of random words of `VOCABULARY`, and two or three recognizers that drop, replace and add words
of it and shift its times, drawn from `random.Random(SEED)`. The record holds the words of each recognizer (text, start
and end in seconds) and, for each word of 1.x's consensus, what each recognizer read there, the agreement, the time and
its spreads.
"""

import argparse
import json
import random
from pathlib import Path
from typing import Any

SEED = 754
CASES = 12
WORDS = (1, 6, 15)
"""The numbers of words a case draws from."""
VOCABULARY = "so I think we should go um the the dog and don't a".split()
"""Few and common words, one of them twice as likely, so that many are repeated."""
PACE_S, LENGTH_S, SHIFT_S = 0.5, 0.3, 0.1
"""A word every half second, 0.3 s long, that each recognizer places up to 0.1 s early or late."""
DROPPED, REPLACED, ADDED = 0.08, 0.16, 0.92
"""A word is dropped below the first of a uniform draw, replaced below the second, and followed by another above the
third."""
SOURCE = "senselab 1.x align_sources at a7150058f4, on random synthetic words (text, start s, end s)"

Row = list[Any]


def _heard(rng: random.Random, said: list[str]) -> list[Row]:
    rows = []
    for i, word in enumerate(said, 1):
        draw = rng.random()
        if draw < DROPPED:
            continue
        start = i * PACE_S + rng.uniform(-SHIFT_S, SHIFT_S)
        rows.append([rng.choice(VOCABULARY) if draw < REPLACED else word, round(start, 3), round(start + LENGTH_S, 3)])
        if draw > ADDED:
            rows.append([rng.choice(VOCABULARY), round(start + LENGTH_S, 3), round(start + LENGTH_S + SHIFT_S, 3)])
    return rows


def main(out: Path) -> None:
    """Make every case's consensus with 1.x and write the record to `out`."""
    from senselab.audio.workflows.triage import consensus  # noqa: PLC0415 - 1.x

    consensus.word_timing_parameters = lambda: {"point_width_s": 0.0}  # no word here is an instant
    rng = random.Random(SEED)  # noqa: S311 - synthetic words, not a secret
    cases = []
    for i in range(CASES):
        said = [rng.choice(VOCABULARY) for _ in range(rng.choice(WORDS))]
        heard = [_heard(rng, said) for _ in range(2 + i % 2)]
        sources = [
            consensus.SourceHypothesis(str(k), tuple(tuple(row) for row in rows), "native", None)
            for k, rows in enumerate(heard)
        ]
        words = [
            [w.text, w.readings, w.agreement, w.extent, w.onset_spread_s, w.offset_spread_s]
            for w in consensus.align_sources(sources, onomatopoeic=set()).words
        ]
        cases.append({"heard": heard, "words": words})
    out.write_text(json.dumps({"source": SOURCE, "cases": cases}, indent=4) + "\n", "utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
