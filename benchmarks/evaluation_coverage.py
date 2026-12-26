"""How often the group bootstrap interval of `senselab.evaluation` holds the true value, by number of groups.

Each simulated person has an error rate of their own (a beta distribution) and a few recordings of varying length;
errors are binomial in the recording's words, so the true pooled value is the mean rate. The value is a tool's pooled
error rate, or the difference between two tools on the same recordings whose rates are correlated within a person. The
result names the smallest number of groups from which every case reaches the target coverage.

Usage::

    uv run python benchmarks/evaluation_coverage.py                                   # about a minute
    uv run python benchmarks/evaluation_coverage.py --datasets 5000 --draws 2000      # the full study
"""

import argparse
import json
from dataclasses import asdict, dataclass

import numpy
from senselab.evaluation.pooling import ratio
from senselab.evaluation.resampling import Resampling, interval

GROUPS = (5, 8, 10, 12, 15, 20, 25, 30, 40, 60, 100)
TARGET = 0.90


@dataclass(frozen=True)
class Case:
    """One kind of data: the mean error rate, how alike people are (higher is more alike) and recordings per person."""

    name: str
    rate: float
    concentration: float
    recordings: int
    paired: bool


CASES = tuple(
    Case(f"{kind}, {recordings} per person, {'difference' if paired else 'value'}", rate, alike, recordings, paired)
    for kind, rate, alike in (("alike", 0.15, 20.0), ("varied", 0.15, 4.0), ("few hard speakers", 0.08, 1.0))
    for recordings in (1, 10)
    for paired in (False, True)
)
WORDS = (5, 40)
"""The fewest and most words of a recording."""
SHARED = 0.5
"""The share of people for whom the two tools have one error rate."""


def group_sums(case: Case, groups: int, rng: numpy.random.Generator) -> numpy.ndarray:
    """Return `(tools, groups, 2)` summed errors and words of one simulated dataset.

    For a `SHARED` of the people the second tool's rate is the first tool's, else a fresh one, so both tools have one
    true value.
    """
    shape = (case.rate * case.concentration, (1 - case.rate) * case.concentration)
    first, fresh = rng.beta(*shape, size=(2, groups))
    rates = numpy.stack([first, numpy.where(rng.random(groups) < SHARED, first, fresh)])
    words = rng.integers(WORDS[0], WORDS[1] + 1, size=(groups, case.recordings))
    errors = rng.binomial(words, rates[:, :, None])
    return numpy.stack([errors.sum(axis=2), numpy.broadcast_to(words.sum(axis=1), rates.shape)], axis=2).astype(float)


def coverage(case: Case, groups: int, datasets: int, draws: int, seed: int) -> float:
    """Return the share of `datasets` simulated datasets whose 95 % interval holds the true value."""
    rng = numpy.random.default_rng([seed, CASES.index(case), groups])
    truth = 0.0 if case.paired else case.rate
    held = 0
    for index in range(datasets):
        sums = group_sums(case, groups, rng)

        def statistic(drawn: numpy.ndarray, sums: numpy.ndarray = sums) -> numpy.ndarray:
            values = [ratio(tool[drawn].sum(axis=1), None) for tool in sums]
            return values[0] - values[1] if case.paired else values[0]

        found = interval(groups, statistic, Resampling(min_groups=2, draws=draws, seed=index))
        held += found.low <= truth <= found.high
    return held / datasets


def smallest(measured: dict[int, float], target: float) -> int | None:
    """Return the smallest number of groups from which on every measured coverage is at least `target`."""
    below = [g for g, c in measured.items() if c < target]
    return next((g for g in sorted(measured) if not below or g > max(below)), None)


def main() -> None:
    """Print the coverage of each case and number of groups, and the smallest that suffices, as JSON."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", type=int, default=400, help="simulated datasets per case and number of groups")
    parser.add_argument("--draws", type=int, default=500, help="bootstrap draws per interval")
    parser.add_argument("--groups", type=int, nargs="+", default=GROUPS)
    parser.add_argument("--target", type=float, default=TARGET)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rows = []
    for case in CASES:
        found = {g: coverage(case, g, args.datasets, args.draws, args.seed) for g in sorted(args.groups)}
        rows.append({**asdict(case), "coverage": found, "smallest": smallest(found, args.target)})
    needed = [r["smallest"] for r in rows]
    print(
        json.dumps(
            {
                "datasets": args.datasets,
                "draws": args.draws,
                "seed": args.seed,
                "target": args.target,
                "standard_error_at_target": round((args.target * (1 - args.target) / args.datasets) ** 0.5, 4),
                "cases": rows,
                "smallest_for_every_case": None if None in needed else max(needed),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
