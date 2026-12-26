"""How often the group bootstrap interval of `senselab.evaluation` holds the true value, on simulated people.

Each simulated person has an error rate of their own and a few recordings of varying length; errors are binomial in the
recording's words, so the true pooled value is the mean rate. The value is a tool's pooled error rate, or the difference
between two tools on the same recordings whose rates are correlated within a person.

`groups` finds the fewest people an interval may be given for; people's rates are drawn from a beta distribution.
`differing` finds the fewest people who must differ from the rest; a few people fail badly and the rest hardly or not.
Both ask for coverage of a nominal 95 % interval of at least `FLOOR`, by a margin of `ERRORS` standard errors.
`alone` sets no limit: it measures the difference between two tools when only one of them fails badly on a few people.

Usage::

    uv run python benchmarks/evaluation_coverage.py groups                                       # about two minutes
    uv run python benchmarks/evaluation_coverage.py groups --datasets 5000 --draws 2000 --jobs 16
    uv run python benchmarks/evaluation_coverage.py differing --datasets 5000 --draws 2000 --jobs 16
    uv run python benchmarks/evaluation_coverage.py alone --datasets 5000 --draws 2000 --jobs 16
"""

import argparse
import json
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy
from senselab.evaluation.pooling import ratio
from senselab.evaluation.resampling import Resampling, differing, interval

FLOOR = 0.90
ERRORS = 1.645
USUAL = 0.5
"""The share of datasets given an interval from which on one is the usual outcome of a cell."""
WORDS = (5, 40)
"""The fewest and most words of a recording."""
SHARED = 0.5
"""The share of people for whom the two tools have one error rate."""
FAILED = (8.0, 2.0)
"""The beta distribution of the error rate of a person a tool fails on."""


@dataclass(frozen=True)
class Case:
    """One kind of data.

    `rate` is the mean error rate and `concentration` how alike people are (higher is more alike). With `failing`, that
    share of people has a rate from `FAILED` and everybody else has `rate`. With `alone`, the second tool
    fails on nobody.
    """

    name: str
    rate: float
    concentration: float
    recordings: int
    paired: bool
    failing: float | None = None
    alone: bool = False

    @property
    def truth(self) -> float:
        """The true value."""
        if self.paired and not self.alone:
            return 0.0
        if self.alone and self.failing is not None:
            return self.failing * (FAILED[0] / sum(FAILED) - self.rate)
        if self.failing is None:
            return self.rate
        return self.failing * FAILED[0] / sum(FAILED) + (1 - self.failing) * self.rate

    def rates(self, size: tuple[int, int], rng: numpy.random.Generator) -> numpy.ndarray:
        """Return people's error rates."""
        if self.failing is None:
            return rng.beta(self.rate * self.concentration, (1 - self.rate) * self.concentration, size=size)
        return numpy.where(rng.random(size) < self.failing, rng.beta(*FAILED, size=size), self.rate)


VARIED = tuple(
    Case(f"{kind}, {recordings} per person, {'difference' if paired else 'value'}", rate, alike, recordings, paired)
    for kind, rate, alike in (("alike", 0.15, 20.0), ("varied", 0.15, 4.0), ("few hard speakers", 0.08, 1.0))
    for recordings in (1, 10)
    for paired in (False, True)
)
RARE = tuple(
    Case(
        f"{failing:.0%} fail, others {others}, {recordings} per person, {'difference' if paired else 'value'}",
        others,
        0.0,
        recordings,
        paired,
        failing,
    )
    for others in (0.0, 0.03)
    for failing in (0.02, 0.05)
    for recordings in (1, 10)
    for paired in (False, True)
)
ALONE = tuple(
    Case(
        f"{failing:.0%} fail with one tool only, others {others}, {recordings} per person, difference",
        others,
        0.0,
        recordings,
        True,
        failing,
        alone=True,
    )
    for others in (0.0, 0.03)
    for failing in (0.02, 0.05)
    for recordings in (1, 10)
)
CASES = VARIED + RARE + ALONE


def group_sums(case: Case, groups: int, rng: numpy.random.Generator) -> numpy.ndarray:
    """Return `(tools, groups, 2)` summed errors and words of one simulated dataset.

    For a `SHARED` of the people the second tool's rate is the first tool's, else a fresh one, so both tools have one
    true value; a tool that fails `alone` is the first.
    """
    first, fresh = case.rates((2, groups), rng)
    second = numpy.full(groups, case.rate) if case.alone else numpy.where(rng.random(groups) < SHARED, first, fresh)
    rates = numpy.stack([first, second])
    words = rng.integers(WORDS[0], WORDS[1] + 1, size=(groups, case.recordings))
    errors = rng.binomial(words, rates[:, :, None])
    return numpy.stack([errors.sum(axis=2), numpy.broadcast_to(words.sum(axis=1), rates.shape)], axis=2).astype(float)


Cell = tuple[int, int, int, int, int]
"""The index of a case in `CASES`, the groups, the datasets, the draws and the seed."""


def measure(cell: Cell) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Return, per simulated dataset, how many groups differ and whether the 95 % interval holds the true value."""
    index, groups, datasets, draws, seed = cell
    case = CASES[index]
    rng = numpy.random.default_rng([seed, index, groups])
    differ, held = numpy.zeros(datasets, dtype=int), numpy.zeros(datasets, dtype=bool)
    for dataset in range(datasets):
        sums = group_sums(case, groups, rng)

        def value(tools: Sequence[numpy.ndarray]) -> numpy.ndarray:
            values = [ratio(tool, None) for tool in tools]
            return numpy.asarray(values[0] - values[1] if case.paired else values[0])

        def statistic(drawn: numpy.ndarray, sums: numpy.ndarray = sums) -> numpy.ndarray:
            return value([tool[drawn].sum(axis=1) for tool in sums])  # noqa: B023 - called within this iteration

        own = value(list(sums))
        found = interval(own, statistic, Resampling(min_groups=2, min_differing=0, draws=draws, seed=dataset))
        assert found.low is not None and found.high is not None
        differ[dataset], held[dataset] = differing(own), found.low <= case.truth <= found.high
    return differ, held


def surely_covers(held: numpy.ndarray) -> bool:
    """Whether the share of `held`, less `ERRORS` standard errors, is at least `FLOOR`."""
    share = float(held.mean())
    return bool(share - ERRORS * (share * (1 - share) / held.size) ** 0.5 >= FLOOR)


def enough_differ(differ: numpy.ndarray, held: numpy.ndarray, fewest: int) -> bool:
    """Whether intervals given only when at least `fewest` groups differ mislead seldom enough in this cell."""
    given = differ >= fewest
    return surely_covers(held | ~given) and (float(given.mean()) < USUAL or surely_covers(held[given]))


def groups_study(measured: dict[tuple[int, int], tuple[numpy.ndarray, numpy.ndarray]]) -> dict[str, object]:
    """Return the coverage of each cell, and the smallest number of groups from which on every case covers."""
    sizes = sorted({groups for _, groups in measured})
    passes = {g: all(surely_covers(held) for (_, size), (_, held) in measured.items() if size == g) for g in sizes}
    return {
        "smallest": next((g for g in sizes if all(passes[h] for h in sizes if h >= g)), None),
        "worst": {g: min(float(held.mean()) for (_, size), (_, held) in measured.items() if size == g) for g in sizes},
        "coverage": _by_case(measured, lambda differ, held: float(held.mean())),
    }


def differing_study(measured: dict[tuple[int, int], tuple[numpy.ndarray, numpy.ndarray]]) -> dict[str, object]:
    """Return per `fewest` which cells mislead too often, and the smallest `fewest` for which none does.

    Cells whose other people make errors too are reported and not judged: there every group differs.
    """
    judged = {key: found for key, found in measured.items() if CASES[key[0]].rate == 0}
    limits = range(1, 1 + max(int(differ.max()) for differ, _ in judged.values()))
    failing = {
        k: [f"{CASES[i].name}, {g} groups" for (i, g), found in judged.items() if not enough_differ(*found, k)]
        for k in limits
    }
    smallest = next((k for k in limits if not failing[k]), None)
    return {
        "smallest": smallest,
        "misleading_cells": {k: cells for k, cells in failing.items() if smallest is None or k <= smallest},
        "always_given": _by_case(measured, lambda differ, held: float(held.mean())),
        "at_smallest": smallest and _by_case(measured, lambda differ, held: _given(differ, held, smallest)),
    }


def alone_study(measured: dict[tuple[int, int], tuple[numpy.ndarray, numpy.ndarray]]) -> dict[str, object]:
    """Return per cell how often the packaged settings give an interval, and how often it holds the true difference."""
    fewest = Resampling().min_differing
    return {"min_differing": fewest, "given": _by_case(measured, lambda differ, held: _given(differ, held, fewest))}


def _given(differ: numpy.ndarray, held: numpy.ndarray, fewest: int) -> dict[str, float | None]:
    given = differ >= fewest
    return {"given": float(given.mean()), "coverage": float(held[given].mean()) if given.any() else None}


def _by_case(
    measured: dict[tuple[int, int], tuple[numpy.ndarray, numpy.ndarray]],
    figure: Callable[[numpy.ndarray, numpy.ndarray], object],
) -> dict[str, dict[int, object]]:
    out: dict[str, dict[int, object]] = {}
    for (index, groups), found in sorted(measured.items()):
        out.setdefault(CASES[index].name, {})[groups] = figure(*found)
    return out


STUDIES = {
    "groups": (VARIED, (5, 8, 10, 12, 15, 20, 25, 30, 40, 60, 100, 150, 200), groups_study),
    "differing": (RARE, (60, 100, 150, 200, 300, 500), differing_study),
    "alone": (ALONE, (60, 100, 150, 200, 300, 500), alone_study),
}


def main() -> None:
    """Print the study's result as JSON."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("study", choices=sorted(STUDIES))
    parser.add_argument("--datasets", type=int, default=400, help="simulated datasets per case and number of groups")
    parser.add_argument("--draws", type=int, default=500, help="bootstrap draws per interval")
    parser.add_argument("--groups", type=int, nargs="+", help="the numbers of groups, the study's own by default")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=1, help="processes; the result does not depend on it")
    args = parser.parse_args()
    cases, sizes, study = STUDIES[args.study]
    keys = [(CASES.index(case), groups) for groups in sorted(args.groups or sizes, reverse=True) for case in cases]
    with ProcessPoolExecutor(args.jobs) as pool:
        found = pool.map(measure, [(*key, args.datasets, args.draws, args.seed) for key in keys])
        measured = dict(zip(keys, found, strict=True))
    given = {"study": args.study, "datasets": args.datasets, "draws": args.draws, "seed": args.seed}
    print(json.dumps({**given, "floor": FLOOR, "standard_errors": ERRORS, **study(measured)}, indent=2))


if __name__ == "__main__":
    main()
