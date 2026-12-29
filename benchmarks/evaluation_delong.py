"""How often DeLong's interval of `senselab.evaluation` misses the true difference of two AUROCs, by rows of a label.

Each person has one row. A score is normal, higher for the positive people, and the two scores share the part `alike` of
their variance. `equal` compares two scores with the first true AUROC of a pair, and `unequal` compares scores with
the two of it. A nominal 95 % interval is to miss in 5 % of the datasets; for `equal` that is the share of p-values
below .05. The shares are of the datasets with a standard error, as the others have no interval.

The fewest rows of a label the test may be given for is the smallest number tried from which on, in every cell, the
share missed plus `ERRORS` standard errors is at most `CEILING`: the rule of `evaluation_coverage.py`, whose floor for
the coverage is one less this.

Usage::

    uv run python benchmarks/evaluation_delong.py --jobs 2
"""

import argparse
import itertools
from concurrent.futures import ProcessPoolExecutor

import numpy
from scipy.stats import norm
from senselab.evaluation._ranking import placements
from senselab.evaluation.delong import covariances

CEILING = 0.10
ERRORS = 1.645
REACH = float(norm.ppf(0.975))
EACH = (5, 8, 10, 15, 20, 25, 30, 40, 60)
PEOPLE = (60, 200, 1000)
PAIRS = ((0.75, 0.75), (0.90, 0.75), (0.97, 0.75), (0.97, 0.90), (0.99, 0.75), (0.99, 0.95))
ALIKE = (0.0, 0.7)
WHAT = ("equal", "unequal")
SAME = 1e-18
"""The largest variance that counts as none: the square of `same_value`."""

Cell = tuple[int, tuple[float, float], int, int, int]
"""People of the rarer label, the true AUROCs, people in all, datasets, seed."""


def missed(cell: Cell) -> numpy.ndarray:
    """Return the share of datasets missed for each of `WHAT`, the larger of those over `ALIKE`."""
    each, (area, other), people, datasets, seed = cell
    apart, less = (float(norm.ppf(a)) * 2**0.5 for a in (area, other))
    rng = numpy.random.default_rng([seed, each, people, int(100 * area), int(100 * other)])
    positive, (count, given) = numpy.arange(people) < each, numpy.zeros((2, len(ALIKE), len(WHAT)))
    for (i, alike), _ in itertools.product(enumerate(ALIKE), range(datasets)):
        own, shared = rng.normal(size=(2, people)), rng.normal(size=people)
        first, second = own * numpy.sqrt(1 - alike) + shared * numpy.sqrt(alike)
        for j, (higher, true) in enumerate(((apart, 0.0), (less, area - other))):
            pair = (first + apart * positive, second + higher * positive)
            found = covariances(*pair, positive)
            spread = found[0, 0] + found[1, 1] - 2 * found[0, 1]
            a, b = (placements(score, positive)[positive].mean() for score in pair)
            given[i, j] += spread > SAME
            count[i, j] += spread > SAME and abs(a - b - true) > REACH * numpy.sqrt(spread)
    return numpy.asarray((count / given).max(axis=0))


def main() -> None:
    """Print the worst share missed by rows of a label and pair, and the fewest rows that meet the rule."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", type=int, default=3000)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    asked = parser.parse_args()
    keys = list(itertools.product(EACH, PAIRS))
    cells = [(e, a, people, asked.datasets, asked.seed) for e, a in keys for people in PEOPLE if 2 * e <= people]
    with ProcessPoolExecutor(asked.jobs) as pool:
        found = list(zip(cells, pool.map(missed, cells), strict=True))
    print(f"of a label        AUROCs  {WHAT[0]:>8}  {WHAT[1]:>8}")
    worst = {key: numpy.max([share for cell, share in found if cell[:2] == key], axis=0) for key in keys}
    for (each, (area, other)), shares in worst.items():
        print(f"{each:10}  {area:5.2f} and {other:.2f}  " + "  ".join(f"{share:8.3f}" for share in shares))
    most = {each: max(shares.max() for key, shares in worst.items() if key[0] == each) for each in EACH}
    meets = {e: s + ERRORS * numpy.sqrt(s * (1 - s) / asked.datasets) <= CEILING for e, s in most.items()}
    fewest = [e for e in EACH if all(meets[more] for more in EACH if more >= e)]
    print(f"fewest: {fewest[0] if fewest else 'more than tried'}")


if __name__ == "__main__":
    main()
