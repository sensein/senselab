"""How often the intervals of a two-label classifier miss the true value, by the people of the rarer label.

Each person has one label and one row or several. A score is normal, higher by `apart` for the positive people, and a
part of its variance is the person's; the predicted label is the positive one above the middle of the two means.
`one` is the interval of one classifier's metric. `equal` is that of the difference of two equally good ones, and
`unequal` that of its difference from a classifier with the lower AUROC in `AREAS`. A nominal 95 %
interval is to miss the true value in 5 % of the datasets.

The fewest people of a label an interval may be given for is the smallest number tried from which on, in every cell, the
share missed plus `ERRORS` standard errors is at most `CEILING`: the rule of `evaluation_coverage.py`, whose floor for
the coverage is one less this.

Usage::

    uv run python benchmarks/evaluation_few_of_a_label.py --jobs 8
"""

import argparse
import itertools
from concurrent.futures import ProcessPoolExecutor

import numpy
from scipy.stats import norm
from senselab.evaluation._ranking import weighted_metrics
from senselab.evaluation.resampling import Resampling, group_draws

CEILING = 0.10
ERRORS = 1.645
EACH = (10, 15, 20, 25, 30, 40, 60)
PEOPLE = (60, 200)
"""The people in all; at most half of them have the rarer label."""
AREAS = {0.75: 0.75, 0.90: 0.75, 0.97: 0.75, 0.99: 0.95}
"""The true AUROC, and that of the classifier `unequal` compares it with."""
ROWS = (1, 5)
"""The rows of a person."""
PERSON = 0.5
"""The part of a score's variance that is the person's, and of that what two classifiers share."""
WHAT = ("one", "equal", "unequal")
METRICS = ("balanced_accuracy", "macro_f1", "mcc", "accuracy", "f1_positive", "auroc", "pr_auc")

Cell = tuple[int, int, tuple[float, int], int, int, int]
"""People of the rarer label, people in all, a true AUROC and the rows of a person, datasets, draws, seed."""


def of_counts(hits: numpy.ndarray, false: numpy.ndarray, positive: numpy.ndarray, rest: numpy.ndarray) -> numpy.ndarray:
    """Return the first five of `METRICS` from right and wrong positive answers and the rows of each label."""
    right, called = rest - false, hits + false
    f1 = 2 * hits / (positive + called)
    other = 2 * right / (rest + positive + rest - called)
    spread = positive * rest * called * (positive + rest - called)
    mcc = numpy.divide(hits * right - false * (positive - hits), numpy.sqrt(spread), out=0 * f1, where=spread > 0)
    balanced = (hits / positive + right / rest) / 2
    return numpy.stack([balanced, (f1 + other) / 2, mcc, (hits + right) / (positive + rest), f1])


def true_values(apart: float, share: float) -> numpy.ndarray:
    """Return each of `METRICS` over endless people, `share` of them positive."""
    at = numpy.linspace(-8, 8 + apart, 200_001)[::-1]
    recall, false = norm.sf(at - apart), norm.sf(at)
    precision = recall * share / (recall * share + false * (1 - share))
    ranked = [norm.cdf(apart / 2**0.5), numpy.sum(numpy.diff(recall) * precision[1:])]
    hits, wrong = norm.cdf(apart / 2) * share, norm.sf(apart / 2) * (1 - share)
    counts = of_counts(*(numpy.array([v]) for v in (hits, wrong, share, 1 - share)))
    return numpy.concatenate([counts[:, 0], ranked])


def drawn_metrics(score: numpy.ndarray, positive: numpy.ndarray, apart: float, times: numpy.ndarray) -> numpy.ndarray:
    """Return `METRICS` in each draw, `(metrics, draws)`, for scores as `(people, rows)`."""
    called, rows = (score > apart / 2).sum(axis=1), score.shape[1]
    counts = (called * positive, called * ~positive, rows * positive, rows * ~positive)
    ranked = weighted_metrics(score.ravel(), numpy.repeat(positive, rows), numpy.repeat(times, rows, axis=1))
    return numpy.concatenate([of_counts(*(times @ c.astype(float) for c in counts)), ranked])


def missed(cell: Cell) -> numpy.ndarray:
    """Return the share of datasets missed, `(what, metrics)`."""
    each, people, (area, rows), datasets, draws, seed = cell
    apart, less = (float(norm.ppf(a)) * 2**0.5 for a in (area, AREAS[area]))
    rng = numpy.random.default_rng([seed, each, people, int(100 * area), rows])
    positive = numpy.arange(people) < each
    truth, other = (true_values(a, each / people) for a in (apart, less))
    count = numpy.zeros((len(WHAT), len(METRICS)))
    for dataset in range(datasets):
        shared, own = rng.normal(size=(1, people, 1)), rng.normal(size=(2, people, 1))
        person = numpy.sqrt(PERSON) * shared + numpy.sqrt(1 - PERSON) * own
        noise = rng.normal(size=(2, people, rows))
        scores = numpy.sqrt(PERSON) * person + numpy.sqrt(1 - PERSON) * noise + apart * positive[None, :, None]
        blocks = group_draws(people, Resampling(draws=draws, seed=dataset))
        times = numpy.stack([numpy.bincount(d, minlength=people) for b in blocks for d in b]).astype(float)
        times = times[(times @ positive > 0) & (times @ ~positive > 0)]
        first, second = (drawn_metrics(score, positive, apart, times) for score in scores)
        third = drawn_metrics(scores[1] - (apart - less) * positive[:, None], positive, less, times)
        cases = ((first, truth), (first - second, 0 * truth), (first - third, truth - other))
        for i, (found, true) in enumerate(cases):
            low, high = numpy.percentile(found, [2.5, 97.5], axis=1)
            count[i] += (true < low) | (true > high)
    return count / datasets


def main() -> None:
    """Print the worst share missed by metric and AUROC, and the fewest people of a label that meet the rule."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", type=int, default=3000)
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--auroc", type=float, nargs="+", choices=AREAS, default=list(AREAS))
    asked = parser.parse_args()
    cells = [
        (each, people, kind, asked.datasets, asked.draws, asked.seed)
        for each in reversed(EACH)
        for kind in itertools.product(asked.auroc, ROWS)
        for people in PEOPLE
        if 2 * each <= people
    ]
    print(" ".join(["of a label", " AUROC", f"{'what':>8}", *(f"{name:>17}" for name in METRICS)]))
    held: dict[tuple[int, float], list[numpy.ndarray]] = {}
    with ProcessPoolExecutor(asked.jobs) as pool:
        for (each, _, (area, _), *_), found in zip(cells, pool.map(missed, cells), strict=True):
            held.setdefault((each, area), []).append(found)
            if len(held[each, area]) == sum((cell[0], cell[2][0]) == (each, area) for cell in cells):
                for what, worst in zip(WHAT, numpy.max(held[each, area], axis=0), strict=True):
                    shares = " ".join(f"{share:17.3f}" for share in worst)
                    print(f"{each:10} {area:6.2f} {what:>8} {shares}", flush=True)
    for (i, what), (at, name) in itertools.product(enumerate(WHAT), enumerate(METRICS)):
        worst_of = {each: max(f[i, at] for (e, _), found in held.items() if e == each for f in found) for each in EACH}
        meets = {e: s + ERRORS * numpy.sqrt(s * (1 - s) / asked.datasets) <= CEILING for e, s in worst_of.items()}
        fewest = [e for e in EACH if all(meets[more] for more in EACH if more >= e)]
        print(f"{what} of {name}: {fewest[0] if fewest else 'more than tried'}")


if __name__ == "__main__":
    main()
