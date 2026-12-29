"""How a score ranks the rows of one label above the others: each row's part, and AUROC and PR-AUC by row weights."""

import numpy
from scipy.stats import rankdata


def placements(score: numpy.ndarray, positive: numpy.ndarray) -> numpy.ndarray:
    """Return for each row the share of the other label's rows it is ranked on the right side of, a tie as one half.

    The mean over the positive rows is the AUROC, as is the mean over the others. Both labels have a row.
    """
    ranks, found = rankdata(score), numpy.empty(len(score))
    for side in (positive, ~positive):
        found[side] = (ranks[side] - rankdata(score[side])) / (~side).sum()
    found[~positive] = 1 - found[~positive]
    return found


def weighted_metrics(
    score: numpy.ndarray, positive: numpy.ndarray, weights: numpy.ndarray
) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Return AUROC and average precision for each row of `weights`, `(draws, rows)`; NaN where a label weighs 0.

    They are those of scikit-learn with `sample_weight`, for many weights in one call.
    """
    order = numpy.argsort(-score, kind="stable")
    ends = numpy.append(numpy.flatnonzero(numpy.diff(score[order])), len(score) - 1)
    held, right = weights[:, order].astype(float), positive[order]
    hits, false = (numpy.cumsum(held * side, axis=1)[:, ends] for side in (right, ~right))
    gained, lost = (numpy.diff(found, axis=1, prepend=0.0) for found in (hits, false))
    above = hits + false
    precision = numpy.divide(hits, above, out=numpy.zeros_like(hits), where=above > 0)
    both = hits[:, -1] * false[:, -1]
    absent = numpy.full(len(weights), numpy.nan)
    auroc = numpy.divide((lost * (hits - gained / 2)).sum(axis=1), both, out=absent.copy(), where=both > 0)
    average = numpy.divide((gained * precision).sum(axis=1), hits[:, -1], out=absent, where=both > 0)
    return auroc, average
