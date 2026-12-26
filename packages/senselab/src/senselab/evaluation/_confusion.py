"""Label metrics from a confusion matrix: a row per true label, a column per label and a last one for no prediction."""

import numpy


def confusion(truth: numpy.ndarray, predicted: numpy.ndarray, labels: int) -> numpy.ndarray:
    """Return the `(labels, labels + 1)` counts of label positions; a `predicted` of `labels` is no prediction."""
    columns = labels + 1
    return numpy.bincount(truth * columns + predicted, minlength=labels * columns).reshape(labels, columns)


def _ratio(top: numpy.ndarray, bottom: numpy.ndarray) -> numpy.ndarray:
    """Return `top / bottom`, NaN where `bottom` is 0."""
    ratio = numpy.full(len(top), numpy.nan)
    numpy.divide(top, bottom, out=ratio, where=bottom > 0)
    return ratio


def per_label(matrix: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    """Return each label's precision, recall and F1.

    Precision is NaN for a label never predicted, recall and F1 for one with no examples.
    """
    hits = numpy.diagonal(matrix)
    examples, predicted = matrix.sum(axis=1), matrix[:, :-1].sum(axis=0)
    f1 = numpy.where(examples > 0, _ratio(2 * hits, predicted + examples), numpy.nan)
    return _ratio(hits, predicted), _ratio(hits, examples), f1


def matthews(matrix: numpy.ndarray) -> float:
    """Return the Matthews correlation for any number of labels, 0 when one holds every row or every prediction."""
    examples, predicted = matrix.sum(axis=1).astype(float), matrix.sum(axis=0).astype(float)
    rows = examples.sum()
    spread = (rows**2 - examples @ examples) * (rows**2 - predicted @ predicted)
    if spread == 0:
        return 0.0
    return float((numpy.trace(matrix) * rows - examples @ predicted[:-1]) / numpy.sqrt(spread))
