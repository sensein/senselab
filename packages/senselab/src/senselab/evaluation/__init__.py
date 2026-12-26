"""Evaluate models on your own rows: what a table holds, whether its split leaks, and how well a classifier does."""

from senselab.evaluation.classification import ClassificationReport, LabelScore, Score, classification_report
from senselab.evaluation.splits import Splits, SplitViolation
from senselab.evaluation.table import Table

__all__ = [
    "ClassificationReport",
    "LabelScore",
    "Score",
    "SplitViolation",
    "Splits",
    "Table",
    "classification_report",
]
