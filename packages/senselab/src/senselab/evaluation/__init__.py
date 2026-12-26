"""Evaluate tools and models on your own data: compare tools, check a table's split, and score a classifier."""

from senselab.evaluation.classification import ClassificationReport, LabelScore, Score, classification_report
from senselab.evaluation.comparison import ONE_RECORDING_EACH, CompareSettings, compare
from senselab.evaluation.resampling import Resampling
from senselab.evaluation.results import Comparison
from senselab.evaluation.splits import Splits, SplitViolation
from senselab.evaluation.table import Table
from senselab.evaluation.tools import Tool

__all__ = [
    "ONE_RECORDING_EACH",
    "ClassificationReport",
    "CompareSettings",
    "Comparison",
    "LabelScore",
    "Resampling",
    "Score",
    "SplitViolation",
    "Splits",
    "Table",
    "Tool",
    "classification_report",
    "compare",
]
