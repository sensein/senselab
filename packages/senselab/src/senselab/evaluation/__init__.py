"""Evaluate tools and models on your own data: compare tools, check that they run, check a split, score a classifier."""

from senselab.evaluation.classification import ClassificationReport, LabelScore, Score, classification_report
from senselab.evaluation.comparison import ONE_RECORDING_EACH, CompareSettings, compare
from senselab.evaluation.conditions import Condition, PictureRecipe, SoundRecipe, conditions
from senselab.evaluation.resampling import Resampling
from senselab.evaluation.results import Comparison
from senselab.evaluation.robustness import CheckSettings, RobustnessCheck, check_robustness
from senselab.evaluation.splits import Splits, SplitViolation
from senselab.evaluation.table import Table
from senselab.evaluation.tools import Tool

__all__ = [
    "ONE_RECORDING_EACH",
    "CheckSettings",
    "ClassificationReport",
    "CompareSettings",
    "Comparison",
    "Condition",
    "LabelScore",
    "PictureRecipe",
    "Resampling",
    "RobustnessCheck",
    "Score",
    "SoundRecipe",
    "SplitViolation",
    "Splits",
    "Table",
    "Tool",
    "check_robustness",
    "classification_report",
    "compare",
    "conditions",
]
