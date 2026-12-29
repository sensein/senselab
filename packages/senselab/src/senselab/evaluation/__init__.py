"""Evaluate tools on your own data: compare and check them, check a split, score classifiers, choose a band."""

from senselab.evaluation.bands import BandChoice, KnownPerson, ToCheck, choose_band
from senselab.evaluation.classification import ClassificationReport, LabelScore, Score, classification_report
from senselab.evaluation.comparison import ONE_RECORDING_EACH, CompareSettings, compare
from senselab.evaluation.conditions import Condition, PictureRecipe, SoundRecipe, conditions
from senselab.evaluation.detection import (
    DetectionReport,
    DetectionScore,
    DetectionSettings,
    PresenceScore,
    detection_report,
)
from senselab.evaluation.resampling import Resampling
from senselab.evaluation.results import Comparison
from senselab.evaluation.robustness import CheckSettings, RobustnessCheck, check_robustness
from senselab.evaluation.splits import Splits, SplitViolation
from senselab.evaluation.table import Table
from senselab.evaluation.tools import Tool

__all__ = [
    "ONE_RECORDING_EACH",
    "BandChoice",
    "CheckSettings",
    "ClassificationReport",
    "CompareSettings",
    "Comparison",
    "Condition",
    "DetectionReport",
    "DetectionScore",
    "DetectionSettings",
    "LabelScore",
    "KnownPerson",
    "PictureRecipe",
    "PresenceScore",
    "Resampling",
    "RobustnessCheck",
    "Score",
    "SoundRecipe",
    "SplitViolation",
    "Splits",
    "Table",
    "ToCheck",
    "Tool",
    "check_robustness",
    "choose_band",
    "classification_report",
    "compare",
    "conditions",
    "detection_report",
]
