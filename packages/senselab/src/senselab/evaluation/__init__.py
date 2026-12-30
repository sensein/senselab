"""Evaluate tools on your own data: compare and check them, check a split, score classifiers, choose a band."""

from senselab.evaluation.bands import BandChoice, KnownPerson, ToCheck, choose_band
from senselab.evaluation.boxes import BoxReport, box_report
from senselab.evaluation.classification import (
    ClassificationReport,
    ClassifierComparison,
    Difference,
    LabelScore,
    Score,
    classification_report,
    compare_classifiers,
)
from senselab.evaluation.comparison import ONE_RECORDING_EACH, CompareSettings, compare
from senselab.evaluation.conditions import Condition, PictureRecipe, SoundRecipe, conditions
from senselab.evaluation.delong import DeLong, DeLongSettings, delong
from senselab.evaluation.detection import (
    DetectionReport,
    DetectionScore,
    DetectionSettings,
    PresenceScore,
    detection_report,
)
from senselab.evaluation.holm import HolmAdjustment, holm
from senselab.evaluation.resampling import Resampling
from senselab.evaluation.results import Comparison, Comparisons
from senselab.evaluation.robustness import CheckSettings, RobustnessCheck, check_robustness
from senselab.evaluation.splits import Splits, SplitViolation
from senselab.evaluation.table import Table
from senselab.evaluation.tools import Tool

__all__ = [
    "ONE_RECORDING_EACH",
    "BandChoice",
    "BoxReport",
    "CheckSettings",
    "ClassificationReport",
    "ClassifierComparison",
    "CompareSettings",
    "Comparison",
    "Comparisons",
    "Condition",
    "DeLong",
    "DeLongSettings",
    "DetectionReport",
    "DetectionScore",
    "DetectionSettings",
    "Difference",
    "HolmAdjustment",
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
    "box_report",
    "check_robustness",
    "choose_band",
    "classification_report",
    "compare",
    "compare_classifiers",
    "conditions",
    "delong",
    "detection_report",
    "holm",
]
