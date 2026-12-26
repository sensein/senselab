"""Judging tools: compare them on your own recordings."""

from senselab.evaluation.comparison import CompareSettings, compare
from senselab.evaluation.resampling import Resampling
from senselab.evaluation.results import Comparison
from senselab.evaluation.tools import Tool

__all__ = ["CompareSettings", "Comparison", "Resampling", "Tool", "compare"]
