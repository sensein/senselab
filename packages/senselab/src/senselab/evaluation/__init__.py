"""Evaluate models on your own rows: what a table holds, whether its split leaks, and how well a classifier does."""

from senselab.evaluation.splits import Splits, SplitViolation
from senselab.evaluation.table import Table

__all__ = ["SplitViolation", "Splits", "Table"]
