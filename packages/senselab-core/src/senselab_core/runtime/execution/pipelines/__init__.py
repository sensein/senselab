"""DRAFT: a pipeline as a function. Its calls of tools are steps of a workflow that pydra constructs (`Pipeline`)."""

from senselab_core.runtime.execution.pipelines.build import BUILD, add, route
from senselab_core.runtime.execution.pipelines.definition import FunctionBuiltWith, Pipeline, Written
from senselab_core.runtime.execution.pipelines.result import pipeline_result
from senselab_core.runtime.execution.pipelines.values import (
    Marked,
    Outputs,
    StepValue,
    StepValueError,
    Unknown,
    each,
    gather,
)

__all__ = [
    "BUILD",
    "FunctionBuiltWith",
    "Marked",
    "Outputs",
    "Pipeline",
    "StepValue",
    "StepValueError",
    "Unknown",
    "Written",
    "add",
    "each",
    "gather",
    "pipeline_result",
    "route",
]
