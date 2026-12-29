"""`signal.select_rows` and `signal.select_embeddings`: the rows that a rule on a label or on a column keeps.

Their backends `numpy` and the worker of both (`load`, `handle`) are this module; `selected` applies the rule.
"""

from collections.abc import Mapping
from typing import Any

import numpy
from pydantic import ConfigDict, Field, model_validator
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.results import EmbeddingRows, Intervals
from senselab_worker.faults import ContentFault

from senselab.signal.tasks import series
from senselab.signal.tasks.columns import COMPARISONS, Op, column_of, missing, rows_of

WORKER_MODULE = "senselab.signal.tasks.select_rows"


class SelectRowsParams(TaskParams):
    """Params of `signal.select_rows` and `signal.select_embeddings`: `labels`, or a `column` compared with a `value`.

    A comparison is whole: `column`, `op`, `value`, and `unit`. `if_missing` belongs to it.
    """

    model_config = ConfigDict(
        json_schema_extra={"anyOf": [{"required": ["labels"]}, {"required": ["column", "op", "value", "unit"]}]}
    )

    labels: tuple[str, ...] | None = Field(
        default=None,
        min_length=1,
        description="Keep the rows with one of these labels; a label that is a number is given as its digits.",
        examples=[["P0"]],
        json_schema_extra={"contract_probe": ["spk0"]},
    )
    column: str | None = Field(
        default=None,
        min_length=1,
        description="Keep the rows whose value in this column fulfills the comparison.",
        examples=["track"],
    )
    op: Op | None = Field(
        default=None,
        description="The comparison of the row's value with `value`, exact, with no tolerance.",
        examples=["=="],
    )
    value: float | None = Field(
        default=None, allow_inf_nan=False, description="The number the row's value is compared with.", examples=[1.0]
    )
    unit: str | None = Field(
        default=None,
        min_length=1,
        description="The unit of `value`, which must be the column's own.",
        examples=["1"],
    )
    if_missing: bool = Field(
        default=False,
        description="Whether a row without a value in the column is kept.",
        examples=[False],
    )

    @model_validator(mode="after")
    def _one_whole_rule(self) -> "SelectRowsParams":
        comparison = {"column": self.column, "op": self.op, "value": self.value, "unit": self.unit}
        without = [name for name, given in comparison.items() if given is None]
        if self.labels is not None:
            if len(without) < len(comparison) or self.if_missing:
                raise ValueError("the rule is `labels` or a comparison, not both; for both, select twice")
        elif without:
            raise ValueError(f"give `labels`, or `column`, `op`, `value`, and `unit`; {without} are not given")
        return self


@task(name="signal.select_rows", version="1", kind="transform")
class SelectRows:
    """The rows that fulfill one rule, whole and in their order: `labels`, or a comparison of a `column` with a `value`.

    A row without a value in the column, a NaN or the lowest level in a `dB` or `dBFS` column, is left out, or kept with
    `if_missing`. When no row is left, `rows` is empty and keeps its columns. A column that is not there, or is in
    another unit than `unit`, is refused.
    """

    inputs = {"rows": Intervals}
    outputs = {"rows": Intervals}
    Params = SelectRowsParams


@task(
    name="signal.select_embeddings",
    version="1",
    kind="transform",
    same_rows=("rows", "embeddings"),
)
class SelectEmbeddings:
    """The rows that fulfill one rule, as `signal.select_rows` finds them, and their embeddings.

    `embeddings` has a row for each of `rows`, in the same order, as `video.face_embeddings` gives them. They are paired
    by the number of their row alone, so rows and embeddings selected apart would no longer belong together. Another
    number of embeddings than rows is refused.
    """

    inputs = {"rows": Intervals, "embeddings": EmbeddingRows}
    outputs = {"rows": Intervals, "embeddings": EmbeddingRows}
    Params = SelectRowsParams


@series.host_backend("signal.select_rows", WORKER_MODULE, requirements=("numpy",))
class Numpy:
    """The rule on rows in numpy."""


@series.host_backend("signal.select_embeddings", WORKER_MODULE, requirements=("numpy",))
class NumpyEmbeddings:
    """The rule on rows with embeddings in numpy."""


def selected(rows: Intervals, rule: SelectRowsParams) -> numpy.ndarray:
    """Return which of `rows` fulfill `rule`.

    Raises:
        ContentFault: `rows` has not the column of `rule`, or has it in another unit.
    """
    if rule.labels is not None:
        return numpy.isin(rows.label.astype(str), rule.labels)
    assert rule.column is not None and rule.op is not None and rule.value is not None
    readings, unit = column_of(rows, rule.column, rule.unit, "rows")
    return numpy.where(missing(readings, unit), rule.if_missing, COMPARISONS[rule.op](readings, rule.value))


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _work(inputs: Mapping[str, Any], params: SelectRowsParams) -> dict[str, Any]:
    rows = series.series_of(inputs["rows"])
    kept = selected(rows, params)
    if "embeddings" not in inputs:
        return {"rows": rows_of(rows, kept)}
    every = series.series_of(inputs["embeddings"])
    if len(every.vectors) != len(kept):
        raise ContentFault(f"there are {len(every.vectors)} embeddings for {len(kept)} rows; one for each row")
    chosen = EmbeddingRows(
        vectors=every.vectors[kept],
        missing=tuple(every.missing[i] for i in numpy.flatnonzero(kept)),
        space=every.space,
    )
    return {"rows": rows_of(rows, kept), "embeddings": chosen}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the outputs of each item, `rows` and with embeddings also `embeddings`, in wire form, or its error."""
    return series.run_items(items, params, SelectRowsParams, _work)
