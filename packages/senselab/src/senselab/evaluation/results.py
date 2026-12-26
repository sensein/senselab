"""What a comparison returns: its rows, how it was made, and the text it prints as."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from typing import Any, Literal

from senselab_core.kernel._base import value_digest
from senselab_core.runtime.execution.results import MissingExtra

from senselab.evaluation.tools import NoValue, ToolRow

Outcome = Literal["scored", "unscored"] | NoValue
"""What became of one tool on one recording; `unscored`: it gave an output and there is no reference."""

AGREEMENT_CAVEAT = (
    "Agreement is not accuracy: tools can agree and be wrong, and a tool that always answers the same is perfectly "
    "stable."
)


@dataclass(frozen=True)
class ItemRow:
    """One tool on one recording. `stage` says whether the `tool` or the `metric` failed; the parts are the value's."""

    tool: str
    item: str
    group: str
    outcome: Outcome
    value: float | None = None
    numerator: float | None = None
    denominator: float | None = None
    seconds: float | None = None
    reused: bool = False
    stage: Literal["tool", "metric"] | None = None
    fault: str | None = None
    fault_type: str | None = None
    message: str = ""


@dataclass(frozen=True)
class ScoreRow:
    """A tool's pooled value over its `valued` recordings, with the count of every outcome beside it.

    `valued` is `scored` plus the failures given `failure_value`. `low` and `high` are NaN when `withheld` says why.
    `faults` counts the faults by class, and `timed` recordings took `seconds` together.
    """

    tool: str
    value: float | None
    low: float
    high: float
    withheld: str | None
    groups: int
    valued: int
    scored: int
    failed: int
    refused: int
    absent: int
    not_run: int
    missing: int
    unscored: int
    faults: Mapping[str, int]
    seconds: float | None
    timed: int


@dataclass(frozen=True)
class PairRow:
    """Two tools on the `items` recordings both have a value for, `left_out` of the others.

    In `differences`, `value` is the first tool's pooled value minus the second's. In `agreement` it is the metric
    between their outputs, each taken as the reference once.
    """

    first: str
    second: str
    value: float | None
    low: float
    high: float
    withheld: str | None
    groups: int
    items: int
    left_out: int


@dataclass(frozen=True)
class DisagreementRow:
    """The mean metric between the tools' outputs for one recording, over `compared` of the `expected` ordered pairs."""

    item: str
    group: str
    value: float | None
    compared: int
    expected: int


TABLES = ("scores", "differences", "agreement", "disagreements", "items", "tools")
"""The tables of a `Comparison`."""


@dataclass(frozen=True)
class Comparison:
    """How several tools did on the same recordings.

    Attributes:
        metric: The metric and its version.
        metric_params: The metric's params.
        scores: One row per tool; none without references.
        differences: One row per pair of tools, on the recordings both have a value for.
        agreement: One row per pair of tools: the metric between their outputs. It is not a score.
        disagreements: The recordings, those on which the tools' outputs are furthest apart first.
        items: One row per tool and recording.
        tools: How each tool was run.
        settings: The settings used, the seed among them.
        versions: The versions of senselab and its parts.
        notes: What to know before reading the numbers.
        digest: Identifies the rows and settings; times and reuse are not part of it.
    """

    metric: str
    metric_params: Mapping[str, object]
    scores: tuple[ScoreRow, ...]
    differences: tuple[PairRow, ...]
    agreement: tuple[PairRow, ...]
    disagreements: tuple[DisagreementRow, ...]
    items: tuple[ItemRow, ...]
    tools: tuple[ToolRow, ...]
    settings: Mapping[str, object]
    versions: Mapping[str, str]
    notes: tuple[str, ...]
    digest: str = field(init=False)

    def __post_init__(self) -> None:
        """Compute the digest."""
        held = [_fields(row, without=("seconds", "reused")) for row in self.items]
        described = [[t.tool, t.kind, t.what, t.model, t.weights, dict(t.params), t.backend] for t in self.tools]
        content = {
            "metric": [self.metric, dict(self.metric_params)],
            "items": held,
            "tools": described,
            "settings": dict(self.settings),
            "disagreements": [_fields(row) for row in self.disagreements],
            "agreement": [_fields(row) for row in self.agreement],
        }
        object.__setattr__(self, "digest", value_digest("evaluation.comparison", content))

    def to_frame(self, table: str) -> Any:  # noqa: ANN401 - a pandas DataFrame
        """Return one of the tables (`TABLES`) as a data frame.

        Raises:
            ValueError: `table` names none.
            MissingExtra: pandas is not installed.
        """
        if table not in TABLES:
            raise ValueError(f"no table {table!r}; the tables are {', '.join(TABLES)}")
        try:
            import pandas  # noqa: PLC0415 - optional
        except ImportError as error:
            raise MissingExtra("pandas") from error
        return pandas.DataFrame([_fields(row) for row in getattr(self, table)])

    def __str__(self) -> str:
        """Return the tables a reader needs first, as text."""
        recordings = len(self.disagreements) or len({i.item for i in self.items})
        parts = [f"{self.metric} on {recordings} recordings, {len({i.group for i in self.items})} groups"]
        if self.scores:
            parts.append(_scores_text(self.scores))
        elif self.items:
            parts.append(_outcomes_text(self.items))
        if self.differences:
            parts.append(_pairs_text("Differences, first minus second, on the recordings both have", self.differences))
        if self.agreement and not self.scores:
            parts.append(_pairs_text("Agreement: the metric between the outputs of two tools", self.agreement))
            parts.append(AGREEMENT_CAVEAT)
        parts.extend(_lines("Problems", _problems(self)))
        parts.extend(_lines("Intervals withheld", _withheld([*self.scores, *self.differences, *self.agreement])))
        parts.extend(_lines("Notes", self.notes))
        return "\n\n".join(parts)


def _fields(row: Any, without: Sequence[str] = ()) -> dict[str, object]:  # noqa: ANN401 - a dataclass instance
    held = {f.name: getattr(row, f.name) for f in fields(row) if f.name not in without}
    return {name: dict(value) if isinstance(value, Mapping) else value for name, value in held.items()}


def _number(value: float | None) -> str:
    return "-" if value is None else f"{value:.4g}"


def _bounds(row: ScoreRow | PairRow) -> str:
    return "withheld" if row.withheld else f"{_number(row.low)} to {_number(row.high)}"


def _table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    cells = [list(header), *(list(row) for row in rows)]
    widths = [max(len(row[i]) for row in cells) for i in range(len(header))]
    return "\n".join("  ".join(cell.ljust(w) for cell, w in zip(row, widths, strict=True)).rstrip() for row in cells)


def _scores_text(rows: Sequence[ScoreRow]) -> str:
    counts = ("scored", "failed", "refused", "absent", "not_run", "missing", "unscored")
    shown = [c for c in counts if c == "scored" or any(getattr(r, c) for r in rows)]
    return _table(
        ["tool", "value", "interval", "groups", *shown, "seconds"],
        (
            [r.tool, _number(r.value), _bounds(r), str(r.groups), *(str(getattr(r, c)) for c in shown)]
            + [_number(r.seconds)]
            for r in rows
        ),
    )


def _outcomes_text(items: Sequence[ItemRow]) -> str:
    tools = list(dict.fromkeys(i.tool for i in items))
    kinds = list(dict.fromkeys(i.outcome for i in items))
    counted = {(t, k): sum(i.tool == t and i.outcome == k for i in items) for t in tools for k in kinds}
    names = ["gave an output" if k == "unscored" else k for k in kinds]
    return _table(["tool", *names], ([t, *(str(counted[t, k]) for k in kinds)] for t in tools))


def _pairs_text(title: str, rows: Sequence[PairRow]) -> str:
    return f"{title}\n" + _table(
        ["first", "second", "value", "interval", "recordings", "left out"],
        ([r.first, r.second, _number(r.value), _bounds(r), str(r.items), str(r.left_out)] for r in rows),
    )


def _lines(title: str, lines: Sequence[str]) -> list[str]:
    return ["\n".join([title, *(f"- {line}" for line in lines)])] if lines else []


def _withheld(rows: Sequence[ScoreRow | PairRow]) -> list[str]:
    """Return a line per distinct reason."""
    return list(dict.fromkeys(r.withheld for r in rows if r.withheld))


def _problems(result: Comparison) -> list[str]:
    """Return a line per refused tool, and per distinct fault of a tool, with how many recordings it took."""
    refused = [f"{t.tool} could not run here: {t.refusal}" for t in result.tools if t.refusal]
    alike: dict[tuple[str, str, str, str], int] = {}
    for item in result.items:
        if item.outcome == "failed":
            key = (
                item.tool,
                "the metric" if item.stage == "metric" else "the tool",
                item.fault_type or "",
                item.message,
            )
            alike[key] = alike.get(key, 0) + 1
    faults = [f"{tool}: {stage} failed on {n}: {kind}: {said}" for (tool, stage, kind, said), n in alike.items()]
    return [*refused, *faults]
