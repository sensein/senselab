"""What a comparison returns: its rows, how it was made, and the text it prints as."""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from typing import Any, Literal

from senselab_core.kernel._base import value_digest

from senselab.evaluation._output import bullets, data_frame, plain, text_table
from senselab.evaluation.tools import NoValue, ToolRow

Outcome = Literal["scored", "not_scorable", "unscored"] | NoValue
"""What became of one tool on one recording.

`failed`: the tool raised or gave something unreadable. `not_scorable`: it gave an output the metric has no value for.
`unscored`: it gave an output and there is no reference.
"""

OUTCOMES: tuple[Outcome, ...] = (
    "scored",
    "not_scorable",
    "failed",
    "refused",
    "absent",
    "not_run",
    "missing",
    "unscored",
)

AGREEMENT_CAVEAT = (
    "Agreement is not accuracy: tools can agree and be wrong, and a tool that always answers the same is perfectly "
    "stable."
)


@dataclass(frozen=True)
class ItemRow:
    """One tool on one recording, its value and the parts of it, or the fault of the tool or the metric."""

    tool: str
    item: str
    group: str
    outcome: Outcome
    value: float | None = None
    numerator: float | None = None
    denominator: float | None = None
    fault: str | None = None
    fault_type: str | None = None
    message: str = ""


@dataclass(frozen=True)
class Estimate:
    """A value pooled over `items` recordings of `groups` people, and its interval, or the `reason` one of them is None.

    Without `group`, each recording counts as a group. `largest_share` is the part of the metric's numerator that one
    group makes: with .38, one person makes 38 % of a tool's errors. It is None without `group`, for a metric with no
    numerator, for a sum of 0 and for a difference.
    """

    value: float | None
    low: float | None
    high: float | None
    reason: str | None
    groups: int
    items: int
    largest_share: float | None


@dataclass(frozen=True)
class ScoreRow:
    """How one tool did.

    Compare tools by `shared`: it is over the recordings every tool scored, leaving out a tool that scored none.
    `own` is over all this tool scored, so a tool that failed on the hard recordings looks better by it. The rest
    counts the recordings by outcome.
    """

    tool: str
    shared: Estimate
    own: Estimate
    scored: int
    not_scorable: int
    failed: int
    refused: int
    absent: int
    not_run: int
    missing: int
    unscored: int


@dataclass(frozen=True)
class PairRow(Estimate):
    """Two tools on the `items` recordings both have a value for, `left_out` of the others.

    In `differences`, `value` is the first tool's pooled value minus the second's. In `agreement` it is the metric
    between their outputs, each taken as the reference once.
    """

    first: str
    second: str
    left_out: int


@dataclass(frozen=True)
class DisagreementRow:
    """The mean metric between the tools' outputs for one recording, over `compared` of the `expected` ordered pairs."""

    item: str
    group: str
    value: float | None
    compared: int
    expected: int


ESTIMATE = tuple(f.name for f in fields(Estimate))
"""The fields of an `Estimate`."""

TABLES: Mapping[str, type] = {
    "scores": ScoreRow,
    "differences": PairRow,
    "agreement": PairRow,
    "disagreements": DisagreementRow,
    "items": ItemRow,
    "tools": ToolRow,
}
"""The tables of a `Comparison`, each with the type of its rows."""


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
        items: One row per tool and recording, with the message of each error.
        tools: How each tool was run, and its time.
        outputs: What each tool gave, by tool and record id, as the metric read it.
        settings: The settings used, the seed among them.
        versions: The versions of senselab and its parts.
        notes: What to know before reading the numbers.
        digest: Identifies the rows and settings; times, reuse and error messages are not part of it.
    """

    metric: str
    metric_params: Mapping[str, object]
    scores: tuple[ScoreRow, ...]
    differences: tuple[PairRow, ...]
    agreement: tuple[PairRow, ...]
    disagreements: tuple[DisagreementRow, ...]
    items: tuple[ItemRow, ...]
    tools: tuple[ToolRow, ...]
    outputs: Mapping[str, Mapping[str, object]] = field(repr=False)
    settings: Mapping[str, object]
    versions: Mapping[str, str]
    notes: tuple[str, ...]
    digest: str = field(init=False)

    def __post_init__(self) -> None:
        """Compute the digest."""
        content = {
            "metric": [self.metric, plain(self.metric_params)],
            "items": [plain(replace(row, message="")) for row in self.items],
            "tools": [[t.tool, t.kind, t.what, t.model, t.weights, plain(t.params), t.backend] for t in self.tools],
            "settings": plain(self.settings),
            "disagreements": plain(self.disagreements),
            "agreement": plain(self.agreement),
        }
        object.__setattr__(self, "digest", value_digest("evaluation.comparison", content))

    def to_dict(self) -> dict[str, Any]:
        """Return the comparison as plain JSON values, without `outputs`, which can be of any type."""
        return {f.name: plain(getattr(self, f.name)) for f in fields(self) if f.name != "outputs"}

    def to_frame(self, name: str) -> Any:  # noqa: ANN401 - a pandas data frame
        """Return the table `name`, one of `TABLES`, as a data frame; `scores` has `shared_` and `own_` columns.

        Raises:
            ValueError: `name` is none of them.
            MissingExtra: pandas is not installed.
        """
        return data_frame(
            name, {table: (_columns(row), map(_flat, getattr(self, table))) for table, row in TABLES.items()}
        )

    def __str__(self) -> str:
        """Return the tables a reader needs first, as text; no output and no error message is in it."""
        groups = f", {len({i.group for i in self.items})} groups" if self.settings.get("group") else ""
        parts = [f"{self.metric} on {len({i.item for i in self.items})} recordings{groups}"]
        parts.append(_scores_text(self.scores) if self.scores else _outcomes_text(self.items))
        if self.differences:
            parts.append(_pairs_text("Differences, first minus second, on the recordings both have", self.differences))
        if self.agreement:
            parts.append(_pairs_text("Agreement: the metric between the outputs of two tools", self.agreement))
            parts.append(AGREEMENT_CAVEAT)
        estimates = [*(e for s in self.scores for e in (s.shared, s.own)), *self.differences, *self.agreement]
        parts.append(bullets("Problems", _problems(self)))
        parts.append(bullets("No interval", dict.fromkeys(e.reason for e in estimates if e.items and e.reason)))
        parts.append(bullets("Notes", self.notes))
        return "\n\n".join(part for part in parts if part)


def _columns(row: type) -> list[str]:
    parts = {f.name: ESTIMATE if f.type is Estimate else () for f in fields(row)}
    return [column for name, held in parts.items() for column in ([f"{name}_{part}" for part in held] or [name])]


def _flat(row: object) -> dict[str, object]:
    """Return a row's values by column, those of an estimate it holds under the estimate's name and its own."""
    flat: dict[str, object] = {}
    for name, value in plain(row).items():
        held = isinstance(value, dict) and value.keys() == set(ESTIMATE)
        flat |= {f"{name}_{part}": of for part, of in value.items()} if held else {name: value}
    return flat


def _number(value: float | None) -> str:
    return "-" if value is None else f"{value:.4g}"


def _bounds(row: Estimate) -> str:
    return "-" if row.low is None else f"{_number(row.low)} to {_number(row.high)}"


def _scores_text(rows: Sequence[ScoreRow]) -> str:
    """Return the scores: over the recordings every tool scored first and, where these are fewer, over each own."""
    shown = [c for c in OUTCOMES if c == "scored" or any(getattr(r, c) for r in rows)]
    shares = any(r.own.largest_share is not None for r in rows)
    shared = max(r.shared.items for r in rows)
    alike = all(r.shared.items == r.own.items for r in rows if r.own.items)
    titles = ["value"] if alike else [f"on the {shared} all scored", "on its own"]
    header = [name for title in titles for name in (title, "interval", *(["largest group"] if shares else []))]
    table = text_table(
        ["tool", *header, *(c.replace("_", " ") for c in shown)],
        (
            [r.tool]
            + [cell for e in ([r.own] if alike else [r.shared, r.own]) for cell in _estimate_cells(e, shares=shares)]
            + [str(getattr(r, c)) for c in shown]
            for r in rows
        ),
    )
    said = []
    if not alike:
        said.append(
            f"The tools scored different recordings. Compare them on the {shared} that all scored; a value on its own "
            "recordings leaves out those the tool has no value for."
        )
    if shares:
        said.append("largest group: the part of a tool's errors that one group makes (of the metric's numerator).")
    return bullets(table, said) or table


def _estimate_cells(row: Estimate, *, shares: bool) -> list[str]:
    share = "-" if row.largest_share is None else f"{row.largest_share:.0%}"
    return [_number(row.value), _bounds(row), *([share] if shares else [])]


def _outcomes_text(items: Sequence[ItemRow]) -> str:
    counted = Counter((i.tool, i.outcome) for i in items)
    kinds = [o for o in OUTCOMES if any(kind == o for _, kind in counted)]
    names = ["gave an output" if k == "unscored" else k.replace("_", " ") for k in kinds]
    tools = dict.fromkeys(i.tool for i in items)
    return text_table(["tool", *names], ([t, *(str(counted[t, k]) for k in kinds)] for t in tools))


def _pairs_text(title: str, rows: Sequence[PairRow]) -> str:
    return f"{title}\n" + text_table(
        ["first", "second", "value", "interval", "recordings", "left out"],
        ([r.first, r.second, _number(r.value), _bounds(r), str(r.items), str(r.left_out)] for r in rows),
        names=2,
    )


def _problems(result: Comparison) -> list[str]:
    """Return a line per refused tool, and per type of error of a tool, with how many recordings it took."""
    refused = [f"{t.tool} could not run here: {t.refusal}" for t in result.tools if t.refusal]
    said = {"failed": "failed", "not_scorable": "gave an output the metric cannot score"}
    alike = Counter((i.tool, said[i.outcome], i.fault_type) for i in result.items if i.outcome in said)
    faults = [f"{tool} {what} on {n}: {kind}" for (tool, what, kind), n in alike.items()]
    return [*refused, *faults, *(["the message of each error is in the table `items`"] if faults else [])]
