"""What a comparison returns: its rows, how it was made, and the text it prints as."""

import itertools
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from typing import Any, Literal

from senselab_core.kernel._base import value_digest

from senselab.evaluation._output import bullets, data_frame, p_text, plain, text_table
from senselab.evaluation.scoring import Better
from senselab.evaluation.tools import NoValue, ToolRow

Outcome = Literal["scored", "not_scorable", "unscored"] | NoValue
"""What became of one tool on one recording.

`failed`: the tool raised or gave something unreadable. `refused`: it said that it does not take this recording, or the
whole tool cannot run here. `not_scorable`: it gave an output and the metric
has no value for the recording, be it for the output or the reference.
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


NUMERATORS: dict[Better | None, str] = {
    "lower": "a tool's errors (the metric's numerator)",
    "higher": "a tool's correct finds (the metric's numerator)",
    None: "the metric's numerator",
}
"""What the numerator of a metric counts, by which way the metric is better."""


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
    group makes: with .38, one person makes 38 % of a tool's errors, or of its
    correct finds for a metric such as F1. For a difference it is the part of all the groups'
    differences, added up without their signs. It is None without `group`, for a metric with no numerator and for a sum
    of 0.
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

    The numerators and denominators are the sums behind `shared` and `own`; None for a metric with no such parts.

    `own` is over all the recordings this tool scored: compare it only between tools that scored the same ones, for a
    tool that fails on the hard recordings looks better by it. `shared` is over the recordings every tool scored,
    leaving out a tool that scored none; one tool that fails often leaves few. To compare two tools, read their row in
    `differences`. The rest counts the recordings by outcome.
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
    shared_numerator: float | None = None
    shared_denominator: float | None = None
    own_numerator: float | None = None
    own_denominator: float | None = None


@dataclass(frozen=True)
class PairRow(Estimate):
    """Two tools on the `items` recordings both have a value for, `left_out` of the others.

    In `differences`, `value` is the first tool's pooled value minus the second's, and `p_value` the two-sided p-value
    of no difference, from the draws of the interval; it is None without an interval, and not adjusted for the number of
    pairs. In `agreement`, `value` is the metric between their outputs, each taken as the reference once, and there is
    no p-value.
    """

    first: str
    second: str
    left_out: int
    p_value: float | None = None


@dataclass(frozen=True)
class DisagreementRow:
    """The mean metric between the tools' outputs for one recording, over `compared` of the `expected` ordered pairs."""

    item: str
    group: str
    value: float | None
    compared: int
    expected: int


NOTHING = "the recordings have nothing to count"
"""Why a ratio over a denominator of 0 has no value."""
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
        better: Whether `lower` or `higher` is better, None when the metric does not say.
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
    better: Better | None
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
        better = f" ({self.better} is better)" if self.better else ""
        title = f"{self.metric}{_measured(self.metric_params)}{better}"
        parts = [f"{title} on {len({i.item for i in self.items})} recordings{groups}"]
        scores = _scores_text(self) if self.scores else _outcomes_text(self.items)
        differences = _differences_text(self.differences) if self.differences else ""
        parts.extend([scores, differences] if _same_recordings(self.scores) else [differences, scores])
        if self.agreement:
            parts.append(_pairs_text("Agreement: the metric between the outputs of two tools", self.agreement))
            parts.append(AGREEMENT_CAVEAT)
        parts.append(bullets("Problems", _problems(self)))
        parts.append(bullets("No interval", _without_interval(self)))
        parts.append(bullets("Notes", self.notes))
        return "\n\n".join(part for part in parts if part)


def _measured(params: Mapping[str, object]) -> str:
    """Return the measure and label of a metric that is not its F1 over every label."""
    measure, label = params.get("measure", "f1"), params.get("label")
    if measure == "f1" and label is None:
        return ""
    return f", {measure}" + ("" if label is None else f" of {label}")


def _same_recordings(rows: Sequence[ScoreRow]) -> bool:
    """Whether all the tools that scored any recording scored the same ones."""
    return all(r.shared.items == r.own.items for r in rows)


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


def _scores_text(result: Comparison) -> str:
    """Return the scores; when the tools scored different recordings, over those all scored and over each tool's own."""
    rows = result.scores
    shown = [c for c in OUTCOMES if c == "scored" or any(getattr(r, c) for r in rows)]
    total = len({i.item for i in result.items})
    short = any(r.own.items < total for r in rows)
    shares = any(r.own.largest_share is not None for r in rows)
    shared, same = max(r.shared.items for r in rows), _same_recordings(rows)
    both = not same and shared > 0
    titles = ["value"] if same else [*([f"on the {shared} all scored"] if both else []), "on its own"]
    header = [name for title in titles for name in (title, "interval", *(["largest group"] if shares else []))]
    table = text_table(
        ["tool", *header, *(["left out"] if short else []), *(c.replace("_", " ") for c in shown)],
        (
            [r.tool]
            + [cell for e in ([r.shared, r.own] if both else [r.own]) for cell in _estimate_cells(e, shares=shares)]
            + ([str(total - r.own.items)] if short else [])
            + [str(getattr(r, c)) for c in shown]
            for r in rows
        ),
    )
    said = [] if same else [_different_recordings(rows, result.items)]
    if shares:
        said.append(f"largest group: the part of {NUMERATORS[result.better]} that one group makes.")
    return bullets(table, said) or table


def _different_recordings(rows: Sequence[ScoreRow], items: Sequence[ItemRow]) -> str:
    """Return how to read the scores of tools that scored different recordings, and which tools scored the fewest."""
    valued = {r.tool: {i.item for i in items if i.tool == r.tool and i.value is not None} for r in rows}
    scored = {tool: held for tool, held in valued.items() if held}
    together, weak = len(set.intersection(*scored.values())), _weak({tool: len(held) for tool, held in scored.items()})
    without = len(set.intersection(*(held for tool, held in scored.items() if tool not in weak)))
    named = f"; without {' and '.join(weak)} it would be {without}" if without > together else ""
    return (
        "The tools scored different recordings, so values in this table cannot be compared down a column unless they "
        "cover the same recordings. To compare two tools, use their row in Differences. All tools together scored "
        f"{together} of {len({i.item for i in items})} recordings{named}."
    )


def _weak(scored: Mapping[str, int]) -> list[str]:
    """Return the tools below the widest gap between the numbers of recordings scored; none when all are equal."""
    counts = sorted(scored.values())
    gap, below = max(((b - a, a) for a, b in itertools.pairwise(counts)), key=lambda found: found[0], default=(0, 0))
    return [tool for tool, count in scored.items() if gap and count <= below]


def _estimate_cells(row: Estimate, *, shares: bool) -> list[str]:
    share = "-" if row.largest_share is None else f"{row.largest_share:.0%}"
    value = "nothing to count" if row.reason == NOTHING else _number(row.value)
    return [value, _bounds(row), *([share] if shares else [])]


def _outcomes_text(items: Sequence[ItemRow]) -> str:
    counted = Counter((i.tool, i.outcome) for i in items)
    kinds = [o for o in OUTCOMES if any(kind == o for _, kind in counted)]
    names = ["gave an output" if k == "unscored" else k.replace("_", " ") for k in kinds]
    tools = dict.fromkeys(i.tool for i in items)
    return text_table(["tool", *names], ([t, *(str(counted[t, k]) for k in kinds)] for t in tools))


def _differences_text(rows: Sequence[PairRow]) -> str:
    table = _pairs_text("Differences, first minus second, on the recordings both have", rows)
    if all(r.largest_share is None for r in rows):
        return table
    said = "largest group: the part one group makes of all the groups' differences, added up without their signs."
    return bullets(table, [said])


def _pairs_text(title: str, rows: Sequence[PairRow]) -> str:
    shares, tested = any(r.largest_share is not None for r in rows), any(r.p_value is not None for r in rows)
    header = ["value", "interval", *(["largest group"] if shares else []), *(["p"] if tested else [])]
    return f"{title}\n" + text_table(
        ["first", "second", *header, "recordings", "left out"],
        (
            [r.first, r.second, *_estimate_cells(r, shares=shares)]
            + [p_text(r.p_value)] * tested
            + [str(r.items), str(r.left_out)]
            for r in rows
        ),
        names=2,
    )


def _without_interval(result: Comparison) -> list[str]:
    """Return a line per reason with whose it is, or without names when it is everybody's."""
    named = [(r.tool, r.own) for r in result.scores]
    if not _same_recordings(result.scores):
        named += [(f"{r.tool} on those all scored", r.shared) for r in result.scores]
    named += [(f"{r.first} and {r.second}", r) for r in (*result.differences, *result.agreement)]
    held = [(name, e.reason) for name, e in named if e.items]
    whose: dict[str, list[str]] = {}
    for name, reason in held:
        if reason:
            whose.setdefault(reason, []).append(name)
    return [r if len(names) == len(held) else f"{', '.join(dict.fromkeys(names))}: {r}" for r, names in whose.items()]


def _problems(result: Comparison) -> list[str]:
    """Return a line per refused tool, and per type of error of a tool, with how many recordings it took."""
    refused = [f"{t.tool} could not run here: {t.refusal}" for t in result.tools if t.refusal]
    alike = Counter(
        (i.tool, i.outcome, i.fault_type)
        for i in result.items
        if i.fault_type and i.outcome in ("failed", "refused", "not_scorable")
    )
    faults = [
        f"{tool} {outcome} {'on ' * (outcome == 'failed')}{n}: {kind}"
        if outcome != "not_scorable"
        else f"the metric has no value for {n} recording{'s' * (n != 1)} of {tool}: {kind}"
        for (tool, outcome, kind), n in alike.items()
    ]
    return [*refused, *faults, *(["the message of each error is in the table `items`"] if faults else [])]


@dataclass(frozen=True)
class Comparisons:
    """The same outputs compared by several metrics.

    Attributes:
        by_metric: The comparison of each metric, under the name it was given.
        notes: What to know before reading them together.
    """

    by_metric: Mapping[str, Comparison]
    notes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return the comparisons as plain JSON values."""
        return {"by_metric": {name: c.to_dict() for name, c in self.by_metric.items()}, "notes": list(self.notes)}

    def to_frame(self, name: str) -> Any:  # noqa: ANN401 - a pandas data frame
        """Return the table `name` of every metric as one data frame, whose first column, `metric`, names it.

        Raises:
            ValueError: `name` is none of `TABLES`.
            MissingExtra: pandas is not installed.
        """
        tables = {
            table: (
                ["metric", *_columns(row)],
                ({"metric": metric} | _flat(r) for metric, c in self.by_metric.items() for r in getattr(c, table)),
            )
            for table, row in TABLES.items()
        }
        return data_frame(name, tables)

    def __str__(self) -> str:
        """Return each metric's comparison under its name, then the notes."""
        parts = [f"== {name} ==\n{comparison}" for name, comparison in self.by_metric.items()]
        return "\n\n".join([*parts, bullets("Notes on several metrics", self.notes)])
