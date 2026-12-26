"""`compare`: several tools on the same recordings, by one metric, with every recording accounted for."""

import itertools
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from importlib.metadata import version
from typing import Annotated

import numpy
from pydantic import AfterValidator, PlainSerializer
from senselab_core.kernel._base import Frozen, FrozenMapping, thawed
from senselab_core.kernel.dataset import Dataset, Record
from senselab_core.kernel.results import Metric
from senselab_core.kernel.time import clocks_in
from senselab_core.runtime.execution.executor import FaultRecord

from senselab.evaluation.pooling import declared_empty, parts, ratio
from senselab.evaluation.resampling import DEFAULTS, Interval, Resampling, group_codes, interval
from senselab.evaluation.results import Comparison, DisagreementRow, ItemRow, PairRow, ScoreRow
from senselab.evaluation.scoring import AnyMetric, Scorer, on_clock
from senselab.evaluation.tools import Answer, AnyTool, Reading, ToolRow, prepare

MIN_GROUPS: int = DEFAULTS["min_groups"]["per_recording"]


class CompareSettings(Frozen):
    """What a comparison rarely needs to change.

    Attributes:
        bind: The record input each port of a task, or argument of a function, reads; by name when empty.
        port: The output of the tasks to judge, when the metric could take several.
        failure_value: The value of a recording the tool failed on; it weighs as much as its reference scored against
            itself. None leaves failures out of the value, counted beside it.
        between_tools: Whether to run the metric between the tools' outputs too, for `agreement` and `disagreements`.
            It takes one more metric per recording and ordered pair of tools.
        intervals: How the intervals are made, the fewest groups one is given for among it (`Resampling`).
    """

    bind: Annotated[Mapping[str, str], AfterValidator(FrozenMapping), PlainSerializer(dict)] = FrozenMapping({})
    port: str | None = None
    failure_value: float | None = None
    between_tools: bool = True
    intervals: Resampling = Resampling(min_groups=MIN_GROUPS)


@dataclass(frozen=True)
class _Pair:
    """One metric to compute: `output`'s value for `item` against `reference`'s; None is the reference itself."""

    item: str
    reference: str | None
    output: str | None


Scores = Mapping[_Pair, Metric | FaultRecord]


def compare(  # noqa: PLR0913 - the tools, the data, the metric, the references, the grouping and the settings
    tools: Mapping[str, AnyTool],
    recordings: Dataset,
    metric: AnyMetric,
    references: Mapping[str, object] | None = None,
    group: str | None = None,
    settings: CompareSettings | None = None,
) -> Comparison:
    """Run every tool on every recording and compare them by `metric`.

    A tool is a configured task (`sl.audio.SpeechToText()`), a `Tool` naming its stack, a function called with the
    recording's inputs, or a mapping of outputs you already have by record id. A tool that fails on a recording, or
    cannot run here at all, is counted and does not stop the others.

    Args:
        tools: The tools by name.
        recordings: The dataset every tool is run on.
        metric: A task of `sl.metrics` with inputs `reference` and `hypothesis`, or a function
            `(reference, output) -> Metric | float`.
        references: The right output of each recording by record id. Without it only the agreement between tools is
            given, which is not accuracy.
        group: The entity or sidecar field naming the person of a recording. Intervals resample whole groups. With
            none, each recording is its own group.
        settings: The rest; see `CompareSettings`.

    Raises:
        ValueError, TypeError, ApiError: the comparison cannot be made as asked; raised before any tool runs, except
            for a metric whose own run is refused.
    """
    settings, judged = settings or CompareSettings(), references is not None
    scorer, records = Scorer(metric), tuple(recordings.records())
    _check(tools, references, settings, records)
    groups = _groups(records, group)
    known = _references(references, records, scorer)
    reading = Reading(records, recordings, settings.bind, settings.port, scorer.accepts)
    prepared = [prepare(name, tool, reading) for name, tool in tools.items()]
    ran = [run() for run in prepared]
    rows, answers = [row for row, _ in ran], _readable({row.tool: given for row, given in ran}, scorer)
    values, known = _on_one_clock(rows, answers, known)
    scores = scorer.score(_pairs(values, known, settings, judged=judged))
    items, valued = _items(answers, known, scores, groups, settings)
    names = list(tools)
    pairs = list(itertools.combinations(names, 2))
    return Comparison(
        metric=scorer.name,
        metric_params=scorer.params,
        scores=tuple(_score_row(n, items, valued[n], groups, settings) for n in names) if judged else (),
        differences=tuple(_difference(p, valued, groups, settings) for p in pairs) if judged else (),
        agreement=tuple(_agreement(p, scores, groups, settings) for p in pairs) if settings.between_tools else (),
        disagreements=_disagreements(names, scores, groups) if settings.between_tools and pairs else (),
        items=tuple(items),
        tools=tuple(rows),
        settings=thawed(settings.model_dump(mode="json")) | {"group": group},
        versions={name: version(name) for name in ("senselab", "senselab-core", "senselab-worker")},
        notes=_notes(group, settings, references, records, rows),
    )


def _check(
    tools: Mapping[str, AnyTool],
    references: Mapping[str, object] | None,
    settings: CompareSettings,
    records: Sequence[Record],
) -> None:
    if not tools or not records:
        raise ValueError("a comparison needs at least one tool and one recording")
    if references is None and (len(tools) < 2 or not settings.between_tools):  # noqa: PLR2004 - a pair
        raise ValueError("without references a comparison is between at least two tools (`between_tools`)")
    if references is None and settings.failure_value is not None:
        raise ValueError("failure_value stands for a score, and without references there is none")
    for wanted in settings.bind.values():
        if lacking := [r.id for r in records if wanted not in r.inputs]:
            raise ValueError(f"{len(lacking)} recordings have no input {wanted!r}, {lacking[0]!r} among them")


def _groups(records: Sequence[Record], group: str | None) -> dict[str, str]:
    if group is None:
        return {r.id: r.id for r in records}
    found = {r.id: r.entities.get(group, r.sidecar.get(group)) for r in records}
    if lacking := [i for i, value in found.items() if value is None]:
        raise ValueError(
            f"{len(lacking)} recordings have no entity or sidecar field {group!r}, {lacking[0]!r} among them"
        )
    return {i: str(value) for i, value in found.items()}


def _references(
    references: Mapping[str, object] | None, records: Sequence[Record], scorer: Scorer
) -> dict[str, object]:
    if references is None:
        return {}
    known = {r.id: scorer.read(references[r.id]) for r in records if references.get(r.id) is not None}
    if not known:
        raise ValueError("none of the references is of a recording; they are given by record id")
    return known


def _readable(answers: Mapping[str, Mapping[str, Answer]], scorer: Scorer) -> dict[str, dict[str, Answer]]:
    """Return the answers with each value as the metric takes it; a value of another type is a failure of the tool."""

    def read(given: Answer) -> Answer:
        if given.none is not None:
            return given
        try:
            return replace(given, value=scorer.read(given.value))
        except TypeError as error:
            return replace(given, value=None, none="failed", fault=FaultRecord.from_exception(error))

    return {tool: {item: read(a) for item, a in given.items()} for tool, given in answers.items()}


Values = dict[str, dict[str, object]]
"""By item, the value of each tool that gave one."""


def _on_one_clock(
    rows: Sequence[ToolRow], answers: Mapping[str, Mapping[str, Answer]], known: Mapping[str, object]
) -> tuple[Values, dict[str, object]]:
    """Return the values and references of each recording on its clock, which the first task's output names.

    What the caller gave (functions, outputs, references) is put on it; a task's output keeps its own.
    """
    tasks = [row.tool for row in rows if row.kind == "task"]
    values: Values = {}
    references = {}
    for item in answers[rows[0].tool]:
        held = {tool: given[item].value for tool, given in answers.items() if given[item].none is None}
        clocks = [clock for tool in tasks if tool in held for clock in sorted(clocks_in(held[tool]))]
        clock = clocks[0] if clocks else "recording"
        values[item] = {tool: value if tool in tasks else on_clock(value, clock) for tool, value in held.items()}
        if item in known:
            references[item] = on_clock(known[item], clock)
    return values, references


def _pairs(
    values: Values, known: Mapping[str, object], settings: CompareSettings, *, judged: bool
) -> dict[_Pair, tuple[object, object]]:
    """Return every metric the comparison needs, so that they are computed in one run."""
    found: dict[_Pair, tuple[object, object]] = {}
    for item, held in values.items():
        if judged and item in known:
            found |= {_Pair(item, None, tool): (known[item], value) for tool, value in held.items()}
            if settings.failure_value is not None:
                found[_Pair(item, None, None)] = (known[item], known[item])
        if settings.between_tools:
            found |= {_Pair(item, a, b): (held[a], held[b]) for a, b in itertools.permutations(held, 2)}
    if settings.between_tools:
        itself = next(((item, tool, value) for item, held in values.items() for tool, value in held.items()), None)
        if itself is not None:
            item, tool, value = itself
            found[_Pair(item, tool, tool)] = (value, value)
    return found


def _items(
    answers: Mapping[str, Mapping[str, Answer]],
    known: Mapping[str, object],
    scores: Scores,
    groups: Mapping[str, str],
    settings: CompareSettings,
) -> tuple[list[ItemRow], dict[str, dict[str, Metric]]]:
    """Return the row of every tool and recording, and by tool the metric of each recording that has a value."""
    rows = []
    valued: dict[str, dict[str, Metric]] = {}
    for tool, given in answers.items():
        valued[tool] = {}
        for item, answer in given.items():
            scored = scores.get(_Pair(item, None, tool)) if item in known else None
            if answer.none == "failed" and settings.failure_value is not None:
                scored = _failure(scores.get(_Pair(item, None, None)), settings.failure_value)
            row = _item_row(tool, item, groups[item], answer, scored)
            rows.append(row)
            if isinstance(scored, Metric):
                valued[tool][item] = scored
    return rows, valued


def _failure(itself: Metric | FaultRecord | None, value: float) -> Metric | None:
    """Return `value` as the metric of a failed recording, weighing as its reference against itself (`itself`) does."""
    if not isinstance(itself, Metric):
        return None
    if itself.denominator is None:
        return itself.model_copy(update={"value": value})
    return itself.model_copy(update={"value": value, "numerator": value * itself.denominator})


def _item_row(tool: str, item: str, group: str, answer: Answer, scored: Metric | FaultRecord | None) -> ItemRow:
    fault = scored if isinstance(scored, FaultRecord) else answer.fault
    failed_by_metric = isinstance(scored, FaultRecord)
    metric = scored if isinstance(scored, Metric) else None
    return ItemRow(
        tool=tool,
        item=item,
        group=group,
        outcome=answer.none or ("failed" if failed_by_metric else "scored" if metric else "unscored"),
        value=None if metric is None else metric.value,
        numerator=None if metric is None else metric.numerator,
        denominator=None if metric is None else metric.denominator,
        seconds=answer.seconds,
        reused=answer.reused,
        stage=None if fault is None else "metric" if failed_by_metric else "tool",
        fault=None if fault is None else fault.fault,
        fault_type=None if fault is None else fault.type,
        message=answer.reason if fault is None else fault.message,
    )


def _estimate(
    columns: Sequence[Sequence[Metric]], labels: Sequence[str], settings: CompareSettings
) -> tuple[float | None, Interval, int]:
    """Return the pooled value of one column, or the first's minus the second's, its interval and the groups in it.

    Row `i` of every column is of group `labels[i]`, and a draw of groups is the same for both columns.
    """
    codes, groups = group_codes(labels)
    sums = [numpy.zeros((groups, 2)) for _ in columns]
    for held, column in zip(sums, columns, strict=True):
        numpy.add.at(held, codes, parts(column))

    def pooled(drawn: numpy.ndarray) -> numpy.ndarray:
        values = [ratio(s[drawn].sum(axis=1), declared_empty(c)) for s, c in zip(sums, columns, strict=True)]
        return values[0] if len(values) == 1 else values[0] - values[1]

    value = float(pooled(numpy.arange(groups)[None])[0])
    return None if numpy.isnan(value) else value, interval(groups, pooled, settings.intervals), groups


def _score_row(
    tool: str,
    items: Sequence[ItemRow],
    valued: Mapping[str, Metric],
    groups: Mapping[str, str],
    settings: CompareSettings,
) -> ScoreRow:
    mine = [i for i in items if i.tool == tool]
    value, bounds, count = _estimate([list(valued.values())], [groups[i] for i in valued], settings)
    outcomes = Counter(i.outcome for i in mine)
    times = [i.seconds for i in mine if i.seconds is not None]
    return ScoreRow(
        tool=tool,
        value=value,
        low=bounds.low,
        high=bounds.high,
        withheld=bounds.withheld,
        groups=count,
        valued=len(valued),
        scored=outcomes["scored"],
        failed=outcomes["failed"],
        refused=outcomes["refused"],
        absent=outcomes["absent"],
        not_run=outcomes["not_run"],
        missing=outcomes["missing"],
        unscored=outcomes["unscored"],
        faults=dict(Counter(i.fault for i in mine if i.fault is not None)),
        seconds=sum(times) if times else None,
        timed=len(times),
    )


def _pair_row(
    pair: tuple[str, str],
    columns: Sequence[Sequence[Metric]],
    labels: Sequence[str],
    counts: tuple[int, int],
    settings: CompareSettings,
) -> PairRow:
    value, bounds, groups = _estimate(columns, labels, settings)
    items, total = counts
    return PairRow(*pair, value, bounds.low, bounds.high, bounds.withheld, groups, items, total - items)


def _difference(
    pair: tuple[str, str],
    valued: Mapping[str, Mapping[str, Metric]],
    groups: Mapping[str, str],
    settings: CompareSettings,
) -> PairRow:
    shared = [i for i in groups if all(i in valued[tool] for tool in pair)]
    columns = [[valued[tool][i] for i in shared] for tool in pair]
    return _pair_row(pair, columns, [groups[i] for i in shared], (len(shared), len(groups)), settings)


def _agreement(pair: tuple[str, str], scores: Scores, groups: Mapping[str, str], settings: CompareSettings) -> PairRow:
    both = {i: _between(i, [pair, pair[::-1]], scores) for i in groups}
    shared = {i: found for i, found in both.items() if len(found) == len(pair)}
    column = [m for found in shared.values() for m in found]
    labels = [groups[i] for i, found in shared.items() for _ in found]
    return _pair_row(pair, [column], labels, (len(shared), len(groups)), settings)


def _between(item: str, pairs: Iterable[tuple[str, str]], scores: Scores) -> list[Metric]:
    held = (scores.get(_Pair(item, a, b)) for a, b in pairs)
    return [m for m in held if isinstance(m, Metric)]


def _disagreements(names: Sequence[str], scores: Scores, groups: Mapping[str, str]) -> tuple[DisagreementRow, ...]:
    """Return a row per recording, those whose mean metric between tools is furthest from full agreement first."""
    pairs = list(itertools.permutations(names, 2))
    itself = (
        m for p, m in scores.items() if p.output is not None and p.output == p.reference and isinstance(m, Metric)
    )
    agreed = next((m.value for m in itself), 0.0)
    rows = []
    for item, group in groups.items():
        found = [m.value for m in _between(item, pairs, scores)]
        rows.append(DisagreementRow(item, group, sum(found) / len(found) if found else None, len(found), len(pairs)))
    return tuple(sorted(rows, key=lambda r: (r.value is None, 0.0 if r.value is None else -abs(r.value - agreed))))


def _notes(
    group: str | None,
    settings: CompareSettings,
    references: Mapping[str, object] | None,
    records: Sequence[Record],
    rows: Sequence[ToolRow],
) -> tuple[str, ...]:
    ids = {r.id for r in records}
    asked = settings.intervals.min_groups
    stray = 0 if references is None else len(references.keys() - ids)
    notes = [
        group is None and "each recording is its own group; if a person was recorded twice, name them with `group`",
        asked < MIN_GROUPS
        and f"the minimum number of groups was lowered from {MIN_GROUPS} to {asked}, so an interval "
        "may hold the true value less often than it says",
        settings.failure_value is not None and f"a failed recording has the value {settings.failure_value}, as asked",
        stray and f"{stray} references are of no recording",
        *(row.unused and f"{row.unused} outputs of {row.tool} are of no recording" for row in rows),
    ]
    return tuple(note for note in notes if note)
