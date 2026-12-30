"""`compare`: several tools on the same recordings, by one metric, with every recording accounted for."""

import enum
import functools
import itertools
import json
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from importlib.metadata import version
from typing import Annotated, Literal, overload

import numpy
from pydantic import AfterValidator, PlainSerializer
from senselab_core.kernel._base import Frozen, FrozenMapping, thawed
from senselab_core.kernel.dataset import Dataset, Record
from senselab_core.kernel.results import Intervals, Metric, TextSpans, Transcript
from senselab_core.kernel.time import clocks_in
from senselab_core.runtime.execution.executor import FaultRecord

from senselab._api.call import ConfiguredTask
from senselab.evaluation._codes import group_codes
from senselab.evaluation.pooling import MixedRatios, declared_empty, parts, ratio
from senselab.evaluation.resampling import DEFAULTS, Interval, Resampling, interval, rare_failures, worst_coverage
from senselab.evaluation.results import (
    NOTHING,
    OUTCOMES,
    Comparison,
    Comparisons,
    DisagreementRow,
    Estimate,
    ItemRow,
    PairRow,
    ScoreRow,
)
from senselab.evaluation.scoring import (
    AnyMetric,
    Scorer,
    better,
    covers,
    guarded,
    kernel_value,
    of_frames,
    on_clock,
    points_given,
)
from senselab.evaluation.splits import _likeness
from senselab.evaluation.tools import Answer, AnyTool, Reading, Tool, ToolRow, prepare, refuse_unbound


class Grouping(enum.Enum):
    """What `group` can be other than a name."""

    ONE_RECORDING_EACH = "one recording each"


ONE_RECORDING_EACH = Grouping.ONE_RECORDING_EACH
"""Given as `group`: every recording is of a different person."""


class CompareSettings(Frozen):
    """What a comparison rarely needs to change.

    Attributes:
        bind: The record input each port of a task, or argument of a function, reads; by name when empty. A function
            is called with all of them. `Tool` gives one tool its own.
        port: The output of the tasks to judge, when the metric could take several.
        between_tools: Whether to run the metric between the tools' outputs too, for `agreement` and `disagreements`.
            It takes one more metric per recording and ordered pair of tools. None: only without references.
        intervals: How the intervals are made, the fewest groups one is given for among it (`Resampling`).
        failed: What a recording a tool failed on counts for in its score. `left_out`: the score is over the others.
            `nothing_found`: the metric reads an empty output, for spans, intervals, transcripts and text. Only a fault
            of the tool about that recording counts so; a refusal, a fault of the machine, and a recording that was
            not run or has no output given are left out either way. It is refused for the metrics of labeled frames.
    """

    bind: Annotated[Mapping[str, str], AfterValidator(FrozenMapping), PlainSerializer(dict)] = FrozenMapping({})
    port: str | None = None
    between_tools: bool | None = None
    intervals: Resampling = Resampling()
    failed: Literal["left_out", "nothing_found"] = "left_out"


@dataclass(frozen=True)
class _Pair:
    """One metric to compute: `output`'s value for `item` against `reference`'s, a tool's or None for the one given."""

    item: str
    reference: str | None
    output: str


Scores = Mapping[_Pair, Metric | FaultRecord]


@dataclass(frozen=True)
class _People:
    """The group of each recording by id, `named` when `group` gave it; without `known`, `ask` says how to."""

    of: Mapping[str, str]
    known: bool
    named: bool
    ask: str
    how: Resampling


@overload
def compare(
    tools: Mapping[str, AnyTool],
    recordings: Dataset,
    metric: AnyMetric,
    references: Mapping[str, object] | None = None,
    group: str | Grouping | None = None,
    settings: CompareSettings | None = None,
) -> Comparison: ...


@overload
def compare(
    tools: Mapping[str, AnyTool],
    recordings: Dataset,
    metric: Mapping[str, AnyMetric],
    references: Mapping[str, object] | None = None,
    group: str | Grouping | None = None,
    settings: CompareSettings | None = None,
) -> Comparisons: ...


def compare(  # noqa: PLR0913 - the tools, the data, the metric, the references, the grouping and the settings
    tools: Mapping[str, AnyTool],
    recordings: Dataset,
    metric: AnyMetric | Mapping[str, AnyMetric],
    references: Mapping[str, object] | None = None,
    group: str | Grouping | None = None,
    settings: CompareSettings | None = None,
) -> Comparison | Comparisons:
    """Run every tool on every recording and compare them by `metric`, or by each of several metrics.

    A tool is a configured task (`sl.audio.SpeechToText()`), a function called with the recording's inputs, a `Tool`
    saying how to run either, or a mapping of outputs you already have by record id. A tool that fails on a recording,
    or cannot run here at all, is counted and does not stop the others.

    Args:
        tools: The tools by name.
        recordings: The dataset every tool is run on.
        metric: A task of `sl.metrics` with inputs `reference` and `hypothesis`, or a function
            `(reference, output) -> Metric | float`; or several of them by name, which must take values of one type.
            The tools run once for all of them.
        references: The right output of each recording by record id. Without it only the agreement between tools is
            given, which is not accuracy.
        group: The entity or sidecar field naming the person of a recording, or `ONE_RECORDING_EACH` when every
            recording is of a different person. Intervals resample whole people; without `group` there are none.
        settings: The rest; see `CompareSettings`.

    Returns:
        A `Comparison` for one metric, `Comparisons` for a mapping of them.

    Raises:
        ValueError, TypeError, ApiError: the comparison cannot be made as asked. Raised before any tool runs.
    """
    _check_kinds(tools, recordings, references, group)
    settings, judged = settings or CompareSettings(), references is not None
    between = not judged if settings.between_tools is None else settings.between_tools
    several = isinstance(metric, Mapping)
    metrics = dict(metric) if isinstance(metric, Mapping) else {"": metric}
    if not metrics:
        raise ValueError("a comparison needs at least one metric")
    scorers = {name: Scorer(given) for name, given in metrics.items()}
    reader = _reader(scorers)
    records = tuple(recordings.records())
    _check(tools, settings, records, judged=judged, between=between)
    people = _people(records, group, settings.intervals)
    mixed, read = _how_read(reader, scorers)
    known = _references(references, records, read)
    counted = settings.failed == "nothing_found"
    if counted:
        _check_countable(scorers.values(), known)
    reading = Reading(records, recordings, settings.bind, settings.port, reader.accepts, read)
    prepared = [prepare(name, tool, reading) for name, tool in tools.items()]
    if known:
        for scorer in scorers.values():
            scorer.check(_taken(scorer, next(iter(known.values()))) if mixed else next(iter(known.values())))
    ran = [run() for run in prepared]
    rows, answers = [row for row, _ in ran], {row.tool: given for row, given in ran}
    values, known = _on_one_clock(rows, answers, known)
    empty = _counted(answers, known) if counted else {}
    looked: Looked = {}

    def judge(name: str) -> Comparison:
        scorer = scorers[name]
        given = (values, known, answers, empty)
        held, expected, gave, unfound = _taken_by(scorer, *given) if mixed and scorer.kind is not None else given
        scores = scorer.score(_pairs(held, expected, between=between) | unfound)
        items = _items(rows, gave, expected, scores, people)
        names, pairs = list(tools), list(itertools.combinations(tools, 2))
        disagreements, ordered = _disagreements(names, held, scores, scorer, people) if between else ((), True)
        estimated = _scores(names, items, scores, people) if judged else ()
        differences = tuple(_difference(p, scores, people) for p in pairs) if judged else ()
        agreement = tuple(_agreement(p, scores, people) for p in pairs) if between else ()
        estimates = [*(e for s in estimated for e in (s.shared, s.own)), *differences, *agreement]
        made = thawed(settings.model_dump(mode="json", exclude=None if counted else {"failed"}))
        notes = _notes(settings.intervals, estimates, references, people, rows, ordered=ordered)
        said_of = _pairs(held, expected, between=False)
        notes = (*_covered(metrics[name], said_of, looked), *_never_given(metrics[name], said_of), *notes)
        return Comparison(
            metric=scorer.name,
            metric_params=scorer.params,
            better=better(metrics[name]),
            scores=estimated,
            differences=differences,
            agreement=agreement,
            disagreements=disagreements,
            items=tuple(items),
            tools=tuple(rows),
            outputs={tool: {i: a.value for i, a in found.items() if a.none is None} for tool, found in gave.items()},
            settings=made | {"group": group.value if isinstance(group, Grouping) else group},
            versions={name: version(name) for name in ("senselab", "senselab-core", "senselab-worker")},
            notes=(*notes, *_nothing_note(unfound, scores)) if counted else notes,
        )

    if not several:
        return judge("")
    said = (
        f"{len(scorers)} metrics were computed on the same outputs: the intervals and p-values are not adjusted for "
        "that. `sl.evaluation.holm` adjusts p-values.",
    )
    return Comparisons({name: judge(name) for name in scorers}, said if len(scorers) > 1 else ())


def _reader(scorers: Mapping[str, Scorer]) -> Scorer:
    """Return the scorer that says how outputs and references are read: a task's, if any.

    Raises:
        ValueError: two tasks take values of different types.
    """
    typed = [s for s in scorers.values() if s.kind is not None]
    if len({s.kind for s in typed}) > 1:
        kinds = ", ".join(sorted({f"{s.name} takes {s.kind.__name__}" for s in typed if s.kind}))
        raise ValueError(f"the metrics of one comparison take values of one type: {kinds}; compare them apart")
    return typed[0] if typed else next(iter(scorers.values()))


def _how_read(reader: Scorer, scorers: Mapping[str, Scorer]) -> tuple[bool, Callable[[object], object]]:
    """Return whether a task and a function are among `scorers`, and how values are then read.

    With both, a value is refused as `reader` refuses it, else kept as it was given.
    """
    mixed = reader.kind is not None and any(s.kind is None for s in scorers.values())

    def read(value: object) -> object:
        reader.read(value)
        return kernel_value(value)

    return mixed, read if mixed else reader.read


def _taken(scorer: Scorer, value: object) -> object:
    return value if scorer.kind is None else scorer.read(value)


def _nothing(reference: object) -> object:
    """Return the output that finds nothing, of the type of `reference`.

    Raises:
        ValueError: that type has no empty value.
    """
    if isinstance(reference, str):
        return ""
    if isinstance(reference, TextSpans | Intervals):
        spans = ("start", "end", "label", "score")
        rows = spans if isinstance(reference, TextSpans) else ("start_ns", "end_ns", "label", "values")
        columns = {name: getattr(reference, name)[:0] for name in rows if getattr(reference, name) is not None}
        return reference.model_copy(update=columns)
    if isinstance(reference, Transcript):
        return reference.model_copy(update={"segments": ()})
    raise ValueError(
        f"failed='nothing_found' needs references that are text, text spans, intervals or transcripts, not "
        f"{type(reference).__name__}: there is no empty output of that type"
    )


def _check_countable(scorers: Iterable[Scorer], known: Mapping[str, object]) -> None:
    """Refuse `failed='nothing_found'` where a failed recording cannot be counted so.

    Raises:
        ValueError: there are no references, a metric is of labeled frames, or a reference has no empty form.
    """
    if not known:
        raise ValueError("failed='nothing_found' changes a score, and there is none without references")
    if names := sorted({s.name for s in scorers if of_frames(s.metric)}):
        raise ValueError(
            f"failed='nothing_found' cannot be used with {', '.join(names)}: an output with no row says that the tool "
            "looked at no frame, not that it found nothing; use failed='left_out'"
        )
    _nothing(next(iter(known.values())))


def _counted(
    answers: Mapping[str, Mapping[str, Answer]], known: Mapping[str, object]
) -> dict[_Pair, tuple[object, object]]:
    """Return the metric to compute for each recording a tool failed on by its own fault: against nothing found."""
    return {
        _Pair(item, None, tool): (known[item], _nothing(known[item]))
        for tool, given in answers.items()
        for item, answer in given.items()
        if item in known and _own_fault(answer)
    }


def _own_fault(answer: Answer) -> bool:
    fault = answer.fault
    if answer.none != "failed" or answer.unasked or answer.held or fault is None:
        return False
    return fault.fault == "content" and not fault.refusal and not fault.load


def _nothing_note(empty: Iterable[_Pair], scores: Scores) -> tuple[str, ...]:
    counted = Counter(pair.output for pair in empty if isinstance(scores[pair], Metric))
    said = ", ".join(f"{tool} {n}" for tool, n in counted.items()) or "none"
    return (f"failed recordings counted as nothing found: {said}",)


def _check_kinds(tools: object, recordings: object, references: object, group: object) -> None:
    """Refuse arguments of another kind than a comparison takes.

    Raises:
        TypeError: one is; the message has what to give.
    """
    if not isinstance(tools, Mapping):
        raise TypeError(f"tools are given by name, as {{'mine': tool}}, not as a {type(tools).__name__}")
    if not hasattr(recordings, "records"):
        makers = {"dict": "from_mapping(recordings)", "list": "from_records(recordings)"}
        make = makers.get(type(recordings).__name__, "from_...")
        raise TypeError(f"recordings are a {type(recordings).__name__}, not a dataset; give sl.Dataset.{make}")
    if references is not None and not isinstance(references, Mapping):
        kind = type(references).__name__
        raise TypeError(f"references are given by record id, as {{'rec-01': 'good morning'}}, not as a {kind}")
    if group is not None and not isinstance(group, str | Grouping):
        raise TypeError(
            "group is the name of the entity or sidecar field with each recording's person, or ONE_RECORDING_EACH, "
            f"not a {type(group).__name__}"
        )


def _check(
    tools: Mapping[str, AnyTool], settings: CompareSettings, records: Sequence[Record], *, judged: bool, between: bool
) -> None:
    if not tools or not records:
        raise ValueError("a comparison needs at least one tool and one recording")
    if not judged and (len(tools) < 2 or not between):  # noqa: PLR2004 - a pair
        raise ValueError("without references a comparison is between at least two tools (`between_tools`)")
    tasks = [t.task if isinstance(t, Tool) else t for t in tools.values()]
    ports = {port for task in tasks if isinstance(task, ConfiguredTask) for port in task.spec.outputs}
    if settings.port is not None and settings.port not in ports:
        raise ValueError(f"no tool has an output {settings.port!r}, as CompareSettings(port=...) asks; {sorted(ports)}")
    refuse_unbound(tools, settings.bind, records)


def _people(records: Sequence[Record], group: str | Grouping | None, how: Resampling) -> _People:
    if not isinstance(group, str):
        entities = sorted({name for r in records for name in r.entities})
        named = f" (these recordings have {', '.join(entities)})" if entities else ""
        ask = f"name the person of each recording with `group`{named}, or say `group=ONE_RECORDING_EACH`"
        return _People({r.id: r.id for r in records}, group is not None, False, ask, how)
    found = {r.id: r.entities.get(group, r.sidecar.get(group)) for r in records}
    if lacking := sum(value is None for value in found.values()):
        raise ValueError(f"{lacking} of {len(records)} recordings have no entity or sidecar field {group!r}")
    return _People({i: str(value) for i, value in found.items()}, True, True, "", how)


def _references(
    references: Mapping[str, object] | None, records: Sequence[Record], read: Callable[[object], object]
) -> dict[str, object]:
    if references is None:
        return {}
    known = {r.id: read(references[r.id]) for r in records if references.get(r.id) is not None}
    if not known:
        raise ValueError("none of the references is of a recording; they are given by record id")
    return known


Values = dict[str, dict[str, object]]
"""By item, the value of each tool that gave one."""


def _taken_by(
    scorer: Scorer,
    values: Values,
    known: Mapping[str, object],
    answers: Mapping[str, Mapping[str, Answer]],
    empty: Mapping[_Pair, tuple[object, object]],
) -> tuple[Values, dict[str, object], dict[str, dict[str, Answer]], dict[_Pair, tuple[object, object]]]:
    """Return everything read for `scorer`, a task among functions, as it reads it by itself."""

    def read(answer: Answer) -> Answer:
        return answer if answer.none is not None or answer.unread else replace(answer, value=scorer.read(answer.value))

    return (
        {i: {t: scorer.read(v) for t, v in found.items()} for i, found in values.items()},
        {i: scorer.read(v) for i, v in known.items()},
        {t: {i: read(a) for i, a in found.items()} for t, found in answers.items()},
        {pair: (scorer.read(a), scorer.read(b)) for pair, (a, b) in empty.items()},
    )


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


def _pairs(values: Values, known: Mapping[str, object], *, between: bool) -> dict[_Pair, tuple[object, object]]:
    """Return every metric the comparison needs, so that they are computed in one run."""
    found: dict[_Pair, tuple[object, object]] = {}
    for item, held in values.items():
        if item in known:
            found |= {_Pair(item, None, tool): (known[item], value) for tool, value in held.items()}
        if between:
            found |= {_Pair(item, a, b): (held[a], held[b]) for a, b in itertools.permutations(held, 2)}
    return found


def _items(
    rows: Sequence[ToolRow],
    answers: Mapping[str, Mapping[str, Answer]],
    known: Mapping[str, object],
    scores: Scores,
    people: _People,
) -> list[ItemRow]:
    return [
        _item_row(row.tool, item, people.of[item], answer, scores.get(_Pair(item, None, row.tool)))
        for row in rows
        for item, answer in answers[row.tool].items()
    ]


def _item_row(tool: str, item: str, group: str, answer: Answer, scored: Metric | FaultRecord | None) -> ItemRow:
    if isinstance(scored, Metric) and answer.none == "failed":
        fault = answer.fault
        kind = fault.type if fault else None
        message = answer.reason or (fault.message if fault else "")
        return ItemRow(
            tool, item, group, "failed", scored.value, scored.numerator, scored.denominator, "content", kind, message
        )
    if isinstance(scored, Metric):
        return ItemRow(tool, item, group, "scored", scored.value, scored.numerator, scored.denominator)
    fault = scored if scored is not None else answer.fault
    outcome = answer.none or ("unscored" if scored is None else "not_scorable")
    if answer.fault is not None and answer.fault.refusal:
        outcome = "refused"
    if fault is None:
        return ItemRow(tool, item, group, outcome, message=answer.reason)
    return ItemRow(
        tool, item, group, outcome, fault=fault.fault, fault_type=fault.type, message=answer.reason or fault.message
    )


def _estimate(columns: Sequence[Mapping[str, Sequence[Metric]]], people: _People) -> tuple[Estimate, float | None]:
    """Return the pooled value of one column of metrics by item, or the first's minus the second's, and its interval.

    With two columns the second result is the p-value of no difference, else None. All columns are of the same items,
    and a draw of people is the same for both.
    """
    items = list(columns[0])
    if not items:
        return Estimate(None, None, None, "no recording has a value", 0, 0, None), None
    codes, groups = group_codes([people.of[i] for i in items])
    flat = [[m for i in items for m in column[i]] for column in columns]
    try:
        held = parts([m for column in flat for m in column], by_items=False)
    except MixedRatios as error:
        return Estimate(None, None, None, str(error), groups, len(items), None), None
    sums = []
    for column, own in zip(columns, numpy.split(held, numpy.cumsum([len(f) for f in flat])[:-1]), strict=True):
        sums.append(numpy.zeros((groups, 2)))
        numpy.add.at(sums[-1], numpy.repeat(codes, [len(column[i]) for i in items]), own)

    if any(not held_by[:, 1].sum() for held_by in sums):
        return Estimate(None, None, None, NOTHING, groups, len(items), None), None

    def pooled(tools: Sequence[numpy.ndarray]) -> numpy.ndarray:
        values = [ratio(tool, declared_empty(metrics)) for tool, metrics in zip(tools, flat, strict=True)]
        return numpy.asarray(values[0] if len(values) == 1 else values[0] - values[1])

    value = float(pooled([s.sum(axis=0) for s in sums]))
    if numpy.isnan(value):
        return Estimate(None, None, None, NOTHING, groups, len(items), None), None
    bounds = (
        interval(pooled(sums), lambda drawn: pooled([s[drawn].sum(axis=1) for s in sums]), people.how)
        if people.known
        else Interval(None, None, people.ask)
    )
    share = _largest_share(sums) if people.known and flat[0][0].numerator is not None else None
    p_value = bounds.p_value if len(columns) > 1 else None
    return Estimate(value, bounds.low, bounds.high, bounds.reason, groups, len(items), share), p_value


def _largest_share(sums: Sequence[numpy.ndarray]) -> float | None:
    """Return the largest part one group has in the numerators of one tool, or in the difference between two.

    A group's part in a difference is that of its first ratio's numerator less that of its second's, each over its
    tool's whole denominator; the parts are added up without their signs. None when they add up to 0.
    """
    made = [tool[:, 0] / tool[:, 1].sum() for tool in sums if tool[:, 1].sum() > 0]
    if len(made) < len(sums):
        return None
    apart = numpy.abs(made[0] if len(made) == 1 else made[0] - made[1])
    total = float(apart.sum())
    return float(apart.max()) / total if total else None


def _valued(tool: str, scores: Scores, people: _People) -> dict[str, list[Metric]]:
    found = {i: scores.get(_Pair(i, None, tool)) for i in people.of}
    return {i: [m] for i, m in found.items() if isinstance(m, Metric)}


def _scores(names: Sequence[str], items: Sequence[ItemRow], scores: Scores, people: _People) -> tuple[ScoreRow, ...]:
    valued = {name: _valued(name, scores, people) for name in names}
    shared = [i for i in people.of if all(i in held for held in valued.values() if held)]
    outcomes = Counter((i.tool, i.outcome) for i in items)
    rows = []
    for name, held in valued.items():
        together = {i: held[i] for i in shared if held}
        rows.append(
            ScoreRow(
                name,
                _estimate([together], people)[0],
                _estimate([held], people)[0],
                **{o: outcomes[name, o] for o in OUTCOMES},
                **_sums("shared", together),  # type: ignore[arg-type]
                **_sums("own", held),  # type: ignore[arg-type]
            )
        )
    return tuple(rows)


def _sums(which: str, held: Mapping[str, Sequence[Metric]]) -> dict[str, float | None]:
    """Return the summed numerator and denominator of `held`, None unless every metric has them."""
    found = [m for metrics in held.values() for m in metrics]
    parts_of = [(m.numerator, m.denominator) for m in found]
    whole = found and all(n is not None and d is not None for n, d in parts_of)
    return {
        f"{which}_numerator": sum(n for n, _ in parts_of) if whole else None,  # type: ignore[misc]
        f"{which}_denominator": sum(d for _, d in parts_of) if whole else None,  # type: ignore[misc]
    }


def _pair_row(pair: tuple[str, str], columns: Sequence[Mapping[str, Sequence[Metric]]], people: _People) -> PairRow:
    found, p_value = _estimate(columns, people)
    left_out = len(people.of) - found.items
    return PairRow(**vars(found), first=pair[0], second=pair[1], left_out=left_out, p_value=p_value)


def _difference(pair: tuple[str, str], scores: Scores, people: _People) -> PairRow:
    first, second = (_valued(tool, scores, people) for tool in pair)
    shared = [i for i in first if i in second]
    return _pair_row(pair, [{i: held[i] for i in shared} for held in (first, second)], people)


def _agreement(pair: tuple[str, str], scores: Scores, people: _People) -> PairRow:
    both = {i: _between(i, [pair, pair[::-1]], scores) for i in people.of}
    return _pair_row(pair, [{i: found for i, found in both.items() if len(found) == len(pair)}], people)


def _between(item: str, pairs: Iterable[tuple[str, str]], scores: Scores) -> list[Metric]:
    held = (scores.get(_Pair(item, a, b)) for a, b in pairs)
    return [m for m in held if isinstance(m, Metric)]


def _disagreements(
    names: Sequence[str], values: Values, scores: Scores, scorer: Scorer, people: _People
) -> tuple[tuple[DisagreementRow, ...], bool]:
    """Return a row per recording and whether they are ordered, the furthest from full agreement first."""
    pairs = list(itertools.permutations(names, 2))
    rows = []
    for item, group in people.of.items():
        found = [m.value for m in _between(item, pairs, scores)]
        rows.append(DisagreementRow(item, group, sum(found) / len(found) if found else None, len(found), len(pairs)))
    agreed = _full_agreement(values, scorer)
    if agreed is None:
        return tuple(rows), False
    return tuple(
        sorted(rows, key=lambda r: (r.value is None, 0.0 if r.value is None else -abs(r.value - agreed)))
    ), True


def _full_agreement(values: Values, scorer: Scorer) -> float | None:
    """Return the metric of the first output that has one against itself; None when no recording's first output has."""
    firsts = [value for held in values.values() for value in list(held.values())[:1]]
    for tried in (firsts[:1], firsts[1:]):
        for found in scorer.score(dict(enumerate((value, value) for value in tried))).values():
            if isinstance(found, Metric) and found.denominator != 0:
                return found.value
    return None


Looked = dict[tuple[str, str], Mapping[_Pair, Metric | FaultRecord]]
"""The scores of the metrics that count the labels looked at, by name and params."""


def _covered(metric: AnyMetric, pairs: Mapping[_Pair, tuple[object, object]], looked: Looked) -> tuple[str, ...]:
    """Return how much of the labels the scores of each tool are over, where `metric` can leave some out.

    The count is computed once for all metrics that share it, and kept in `looked`.
    """
    found = covers(metric)
    if found is None or not pairs:
        return ()
    over, counts = found
    held: dict[str, list[Metric]] = {}
    scorer = Scorer(over)
    key = (scorer.name, json.dumps(scorer.params, sort_keys=True))
    if key not in looked:
        looked[key] = scorer.score(pairs)
    for pair, one in looked[key].items():
        held.setdefault(pair.output, []).extend([one] if isinstance(one, Metric) else [])
    shares = [(tool, *parts(ms).sum(axis=0).tolist()) for tool, ms in held.items() if ms]
    said = ", ".join(f"{tool} {n:g} of {of:g} ({n / of:.0%})".replace("%", " %") for tool, n, of in shares if of)
    rest = "count as missed" if over.params.model_dump()["skipped"] == "missed" else "are not in the scores"
    return (f"{counts}: {said}; the others {rest}",) if said else ()


def _never_given(metric: AnyMetric, pairs: Mapping[_Pair, tuple[object, object]]) -> tuple[str, ...]:
    """Return which labeled points each tool gives in no recording, where `metric` compares points."""
    found = points_given(metric)
    if found is None:
        return ()
    held: dict[str, dict[str, bool]] = {}
    for pair, (reference, output) in pairs.items():
        given = guarded(functools.partial(found, reference, output))
        for point, is_there in given.items() if isinstance(given, dict) else ():
            of = held.setdefault(pair.output, {})
            of[point] = of.get(point, False) or is_there
    never = {tool: [point for point, is_there in of.items() if not is_there] for tool, of in held.items()}
    said = "; ".join(f"{tool} {', '.join(points)}" for tool, points in never.items() if points)
    return (f"labeled points that a tool never gives, each of which scores 0: {said}",) if said else ()


def _notes(  # noqa: PLR0913 - what each note reads
    how: Resampling,
    estimates: Sequence[Estimate],
    references: Mapping[str, object] | None,
    people: _People,
    rows: Sequence[ToolRow],
    *,
    ordered: bool,
) -> tuple[str, ...]:
    stray = 0 if references is None else len(references.keys() - people.of.keys())
    names = set(people.of.values())
    alike = len(names) - len({_likeness(name) for name in names}) if people.named else 0
    given = [e.groups for e in estimates if e.low is not None]
    fewest = min(given, default=DEFAULTS["min_groups"])
    near, held = worst_coverage(fewest)
    asked, usual = how.min_differing, DEFAULTS["min_differing"]
    notes = [
        given and rare_failures(),
        fewest < DEFAULTS["min_groups"]
        and f"with {near} groups, such 95 % intervals held the true value {held:.0%} of the time in the worst case "
        "measured",
        asked < usual and f"the fewest groups that must differ was lowered from {usual} to {asked}",
        not ordered and "the disagreements are not ordered: the metric has no value for an output against itself",
        alike
        and f"group names that differ from another only in case, spacing or idle zeros: {alike}; if they are the same "
        "person, the intervals are too narrow",
        stray and f"{stray} references are of no recording",
        *(row.unused and f"{row.unused} outputs of {row.tool} are of no recording" for row in rows),
    ]
    return tuple(note for note in notes if note)
