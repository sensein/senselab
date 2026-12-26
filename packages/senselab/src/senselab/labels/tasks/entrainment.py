"""`labels.entrainment`: how speakers' turn-by-turn measurements move toward and with each other's."""

import math
from collections.abc import Mapping
from importlib import resources
from typing import Any, Final, NamedTuple

import numpy
from pydantic import Field
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.results import Intervals
from senselab_core.runtime.config import load_yaml
from senselab_worker.faults import ContentFault

from senselab.labels.tasks import _table
from senselab.signal.tasks import series

WORKER_MODULE = "senselab.labels.tasks.entrainment"
SETTINGS_FILE = "labels/data/entrainment.yaml"
SETTINGS: dict[str, Any] = load_yaml(resources.files("senselab").joinpath(SETTINGS_FILE), "entrainment.yaml")
EVERYONE = "all"
"""The label of the row over every speaker's responses."""
FEWEST_PAIRS: Final = 3  # invariant: a correlation of two points is always 1 or -1
TIE = 1e-12
"""How far under the observed statistic a surrogate still counts as reaching it."""
BLOCK = 1024
"""Surrogates drawn at once, which bounds the memory and fixes the stream."""
STATISTICS = {
    "pairs": "count",
    "adjacent_difference": "",
    "other_difference": "",
    "proximity": "",
    "proximity_surrogate": "",
    "proximity_p": "1",
    "convergence_r": "1",
    "convergence_surrogate_r": "1",
    "convergence_p": "1",
    "synchrony_r": "1",
    "synchrony_surrogate_r": "1",
    "synchrony_p": "1",
}
"""The unit of each statistic, empty for the measurement's own."""


class EntrainmentParams(TaskParams):
    """Params of `labels.entrainment`: the measurements, and the surrogates each statistic is compared with."""

    features: tuple[str, ...] | None = Field(
        default=None, min_length=1, description="The value columns to measure; None takes every one."
    )
    n_surrogates: int = Field(
        default=SETTINGS["n_surrogates"],
        ge=0,
        description="Random re-pairings each statistic is compared with; 0 gives no p-value.",
    )
    seed: int = Field(default=SETTINGS["seed"], ge=0, description="The seed of the re-pairings.")


@task(name="labels.entrainment", version="1", kind="transform", data_sources=(SETTINGS_FILE,))
class Entrainment:
    """Compare each turn's measurements with those of the turn by another speaker just before it.

    A row of `turns` is a turn, labelled with its speaker, and each value column a measurement of it, such as its mean
    pitch. A row holding 1 in a column `embedded` or `backchannel` is left out, and a missing value leaves its turn
    out for that measurement. `entrainment` has a row `all` and one per responding speaker, over the span of the
    turns, and for each measurement `<name>.<statistic>`: `pairs` (turns that answer another speaker's),
    `adjacent_difference` (the mean distance to the turn answered), `other_difference` (to the other turns of that
    speaker), `proximity` (the second less the first: positive when a turn is nearer the one it answers),
    `convergence_r` (the distance's correlation with time: negative when speakers grow alike) and `synchrony_r` (the
    correlation of a turn with the one it answers). Each has the mean of its random re-pairings, `*_surrogate*`, and
    the share of them that reach it, `*_p`: one-sided for proximity, two-sided for the correlations. NaN is a
    statistic with too few turns.

    Limits: every statistic covers the turns with a value only, so a turn without one is passed over and its neighbours
    are paired as if they followed each other. Every row is held in memory, so memory use grows with their number.
    """

    inputs = {"turns": Intervals}
    outputs = {"entrainment": Intervals}
    Params = EntrainmentParams


@series.host_backend("labels.entrainment", WORKER_MODULE, requirements=("numpy",), data_sources=(SETTINGS_FILE,))
class Numpy:
    """The statistics and their seeded surrogates, in numpy."""


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state."""
    series.check_init("numpy", init)


class Pairs(NamedTuple):
    """The turns that answer another speaker's: who answers, the two values, the time, and the distance to the rest."""

    speaker: numpy.ndarray
    answer: numpy.ndarray
    answered: numpy.ndarray
    time_s: numpy.ndarray
    other: numpy.ndarray

    def of(self, speaker: str) -> "Pairs":
        """Return the pairs `speaker` answers in."""
        return Pairs(*(field[self.speaker == speaker] for field in self))


def _distance_to_others(values: numpy.ndarray, at: numpy.ndarray, x: numpy.ndarray) -> numpy.ndarray:
    """Return each `x[i]`'s mean distance to `values` without `values[at[i]]`, NaN when that is the only one."""
    if len(values) < 2:  # noqa: PLR2004 - a value and another
        return numpy.full(len(x), numpy.nan)
    centre = values.mean()
    ranked, targets = numpy.sort(values - centre), x - centre
    below = numpy.concatenate(([0.0], numpy.cumsum(ranked)))
    k = numpy.searchsorted(ranked, targets)
    total = targets * k - below[k] + (below[-1] - below[k]) - targets * (len(values) - k)
    apart: numpy.ndarray = (total - numpy.abs(x - values[at])) / (len(values) - 1)
    return apart


def pairs_of(speaker: numpy.ndarray, values: numpy.ndarray, time_s: numpy.ndarray) -> Pairs:
    """Return the pairs of consecutive turns by two speakers; the turns are in time order, no value missing."""
    after = numpy.flatnonzero(speaker[1:] != speaker[:-1]) + 1
    other = numpy.full(len(after), numpy.nan)
    for partner in numpy.unique(speaker):
        rows = numpy.flatnonzero(speaker == partner)
        mine = numpy.flatnonzero(speaker[after - 1] == partner)
        at = numpy.searchsorted(rows, after[mine] - 1)
        other[mine] = _distance_to_others(values[rows], at, values[after[mine]])
    return Pairs(speaker[after], values[after], values[after - 1], time_s[after], other)


def _pearson(x: numpy.ndarray, y: numpy.ndarray) -> numpy.ndarray:
    """Return the correlation of each row of `x` with `y`, NaN for a constant or fewer than `FEWEST_PAIRS`."""
    if len(y) < FEWEST_PAIRS or numpy.ptp(y) == 0 or numpy.ptp(x[0]) == 0:
        return numpy.full(len(x), numpy.nan)
    a, b = x - x.mean(axis=1, keepdims=True), y - y.mean()
    return numpy.clip(a @ b / numpy.sqrt((a**2).sum(axis=1) * (b @ b)), -1.0, 1.0)


def _against(observed: float, surrogates: numpy.ndarray, two_sided: bool) -> tuple[float, float]:
    """Return the mean of `surrogates` and the share, the observed one counted in, that reach `observed`."""
    if math.isnan(observed) or not len(surrogates):
        return math.nan, math.nan
    reached = numpy.abs(surrogates) >= abs(observed) - TIE if two_sided else surrogates >= observed - TIE
    return float(surrogates.mean()), (1 + int(reached.sum())) / (len(surrogates) + 1)


def statistics(pairs: Pairs, n_surrogates: int, rng: numpy.random.Generator) -> list[float]:
    """Return the `STATISTICS` of `pairs`, each compared with `n_surrogates` re-pairings drawn from `rng`."""
    count = len(pairs.answer)
    if not count:
        return [0.0] + [math.nan] * (len(STATISTICS) - 1)
    distance = numpy.abs(pairs.answer - pairs.answered)
    based = ~numpy.isnan(pairs.other)

    def measure(answered: numpy.ndarray, distances: numpy.ndarray) -> numpy.ndarray:
        gained = (pairs.other - numpy.abs(pairs.answer - answered))[:, based]
        proximity = gained.mean(axis=1) if based.any() else numpy.full(len(answered), numpy.nan)
        return numpy.stack([proximity, _pearson(distances, pairs.time_s), _pearson(answered, pairs.answer)])

    observed = measure(pairs.answered[None], distance[None])[:, 0].tolist()
    drawn = [numpy.empty((3, 0))]
    for at in range(0, n_surrogates if count > 1 else 0, BLOCK):
        shape = (min(BLOCK, n_surrogates - at), count)
        drawn.append(
            measure(
                rng.permuted(numpy.broadcast_to(pairs.answered, shape), axis=1),
                rng.permuted(numpy.broadcast_to(distance, shape), axis=1),
            )
        )
    surrogates = numpy.concatenate(drawn, axis=1)
    tests = [_against(o, s, two_sided=i > 0) for i, (o, s) in enumerate(zip(observed, surrogates, strict=True))]
    return [
        float(count),
        float(distance.mean()),
        _table.mean(pairs.other[based]),
        *(value for o, (centre, p) in zip(observed, tests, strict=True) for value in (o, centre, p)),
    ]


def _stream(seed: int, feature: str, speaker: str) -> numpy.random.Generator:
    """Return the random stream of one statistic row: its own, whatever else is measured beside it."""
    return numpy.random.default_rng([seed, *f"{feature}\0{speaker}".encode()])


def entrainment(turns: Intervals, params: EntrainmentParams) -> Intervals:
    """Return the statistics of each measurement of `turns`, over every response and over each speaker's.

    Raises:
        ContentFault: `turns` has no measurement, or not one that `params.features` names, or a speaker is `all`.
    """
    flags = (_table.EMBEDDED, _table.BACKCHANNEL)
    names = tuple(n for n in turns.value_names if n not in flags) if params.features is None else params.features
    unknown = sorted(set(names) - set(turns.value_names))
    if unknown or not names:
        raise ContentFault(f"the turns have no measurement {unknown or 'at all'}; they have {list(turns.value_names)}")
    speaker = turns.label.astype(str)
    if EVERYONE in speaker:
        raise ContentFault(f"a speaker is labelled {EVERYONE!r}, the label of the row over every speaker")
    order = numpy.argsort(turns.start_ns, kind="stable")
    order = order[~(_table.flagged(turns, flags[0]) | _table.flagged(turns, flags[1]))[order]]
    rows = [EVERYONE, *numpy.unique(speaker[order]).tolist()]
    units = dict(zip(turns.value_names, turns.value_units, strict=True))
    columns: dict[str, tuple[str, list[float]]] = {}
    for name in names:
        values = _table.column(turns, name)[order]
        known = order[~numpy.isnan(values)]
        pairs = pairs_of(speaker[known], _table.column(turns, name)[known], _table.seconds(turns.start_ns[known]))
        found = [
            statistics(pairs if s == EVERYONE else pairs.of(s), params.n_surrogates, _stream(params.seed, name, s))
            for s in rows
        ]
        for i, (statistic, unit) in enumerate(STATISTICS.items()):
            columns[f"{name}.{statistic}"] = (unit or units[name], [row[i] for row in found])
    start, end = _table.extent_ns(turns)
    return _table.table([start] * len(rows), [end] * len(rows), numpy.array(rows, dtype=str), columns, turns)


def _work(inputs: Mapping[str, Any], params: EntrainmentParams) -> dict[str, Any]:
    return {"entrainment": entrainment(series.series_of(inputs["turns"]), params)}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"entrainment": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, EntrainmentParams, _work)
