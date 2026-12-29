"""Intervals of a classification report and `compare_classifiers`, against #645's cohort and its bootstrap."""

import json
from collections.abc import Callable
from typing import Any

import numpy
import pytest
from senselab.evaluation import Difference, Resampling, Score, Table, classification_report, compare_classifiers
from senselab.evaluation._ranking import placements, weighted_metrics
from senselab.evaluation.resampling import DEFAULTS, group_draws
from senselab.reference._code_pages import evaluation_page

pytestmark = pytest.mark.logic
sk = pytest.importorskip("sklearn.metrics")

NAMES = {"item": "item", "group": "group", "label": "label"}
FEW = Resampling(min_groups=2, min_label_groups=1, min_differing=0, draws=200)


def _cohort(seed: int = 0, n_groups: int = 30) -> tuple[numpy.ndarray, numpy.ndarray, list[str]]:
    """Return #645's test cohort: 3 to 12 rows per group, a rate of positives per group, and scores that inform."""
    rng = numpy.random.default_rng(seed)
    y, s, g = [], [], []
    for i in range(n_groups):
        n = int(rng.integers(3, 13))
        labels = (rng.random(n) < rng.choice([0.1, 0.3, 0.6])).astype(int)
        y += labels.tolist()
        s += numpy.clip(0.35 + 0.3 * labels + rng.normal(0, 0.15, n), 0, 1).tolist()
        g += [f"g{(i * 7) % n_groups:02d}"] * n
    return numpy.array(y), numpy.array(s), g


def _table(y: Any, predicted: Any = None, score: Any = None, group: Any = None, **more: Any) -> Table:  # noqa: ANN401
    data = {"item": range(len(y)), "group": range(len(y)) if group is None else group, "label": y} | more
    outputs = {"predicted": predicted, "score": score}
    data |= {name: values for name, values in outputs.items() if values is not None}
    named = {name: name for name in ("predicted", "score", "split", "fold") if name in data}
    return Table.of(data, **NAMES, positive="1", **named)


def _of_645(
    y: numpy.ndarray, group: list[str], metrics: dict[str, Callable[..., float]], how: Resampling
) -> dict[str, list[float]]:
    """Return each metric in every draw of groups, by the loop of #645: rows put together, one-label draws left out."""
    rng, order = numpy.random.default_rng(how.seed), list(dict.fromkeys(group))
    members = [numpy.flatnonzero(numpy.array(group) == name) for name in order]
    held: dict[str, list[float]] = {name: [] for name in metrics}
    for _ in range(how.draws):
        rows = numpy.concatenate([members[i] for i in rng.integers(0, len(order), size=len(order))])
        if len(set(y[rows])) == 2:
            for name, metric in metrics.items():
                held[name].append(metric(rows))
    return held


def _check_the_report_against_645(draws: int) -> None:
    y, s, g = _cohort(seed=3, n_groups=40)
    p = (s >= 0.5).astype(int)
    how = Resampling(min_groups=2, min_label_groups=1, draws=draws, seed=42)
    found = classification_report(_table(y, p, s, g), "unseen_group", intervals=how).metrics
    drawn = _of_645(
        y,
        g,
        {
            "balanced_accuracy": lambda r: sk.balanced_accuracy_score(y[r], p[r]),
            "f1_positive": lambda r: sk.f1_score(y[r], p[r]),
            "auroc": lambda r: sk.roc_auc_score(y[r], s[r]),
            "pr_auc": lambda r: sk.average_precision_score(y[r], s[r]),
        },
        how,
    )
    for name, values in drawn.items():
        bounds = (found[name].low, found[name].high)
        assert bounds == pytest.approx(tuple(numpy.percentile(values, [2.5, 97.5])), abs=1e-12), name
        assert found[name].reason is None


def test_the_intervals_of_a_report_are_those_of_645() -> None:
    """On #645's cohort, seed and draws, each metric's bounds are those of its loop with scikit-learn's metrics."""
    _check_the_report_against_645(300)


@pytest.mark.slow
def test_the_intervals_of_a_report_are_those_of_645_with_its_own_draws() -> None:
    """The same with 2,000 draws."""
    _check_the_report_against_645(2000)


def test_a_difference_draws_the_same_groups_for_both() -> None:
    """The bounds and the p-value are those of #645's paired loop, the p-value with 1 added; rows may be shuffled."""
    y, s, g = _cohort()
    good = (s >= 0.5).astype(int)
    poor = numpy.where(numpy.random.default_rng(1).random(len(y)) < 0.1, 1 - good, good)
    noisy = s + numpy.random.default_rng(2).normal(0, 0.1, len(s))
    mixed = numpy.random.default_rng(5).permutation(len(y))
    second = _table(y[mixed], poor[mixed], noisy[mixed], [g[i] for i in mixed], item=mixed)
    how = Resampling(min_groups=2, min_label_groups=1, draws=300, seed=7)
    found = compare_classifiers(_table(y, good, s, g), second, "unseen_group", intervals=how)
    drawn = _of_645(
        y,
        g,
        {
            "balanced_accuracy": lambda r: (
                sk.balanced_accuracy_score(y[r], good[r]) - sk.balanced_accuracy_score(y[r], poor[r])
            ),
            "auroc": lambda r: sk.roc_auc_score(y[r], s[r]) - sk.roc_auc_score(y[r], noisy[r]),
        },
        how,
    )
    for name, values in drawn.items():
        row, held = found.metrics[name], numpy.array(values)
        assert (row.low, row.high) == pytest.approx(tuple(numpy.percentile(held, [2.5, 97.5])), abs=1e-12)
        fewer = min((held <= 1e-9).sum(), (held >= -1e-9).sum())
        assert row.p_value == pytest.approx(min(1, 2 * (fewer + 1) / (len(held) + 1)))
        assert row.value == pytest.approx(row.first - row.second)  # type: ignore[operator]
    assert found.metrics["balanced_accuracy"].first == pytest.approx(sk.balanced_accuracy_score(y, good))
    assert (found.rows, found.groups, found.settings["seed"], found.settings["draws"]) == (len(y), 30, 7, 300)


def _paired(rng: numpy.random.Generator, clusters: int, right: tuple[float, float]) -> tuple[Table, Table]:
    """Return #645's planted data: four rows per person, two of each label, each model right at its own rate."""
    y = numpy.tile([0, 1], 2 * clusters)
    group = numpy.repeat(numpy.arange(clusters), 4)
    first, second = (_table(y, numpy.where(rng.random(len(y)) < share, y, 1 - y), group=group) for share in right)
    return first, second


def test_a_planted_difference_is_found() -> None:
    """A difference of .10 over 100 people: the interval leaves out 0, and the p-value is small and never 0."""
    pair = _paired(numpy.random.default_rng(7), 100, (0.85, 0.75))
    row = compare_classifiers(*pair, "unseen_group", intervals=Resampling(draws=10000, seed=42)).metrics
    found = row["balanced_accuracy"]
    assert found.low is not None and found.low > 0
    assert found.p_value is not None and 2 / 10001 <= found.p_value < 0.05


@pytest.mark.slow
def test_without_a_difference_the_intervals_hold_0_and_p_values_are_even() -> None:
    """#645's coverage: of 1,000 datasets, 930 to 970 intervals hold 0, and 30 to 70 p-values are below .05."""
    rng, held, small = numpy.random.default_rng(2026), 0, 0
    for seed in range(1000):
        pair = _paired(rng, 100, (0.8, 0.8))
        found = compare_classifiers(*pair, "unseen_group", intervals=Resampling(seed=seed)).metrics
        row = found["balanced_accuracy"]
        assert row.low is not None and row.high is not None and row.p_value is not None
        held += row.low <= 0 <= row.high
        small += row.p_value < 0.05
    assert 930 <= held <= 970, held
    assert 30 <= small <= 70, small


def test_a_classifier_against_itself_has_no_difference() -> None:
    """No group differs, so there is no interval; when none is asked to, the p-value is 1."""
    y, s, g = _cohort()
    table = _table(y, (s >= 0.5).astype(int), s, g)
    asked = Resampling(min_groups=2, min_label_groups=1)
    none = compare_classifiers(table, table, "unseen_group", intervals=asked).metrics["auroc"]
    assert none.reason == "only 0 of 30 groups differ from the rest, below the minimum of 2" and none.p_value is None
    for row in compare_classifiers(table, table, "unseen_group", intervals=FEW).metrics.values():
        assert (row.value, row.low, row.high, row.p_value) == (0, 0, 0, 1)


def test_opposite_errors_within_a_person_count_as_a_difference() -> None:
    """One is wrong on a person's first row and the other on the second: equal shares, and yet the person differs."""
    y = numpy.tile([0, 1, 1], 40)
    one, two = y.copy(), y.copy()
    one[::6], two[1::6] = 1, 0
    first, second = (_table(y, p, group=numpy.arange(120) // 3) for p in (one, two))
    row = compare_classifiers(
        first, second, "unseen_group", intervals=Resampling(min_groups=2, min_label_groups=1)
    ).metrics
    assert row["balanced_accuracy"].reason is None and row["balanced_accuracy"].p_value is not None


def test_too_few_groups_have_no_interval_and_no_p_value() -> None:
    """The default asks for 60 groups; the reason has the count, and a perfect ranking has no interval either."""
    y, s, g = _cohort()
    table = _table(y, (s >= 0.5).astype(int), s, g)
    other = _table(y, y, y.astype(float), g)
    for row in compare_classifiers(table, other, "unseen_group").metrics.values():
        assert (row.low, row.high, row.p_value, row.reason) == (None, None, None, "30 groups, below the minimum of 60")
    perfect = classification_report(
        other, "unseen_group", intervals=Resampling(min_groups=2, min_label_groups=1)
    ).metrics
    assert perfect["auroc"].value == 1 and perfect["auroc"].low is None
    assert perfect["auroc"].reason == "only 0 of 30 groups differ from the rest, below the minimum of 2"


@pytest.mark.parametrize("rare", [9, 10], ids=["below", "at"])
def test_too_few_people_of_a_label_have_no_interval(rare: int) -> None:
    """People are counted, not rows, one with rows of both labels for both; the values stay, with the reason."""
    rng = numpy.random.default_rng(0)
    y = numpy.repeat(numpy.arange(100) < rare, 4).astype(int)
    y[-1] = 0
    y[:4] = [0, 1, 1, 1]
    tables = [_table(y, numpy.where(rng.random(400) < 0.7, y, 1 - y), group=numpy.arange(400) // 4) for _ in range(2)]
    how = Resampling(min_label_groups=10, draws=50)
    report = classification_report(tables[0], "unseen_group", intervals=how)
    found = compare_classifiers(tables[0], tables[1], "unseen_group", intervals=how)
    assert found.label_groups == {"0": 101 - rare, "1": rare}
    said = f"Groups with rows of each label: 0 {101 - rare}, 1 {rare}. One with rows of two labels counts for both."
    assert said in report.notes and said in found.notes
    scores: list[Score | Difference] = [*report.metrics.values(), *found.metrics.values()]
    for score in scores:
        assert score.value is not None
        assert score.reason == (
            f"{rare} groups with the label '1', below the minimum of 10 (the setting min_label_groups)"
            if rare < 10
            else None
        )
        assert (score.low is None) == (rare < 10)


def test_the_rarest_of_three_labels_counts() -> None:
    """A label only the model uses has no people and is not counted."""
    y = ["a"] * 40 + ["b"] * 40 + ["c"] * 4
    data = {"item": range(84), "group": range(84), "label": y, "predicted": ["d", *y[1:-1], "a"]}
    found = classification_report(Table.of(data, **NAMES, predicted="predicted"), "unseen_group")
    assert (
        found.metrics["accuracy"].reason
        == "4 groups with the label 'c', below the minimum of 40 (the setting min_label_groups)"
    )


def test_draws_with_one_label_have_no_value() -> None:
    """With the positive label in one of three groups, over a quarter of the draws lack it: no interval is given."""
    y = numpy.array([0, 0, 0, 0, 1, 1])
    table = _table(y, y, group=list("aabbcc"))
    found = classification_report(table, "unseen_group", intervals=FEW).metrics
    assert str(found["balanced_accuracy"].reason).startswith("no value in ") and found["accuracy"].low is None


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"item": [0, 1, 2, 9]}, "items in only one: 2"),
        ({"group": ["p", "p", "q", "p"]}, "items with another group: 1"),
        ({"y": [0, 1, 1, 0]}, "items with another true label: 2"),
        (
            {"item": [0, 1, 2, 9], "y": [1, 1, 0, 1]},
            "items in only one: 2, items with another true label: 1",
        ),
    ],
    ids=["items", "groups", "labels", "two_of_them"],
)
def test_tables_of_other_rows_are_refused(change: dict[str, Any], message: str) -> None:
    """The message counts what differs and names no item."""
    rows: dict[str, Any] = {"y": [0, 1, 0, 1], "predicted": [0, 1, 1, 1], "group": ["p", "p", "q", "q"]}
    with pytest.raises(ValueError, match=f"do not hold the same test rows: {message}$"):
        compare_classifiers(_table(**rows), _table(**(rows | change)), "unseen_group")


def test_only_the_test_rows_must_agree() -> None:
    """One model may have had more people to train on; each table's own split is checked."""
    y, predicted, split = [0, 1, 1, 0, 1], [0, 1, 1, 1, 1], ["train", "train", "test", "test", "test"]
    one = _table(y, predicted, group=list("abcde"), split=split)
    more = _table([*y, 1], [*predicted, 1], group=list("abcdef"), split=[*split, "train"])
    found = compare_classifiers(one, more, "unseen_group")
    assert (found.rows, found.evidence) == (3, "checked")
    bare = _table(y[2:], predicted[2:], group=list("cde"), item=[2, 3, 4])
    assert compare_classifiers(one, bare, "unseen_group").evidence == "declared"


def test_a_draw_without_one_of_the_labels_has_no_value() -> None:
    """A label of one person in 100 is in about 63 % of the draws: the others have no value, so there is no interval."""
    rng = numpy.random.default_rng(0)
    y = numpy.where(numpy.arange(300) < 3, 2, rng.integers(0, 2, 300))
    predicted = numpy.where(rng.random(300) < 0.8, y, 0)
    scores = {str(k): (y == k) + rng.normal(size=300) for k in range(3)}
    data = {"item": range(300), "group": numpy.arange(300) // 3, "label": y, "predicted": predicted} | scores
    table = Table.of(data, **NAMES, predicted="predicted", score={k: k for k in scores})
    for name, score in classification_report(
        table, "unseen_group", intervals=Resampling(min_label_groups=1)
    ).metrics.items():
        assert score.value is not None and score.low is None, name
        assert str(score.reason).startswith("no value in 3"), name


def test_with_a_score_per_label_each_draw_averages_the_labels() -> None:
    """The bounds are those of the mean over three labels, each against the rest, computed one draw at a time."""
    rng = numpy.random.default_rng(4)
    y = rng.integers(0, 3, 120)
    scores = {str(k): (y == k) + rng.normal(size=120) for k in range(3)}
    data = {"item": range(120), "group": numpy.repeat(range(20), 6), "label": y} | scores
    how = Resampling(min_groups=2, min_label_groups=1, draws=60)
    found = classification_report(Table.of(data, **NAMES, score={k: k for k in scores}), "unseen_group", intervals=how)
    drawn = []
    for picked in numpy.concatenate(list(group_draws(20, how))):
        rows = numpy.concatenate([numpy.arange(6 * i, 6 * i + 6) for i in picked])
        drawn.append(numpy.mean([sk.roc_auc_score(y[rows] == int(k), s[rows]) for k, s in scores.items()]))
    auroc = found.metrics["auroc"]
    assert (auroc.low, auroc.high) == pytest.approx(tuple(numpy.percentile(drawn, [2.5, 97.5])), abs=1e-12)


def test_a_column_one_table_lacks_gives_a_reason() -> None:
    """The metrics of labels and of scores are each there, without a difference."""
    y = [0, 1, 0, 1]
    found = compare_classifiers(_table(y, y), _table(y, score=[0.1, 0.8, 0.4, 0.9]), "unseen_group").metrics
    assert found["auroc"] == Difference(None, 1.0, None, reason="first: the table has no score= column")
    assert found["accuracy"].reason == "second: the table has no predicted= column"
    other = Table.of({"item": range(4), "group": range(4), "label": y, "predicted": y}, **NAMES, predicted="predicted")
    with pytest.raises(ValueError, match="different positive labels"):
        compare_classifiers(_table(y, y), other, "unseen_group")


def test_folds_are_said_to_share_training_groups() -> None:
    """The note is there with an interval over several folds, and not for one fold."""
    y, s, g = _cohort()
    fold = [int(name[1:]) % 3 for name in g]
    first, second = (_table(y, (s >= at).astype(int), group=g, fold=fold) for at in (0.5, 0.6))
    how = Resampling(min_groups=2, min_label_groups=1, draws=50)
    together, alone = (compare_classifiers(first, second, "unseen_group", fold=f, intervals=how) for f in (None, 1))
    assert (together.folds, together.fold, alone.folds, alone.fold) == (3, None, 1, "1")
    assert [any("share training groups" in note for note in found.notes) for found in (together, alone)] == [
        True,
        False,
    ]
    for found in (together, alone):
        assert any("if it were trained again" in note for note in found.notes)


def test_scores_of_folds_on_other_scales_are_said_to_lower_the_auroc() -> None:
    """The note of the report is in the comparison, with several folds and scores only."""
    y, s, g = _cohort()
    fold = [int(name[1:]) % 3 for name in g]
    tables = [_table(y, (s >= 0.5).astype(int), s + shift * numpy.array(fold), g, fold=fold) for shift in (0, 1)]
    together, alone = (compare_classifiers(tables[0], tables[1], "unseen_group", fold=f) for f in (None, 1))
    said = [
        any("The scores of all 3 folds are ranked together" in n for n in found.notes) for found in (together, alone)
    ]
    assert said == [True, False]
    labels = [_table(y, (s >= at).astype(int), group=g, fold=fold) for at in (0.5, 0.6)]
    assert not any("ranked together" in n for n in compare_classifiers(labels[0], labels[1], "unseen_group").notes)


def test_the_comparison_prints_and_is_plain_json() -> None:
    """The text has a p column and no verdict; the settings and the groups are in the JSON and the digest."""
    y, s, g = _cohort()
    first, second = (_table(y, (s >= at).astype(int), group=g) for at in (0.5, 0.7))
    found = compare_classifiers(
        first, second, "unseen_group", intervals=Resampling(min_groups=2, min_label_groups=1, draws=100)
    )
    lines = str(found).splitlines()
    assert lines[0] == f"unseen_group (declared): {len(y)} rows of 30 groups"
    assert lines[2].split() == ["metric", "first", "second", "difference", "interval", "p"]
    assert "significant" not in str(found)
    plain = json.loads(json.dumps(found.to_dict(), allow_nan=False))
    assert plain["settings"]["draws"] == 100 and plain["groups"] == 30 and plain["notes"]
    assert list(found.to_frame("metrics")["metric"]) == list(found.metrics)
    again = compare_classifiers(
        first, second, "unseen_group", intervals=Resampling(min_groups=2, min_label_groups=1, draws=100, seed=1)
    )
    assert again.digest != found.digest


def test_weighted_ranking_metrics_are_those_of_scikit_learn() -> None:
    """With ties and weights of 0, both agree in every draw; the mean placement of either label is the AUROC."""
    rng = numpy.random.default_rng(0)
    for _ in range(20):
        side, score = rng.random(60) < 0.4, numpy.round(rng.normal(size=60), 1)
        weights = rng.integers(0, 3, size=(5, 60))
        auroc, average = weighted_metrics(score, side, weights)
        for row, a, p in zip(weights, auroc, average, strict=True):
            assert a == pytest.approx(sk.roc_auc_score(side, score, sample_weight=row), abs=1e-12)
            assert p == pytest.approx(sk.average_precision_score(side, score, sample_weight=row), abs=1e-12)
        placed = placements(score, side)
        assert placed[side].mean() == pytest.approx(sk.roc_auc_score(side, score), abs=1e-12)
        assert placed[~side].mean() == pytest.approx(sk.roc_auc_score(side, score), abs=1e-12)
    lost = weighted_metrics(score, side, (side * 1.0)[None])
    assert numpy.isnan(lost[0]).all() and numpy.isnan(lost[1]).all()


def test_help_names_the_fewest_people_as_the_settings_have_them() -> None:
    """The limit comes right after what the function does."""
    how = Resampling()
    for function in (classification_report, compare_classifiers):
        limit = str(function.__doc__).split("\n\n")[1]
        assert f"fewer than {how.min_groups} groups" in limit and f"fewer than {how.min_label_groups} with" in limit


def test_help_and_the_page_say_how_often_an_interval_misses_above_the_minimum() -> None:
    """Both name the largest share measured from the minimum on: up to an AUROC of 0.97, and at 0.99."""
    fewest, page = Resampling().min_label_groups, " ".join(evaluation_page().split())
    assert DEFAULTS["few_of_a_label"]["auroc"][-2:] == [0.97, 0.99]
    for function, what in ((classification_report, "one"), (compare_classifiers, "difference")):
        rows = [row for people, row in DEFAULTS["few_of_a_label"][what].items() if people >= fewest]
        usual, near = (max(100 * share for row in rows for share in row[part]) for part in (slice(3), slice(3, 4)))
        told = f"in about {usual:.0f} % of cases rather than 5 %"
        for text in (" ".join(str(function.__doc__).split()), page):
            assert told in text and f"at 0.99 it was about {near:.0f} %" in text
