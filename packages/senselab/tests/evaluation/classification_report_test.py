"""`classification_report`: #645's values, chance, what is undefined, what is refused, and the printed example."""

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from senselab.evaluation import ClassificationReport, Score, Splits, SplitViolation, Table, classification_report

import senselab as sl

pytestmark = pytest.mark.logic

GOLDEN = json.loads((Path(__file__).parent / "data" / "classification_1x.json").read_text())
"""Written by `benchmarks/evaluation_golden_1x.py`."""
TOLERANCE = 1e-12
"""Floats agree to this absolute difference: rounding in the last digits, from another numpy or order of summing."""
ROLE = {"r": "train", "v": "val", "t": "test"}
INVALID = "INVALID"
NAMES = {"item": "item", "group": "group", "label": "label"}


def _table(label: Sequence[object], predicted: Sequence[object] | None = None, **columns: Any) -> Table:  # noqa: ANN401
    rows = range(len(label))
    data = {"item": rows, "group": rows, "label": label, "predicted": predicted} | columns
    named = {name: name for name in ("split", "fold", "score") if name in columns}
    guess = None if predicted is None else "predicted"
    positive = "b" if "score" in columns else None
    return Table.of(
        {k: v for k, v in data.items() if v is not None}, **NAMES, predicted=guess, positive=positive, **named
    )


def _same(got: float, want: float | None) -> None:
    assert math.isnan(got) if want is None else got == pytest.approx(want, abs=TOLERANCE, rel=0)


def _same_metric(got: Score, want: Mapping[str, float] | None) -> None:
    if want is None:
        assert math.isnan(got.value) and got.reason
        return
    for name, value in want.items():
        _same({"floor": got.chance}.get(name, getattr(got, name, math.nan)), value)


@pytest.mark.parametrize("case", GOLDEN["reports"], ids=lambda case: str(case["name"]))
def test_the_values_are_those_of_645(case: dict[str, Any]) -> None:
    """Counts are equal and floats agree on #645's own cohort; a training row per label leaves the scores unchanged."""
    want, positive = case["report"], case["positive"]
    trained = list(want["labels"])
    truth = trained + case["label"].split()
    data: dict[str, Any] = {
        "item": range(len(truth)),
        "group": [min(i, len(trained)) for i in range(len(truth))],
        "label": truth,
        "predicted": trained + [None if p == INVALID else p for p in case["predicted"].split()],
        "split": ["train"] * len(trained) + ["test"] * want["n"],
    }
    columns = {f"score {name}": [0.0] * len(trained) + column.split() for name, column in case["scores"].items()}
    data |= {name: [float(v) for v in column] for name, column in columns.items()}
    score = f"score {positive}" if positive else {name: f"score {name}" for name in case["scores"]}
    table = Table.of(data, **NAMES, predicted="predicted", split="split", score=score, positive=positive)
    got = classification_report(table, "unseen_group")

    order = [want["labels"].index(name) for name in got.labels]
    counts = want["confusion_matrix"]["counts"]
    assert got.confusion == tuple(tuple(counts[i][j] for j in [*order, len(order)]) for i in order)
    assert (got.rows, got.without_prediction) == (want["n"], sum(row[-1] for row in counts))
    names = {"accuracy": "accuracy", "f1_macro": "macro_f1", "mcc": "mcc", "f1": "f1_positive"}
    wanted = {"balanced_accuracy": want["balanced_accuracy"]} | {
        new: want["secondary"].get(old) for old, new in names.items() if positive or old != "f1"
    }
    wanted |= {"auroc": want["roc_auc"], "pr_auc": want["average_precision"]}
    assert set(got.metrics) == set(wanted)
    for name, metric in wanted.items():
        _same_metric(got.metrics[name], metric)
    for name, label in got.labels.items():
        per_class = want["per_class"][name]
        assert label.examples == per_class["support"]
        for field in ("precision", "recall", "f1", "prevalence"):
            _same(getattr(label, field), per_class[field])
        _same(label.predicted, want["predicted_prevalence"][name])


@pytest.mark.parametrize("split", GOLDEN["splits"], ids=lambda split: str(split["name"]))
def test_a_split_is_judged_as_645_judges_it(split: dict[str, Any]) -> None:
    """A split #645 accepts gives the same rows; one it refuses is refused with the same number of people."""
    subject, label = (GOLDEN["cohort"][name].split() for name in ("subject", "label"))
    folds = split["folds"]
    data = {
        "item": [*range(len(subject))] * len(folds),
        "group": subject * len(folds),
        "label": label * len(folds),
        "predicted": label * len(folds),
        "split": [ROLE[letter] for fold in folds for letter in fold],
        "fold": [i for i, fold in enumerate(folds) for _ in fold],
    }
    table = Table.of(data, **NAMES, predicted="predicted", split="split", fold="fold")
    if split["leaking"]:
        with pytest.raises(SplitViolation, match=f"^{split['leaking']} groups are"):
            Splits.from_table(table, "unseen_group")
        return
    splits = Splits.from_table(table, "unseen_group")
    for i, fold in enumerate(folds):
        for letter, role in ROLE.items():
            wanted = [i * len(subject) + j for j, found in enumerate(fold) if found == letter]
            assert splits.rows(role, fold=i).tolist() == wanted


def _by_definition(truth: Sequence[str], predicted: Sequence[str]) -> dict[str, float]:
    """Balanced accuracy, macro-F1 and the Matthews correlation, each counted from the rows by its definition."""
    recalls, f1s = [], []
    for name in set(truth):
        hits = sum(t == p == name for t, p in zip(truth, predicted, strict=True))
        recalls.append(hits / truth.count(name))
        f1s.append(2 * hits / (truth.count(name) + predicted.count(name)))
    x, y = (numpy.array([[v == name for name in "abc"] for v in column], float) for column in (truth, predicted))
    x, y = x - x.mean(axis=0), y - y.mean(axis=0)
    spread = math.sqrt((x * x).sum() * (y * y).sum())
    mcc = float((x * y).sum() / spread) if len(set(truth)) > 1 and len(set(predicted)) > 1 else 0.0
    return {"balanced_accuracy": sum(recalls) / len(recalls), "macro_f1": sum(f1s) / len(f1s), "mcc": mcc}


@settings(max_examples=100, deadline=None)
@given(st.lists(st.tuples(st.sampled_from("abc"), st.sampled_from("abc")), min_size=1, max_size=40), st.randoms())
def test_label_metrics_follow_their_definitions_in_any_row_order(rows: list[tuple[str, str]], random: Any) -> None:  # noqa: ANN401
    """Each metric is what a count of the rows gives, whatever their order."""
    truth, predicted = [t for t, _ in rows], [p for _, p in rows]
    got = classification_report(_table(truth, predicted), "unseen_group").metrics
    for name, value in _by_definition(truth, predicted).items():
        _same(got[name].value, value)
    random.shuffle(rows)
    again = classification_report(_table([t for t, _ in rows], [p for _, p in rows]), "unseen_group").metrics
    assert {name: score.value for name, score in again.items()} == {name: score.value for name, score in got.items()}


def test_always_answering_the_commonest_label_is_chance() -> None:
    """A constant answer has a high accuracy, and no metric rises above chance."""
    report = classification_report(_table(["a"] * 90 + ["b"] * 10, ["a"] * 100, score=[0.5] * 100), "unseen_group")
    assert report.metrics["accuracy"].value == 0.9
    for name in ("accuracy", "balanced_accuracy", "mcc", "auroc", "pr_auc"):
        assert report.metrics[name].lift == pytest.approx(0, abs=TOLERANCE)
    assert report.metrics["macro_f1"].lift < 0


def test_a_label_without_examples_is_nan() -> None:
    """A label only the model uses has no recall, and does not enter the means or chance."""
    report = classification_report(_table(["a", "a", "b", "b"], ["a", "c", "b", "b"]), "unseen_group")
    assert math.isnan(report.labels["c"].recall) and math.isnan(report.labels["c"].f1)
    assert report.labels["c"].precision == 0
    assert report.metrics["balanced_accuracy"] == Score(0.75, 0.5)


def test_a_missing_prediction_is_a_counted_miss() -> None:
    """A row the model failed on lowers recall and is counted, never dropped."""
    report = classification_report(_table(["a", "a", "b", "b"], ["a", None, "b", "b"]), "unseen_group")
    assert (report.rows, report.without_prediction) == (4, 1)
    assert report.labels["a"].recall == 0.5
    assert "1 rows have no prediction and count as misses" in str(report)


def test_undefined_metrics_say_why() -> None:
    """Missing scores, scores without predictions and a single label each give NaN and a reason."""
    missing = _table(["a", "b", "b"], ["a", "b", "b"], score=[0.1, None, 0.9])
    assert classification_report(missing, "unseen_group").metrics["auroc"].reason == "1 rows have no score"
    alone = classification_report(_table(["a", "a", "b", "b"], score=[0.1, 0.2, 0.3, 0.4]), "unseen_group")
    assert alone.metrics["auroc"] == Score(1.0, 0.5)
    assert math.isnan(alone.metrics["balanced_accuracy"].value)
    assert alone.metrics["balanced_accuracy"].reason == "the table has no predicted= column"
    assert (alone.confusion, alone.without_prediction) == ((), 0)
    single = classification_report(_table(["b", "b"], ["b", "a"], score=[0.1, 0.2]), "unseen_group")
    assert single.metrics["auroc"].reason == "every row has one label"
    assert math.isnan(single.metrics["balanced_accuracy"].normalized_lift)


def test_the_split_is_checked_before_anything_is_scored() -> None:
    """A person in training and test is refused; without a split column the report says `declared`."""
    columns = {"split": ["train", "train", "test", "test"], "group": ["p", "p", "q", "q"]}
    report = classification_report(_table("abab", "abab", **columns), "unseen_group")
    assert (report.evidence, report.rows, report.groups) == ("checked", 2, 1)
    assert classification_report(_table("abab", "abab"), "unseen_group").evidence == "declared"
    columns["group"] = ["p", "p", "q", "p"]
    with pytest.raises(SplitViolation, match="1 groups"):
        classification_report(_table("abab", "abab", **columns), "unseen_group")
    with pytest.raises(ValueError, match="'unseen_group'"):
        classification_report(_table("abab", "abab"), "seen_group")  # type: ignore[arg-type]


def test_folds_are_scored_together_or_one_by_one() -> None:
    """Without `fold` every fold's test rows are scored once; an item tested twice must be scored by fold."""
    columns = {"group": list("ppqqrr"), "fold": [1, 1, 2, 2, 3, 3]}
    table = _table("ababab", "abaabb", **columns)
    together = classification_report(table, "unseen_group")
    assert (together.rows, together.folds) == (6, 3)
    second = classification_report(table, "unseen_group", fold=2)
    assert (second.rows, second.folds, second.metrics["accuracy"].value) == (2, 1, 0.5)
    twice = {"item": [0, 1, 2, 3] * 2, "group": list("ppqq") * 2, "fold": [1] * 4 + [2] * 4}
    repeated = _table("abababab", "abababab", split=["train", "train", "test", "test"] * 2, **twice)
    with pytest.raises(ValueError, match="2 test rows repeat an item"):
        classification_report(repeated, "unseen_group")
    assert classification_report(repeated, "unseen_group", fold=1).rows == 2
    with pytest.raises(ValueError, match="fold="):
        classification_report(_table("ab", "ab"), "unseen_group", fold=1)


def test_the_report_is_plain_json() -> None:
    """`to_dict` holds no NaN, and carries each metric's lifts and the table's digest."""
    table = _table(["a", "a", "b", "b"], ["a", "c", "b", "b"], score=[0.1, None, 0.8, 0.9])
    found = json.loads(json.dumps(classification_report(table, "unseen_group").to_dict(), allow_nan=False))
    assert found["metrics"]["balanced_accuracy"] == {
        "value": 0.75,
        "chance": 0.5,
        "reason": "",
        "lift": 0.25,
        "normalized_lift": 0.5,
    }
    assert found["labels"]["c"]["recall"] is None
    assert found["table"] == table.digest
    assert set(found["versions"]) == {"senselab", "numpy", "scikit-learn"}


PRINTED = """\
unseen_group (checked): 6 rows of 3 groups
1 rows have no prediction and count as misses

metric             value  chance    lift
balanced_accuracy  0.833   0.500  +0.333
macro_f1           0.900   0.500  +0.400
mcc                0.754   0.000  +0.754
accuracy           0.833   0.500  +0.333
f1_positive        0.800   0.667  +0.133
auroc              0.889   0.500  +0.389
pr_auc             0.917   0.500  +0.417

label  examples  groups  prevalence  predicted  precision  recall     f1
no            3       3       0.500      0.500      1.000   1.000  1.000
yes           3       3       0.500      0.333      1.000   0.667  0.800
"""


def example() -> ClassificationReport:
    """A person's own table: three people to test on, three trained on, one clip the model gave no answer for."""
    data = {
        "clip": ["c01", "c02", "c03", "c04", "c05", "c06", "c07", "c08", "c09", "c10"],
        "speaker": ["s1", "s1", "s2", "s2", "s3", "s3", "s4", "s4", "s5", "s5"],
        "hoarse": ["yes", "no", "yes", "no", "yes", "no", "yes", "no", "yes", "no"],
        "answer": [None, None, None, None, "yes", "no", "yes", "no", None, "no"],
        "p": [None, None, None, None, 0.9, 0.2, 0.7, 0.4, 0.3, 0.1],
        "part": ["train", "train", "train", "train", "test", "test", "test", "test", "test", "test"],
    }
    table = sl.evaluation.Table.of(
        data, item="clip", group="speaker", label="hoarse", predicted="answer", score="p", positive="yes", split="part"
    )
    return sl.evaluation.classification_report(table, "unseen_group")


def test_the_example_prints_its_tables() -> None:
    """The report prints one line per metric and one per label."""
    assert str(example()) + "\n" == PRINTED


def test_scores_are_read_only() -> None:
    """A report cannot be changed after it was made."""
    report = example()
    with pytest.raises(TypeError):
        report.metrics["auroc"] = Score(1.0, 0.5)  # type: ignore[index]
    assert numpy.isfinite(report.metrics["auroc"].value)
