"""`delong` against a published example and the definition, on #645's inputs, and what it refuses."""

import json
from typing import Any

import numpy
import pytest
from senselab.evaluation import DeLongSettings, SplitViolation, Table, compare_classifiers, delong
from senselab.evaluation.resampling import DEFAULTS
from senselab.reference._code_pages import evaluation_page

pytestmark = pytest.mark.logic
ANY = DeLongSettings(min_each=2)
sk = pytest.importorskip("sklearn.metrics")

OVARIAN = """
3.0 5.8 10 0 3.2 6.3 5 1 3.9 6.8 3 1 2.8 4.8 6 0 3.2 5.8 3 1 0.9 4.0 5 0 2.5 5.7 8 0 1.6 5.6 5 1 3.8 5.7 5 1
3.7 6.7 6 1 3.2 5.4 4 1 3.8 6.6 6 1 4.1 6.6 5 1 3.6 5.7 5 1 4.3 7.0 4 1 3.6 6.7 4 0 2.3 4.4 6 1 4.2 7.6 4 0
4.0 6.6 6 0 3.5 5.8 6 1 3.8 6.8 7 1 3.0 4.7 8 0 4.5 7.4 5 1 3.7 7.4 5 1 3.1 6.6 6 1 4.1 8.2 6 1 4.3 7.0 5 1
4.3 6.5 4 1 3.2 5.1 5 1 2.6 4.7 6 1 3.3 6.8 6 0 1.7 4.0 7 0 3.7 6.1 5 1 3.3 6.3 7 1 4.2 7.7 6 1 3.5 6.2 5 1
2.9 5.7 9 0 2.1 4.8 7 1 2.8 6.2 8 0 4.0 7.0 7 1 3.3 5.7 6 1 3.7 6.9 5 1 3.6 6.6 5 1
"""
"""Albumin, total protein, K-G score and outcome of the patients of DeLong et al. (1988) who have all three."""


def _table(y: Any, score: Any, **more: Any) -> Table:  # noqa: ANN401
    data = {"item": range(len(y)), "group": range(len(y)), "label": y, "score": score} | more
    named = {name: name for name in ("split", "fold", "predicted") if name in data}
    return Table.of(data, item="item", group="group", label="label", score="score", positive="1", **named)


def _case(seed: int, n: int = 120) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    """Return #645's labels and its two correlated scores, rounded so that some are equal."""
    rng = numpy.random.default_rng(seed)
    y = (rng.random(n) < 0.35).astype(int)
    shared = rng.normal(0, 1, n)
    a = numpy.round((0.9 * y + shared + rng.normal(0, 0.6, n)) / 0.05) * 0.05
    b = numpy.round((0.5 * y + shared + rng.normal(0, 0.9, n)) / 0.05) * 0.05
    return y, a, b


@pytest.mark.parametrize(
    ("column", "area", "error", "difference", "of_difference", "bounds", "p"),
    [
        (0, 0.7366, 0.0927, 0.0108, 0.0953, (-0.1761, 0.1976), 0.9102),
        (1, 0.6478, 0.1000, -0.0780, 0.1046, (-0.2830, 0.1271), 0.4561),
    ],
    ids=["albumin", "total_protein"],
)
def test_the_published_example(  # noqa: PLR0913 - the numbers of one printed row
    column: int,
    area: float,
    error: float,
    difference: float,
    of_difference: float,
    bounds: tuple[float, float],
    p: float,
) -> None:
    """Each number printed in the SAS/STAT guide for the data of DeLong et al. is met to its last digit."""
    rows = numpy.array(OVARIAN.split(), dtype=float).reshape(-1, 4)
    found = delong(_table(rows[:, 3], rows[:, column]), _table(rows[:, 3], -rows[:, 2]), "unseen_group", settings=ANY)
    got = (found.first, found.first_variance**0.5, found.second, found.second_variance**0.5)  # type: ignore[operator]
    assert got == pytest.approx((area, error, 0.7258, 0.1028), abs=5.1e-5)
    tested = (found.value, found.standard_error, found.low, found.high, found.p_value)
    assert tested == pytest.approx((difference, of_difference, *bounds, p), abs=5.1e-5)
    assert (found.rows, found.positives, found.negatives) == (43, 31, 12)


def test_the_variances_are_those_of_the_definition() -> None:
    """On #645's 20 cases with ties, they are those of all pairs compared one by one, and the areas scikit-learn's."""
    for seed in range(20):
        y, *scores = _case(seed)
        found = delong(_table(y, scores[0]), _table(y, scores[1]), "unseen_group", settings=ANY)
        sides = []
        for s in scores:
            up, down = s[y == 1][:, None], s[y == 0][None, :]
            won = (up > down) + 0.5 * (up == down)
            sides.append((won.mean(axis=1), won.mean(axis=0)))
        up_part, down_part = (numpy.cov(a, b) / len(a) for a, b in zip(*sides, strict=True))
        covariance = up_part + down_part
        want = (covariance[0, 0], covariance[1, 1], covariance[0, 1])
        assert (found.first_variance, found.second_variance, found.covariance) == pytest.approx(want, abs=1e-12)
        assert (found.first, found.second) == pytest.approx([sk.roc_auc_score(y, s) for s in scores], abs=1e-12)
        assert found.standard_error == pytest.approx((want[0] + want[1] - 2 * want[2]) ** 0.5)
        assert found.z == pytest.approx(found.value / found.standard_error)  # type: ignore[operator]


def test_a_person_with_two_rows_is_refused() -> None:
    """The message has the count and names the comparison that draws whole people."""
    y, a, b = _case(0)
    group = [0, 0, 1, 1, *range(4, len(y))]
    first, second = (_table(y, s, group=group) for s in (a, b))
    with pytest.raises(ValueError, match=r"^2 of 118 groups have more than one row.*compare_classifiers"):
        delong(first, second, "unseen_group")
    assert compare_classifiers(first, second, "unseen_group").metrics["auroc"].value is not None


@pytest.mark.parametrize(
    ("y", "scores", "settings", "reason"),
    [
        ([0] * 20 + [1] * 7, None, None, "7 rows of a label, below the minimum of 40 (the setting min_each)"),
        (
            [0, 1] * 10,
            ([0.1, 0.9] * 10, [0.5] * 20),
            ANY,
            "the areas do not vary from row to row, so there is no error",
        ),
        (
            [0, 1] * 10,
            ([0.1, 0.2, 0.3, 0.4] * 5,) * 2,
            ANY,
            "the areas do not vary from row to row, so there is no error",
        ),
    ],
    ids=["few_of_a_label", "perfect_against_constant", "itself"],
)
def test_without_an_error_there_is_no_p_value(
    y: list[int],
    scores: Any,  # noqa: ANN401
    settings: DeLongSettings | None,
    reason: str,
) -> None:
    """The areas and their difference stay; the bounds, z and p are None with the reason."""
    drawn = numpy.random.default_rng(0).random((2, len(y)))
    a, b = drawn if scores is None else scores
    found = delong(_table(y, a), _table(y, b), "unseen_group", settings=settings)
    assert (found.low, found.high, found.z, found.p_value, found.reason) == (None, None, None, None, reason)
    assert found.value is not None and reason in str(found)


def test_a_missing_score_is_said_and_a_table_without_scores_is_refused() -> None:
    """A row the model failed on gives no area; the tables have to have one score column each."""
    y, a, b = _case(1)
    found = delong(_table(y, [None, *a[1:]]), _table(y, b), "unseen_group")
    assert (found.first, found.value, found.reason) == (None, None, "first: no score for 1 row")
    data = {"item": range(len(y)), "group": range(len(y)), "label": y, "predicted": y}
    bare = Table.of(data, item="item", group="group", label="label", predicted="predicted", positive="1")
    with pytest.raises(ValueError, match="score="):
        delong(bare, _table(y, b), "unseen_group")
    with pytest.raises(ValueError, match="another true label: 1"):
        delong(_table(y, a), _table([1 - y[0], *y[1:]], b), "unseen_group")


def test_the_split_is_checked_and_the_result_says_how_it_was_made() -> None:
    """A fold is scored alone when asked; the settings, the people and the tables are in the result, and no verdict."""
    y, a, b = _case(2)
    first, second = (_table(y, s, fold=[i % 3 for i in range(len(y))]) for s in (a, b))
    together, alone = (delong(first, second, "unseen_group", fold=fold) for fold in (None, 1))
    assert (together.evidence, together.folds, together.rows, alone.fold, alone.rows) == ("checked", 3, 120, "1", 40)
    assert [note.split(" folds")[0] for note in together.notes] == ["The scores of all 3", "The models of the"]
    assert not alone.notes
    wide = delong(first, second, "unseen_group", settings=DeLongSettings(confidence=0.99))
    assert wide.low < together.low and wide.digest != together.digest  # type: ignore[operator]
    plain = json.loads(json.dumps(wide.to_dict(), allow_nan=False))
    assert plain["settings"] == {"confidence": 0.99, "min_each": 40} and plain["groups"] == 120
    assert "significant" not in str(wide)
    leaking = {"split": ["train"] * 60 + ["test"] * 60, "group": [*range(60), 0, *range(61, 120)]}
    with pytest.raises(SplitViolation):
        delong(_table(y, a, **leaking), _table(y, b, **leaking), "unseen_group")


def test_help_and_the_page_name_the_fewest_rows_and_how_often_the_bounds_miss() -> None:
    """The limits come right after what the function does, with the numbers of the settings and the table."""
    fewest, measured = DeLongSettings().min_each, DEFAULTS["delong"]["missed"]
    usual, near = (max(100 * measured[rows][at] for rows in measured if rows >= fewest) for at in (0, 1))
    limits = " ".join(str(delong.__doc__).split("\n\n")[1].split())
    assert f"fewer than {fewest} rows" in limits
    for text in (limits, " ".join(evaluation_page().split())):
        assert f"miss the true difference in about {usual:.0f} % of cases rather than 5 %" in text
        assert f"At 0.99 against 0.95 it was about {near:.0f} %" in text
