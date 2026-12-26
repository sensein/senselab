"""Write the classification reports and split checks of #645, the goldens `senselab.evaluation` meets.

Usage, in the environment of a checkout of #645 (3efb00c04) synced under its own lock::

    PYTHONPATH=CHECKOUT/src python benchmarks/evaluation_golden_1x.py OUT.json CHECKOUT

The rows are #645's own synthetic cohort (`make_cohort` of its evaluation tests), its labels redrawn for the cases of
four labels, with seeded predictions and scores.
Columns are written as text joined by spaces; scores have three decimals, so they tie. `reports` holds each case's
columns and `score_classification`'s report of them. `splits` holds, for one split of each scheme, a letter per row of
the cohort (`r` train, `v` val, `t` test) for each fold, and how many subjects `check_split` says leak.
"""

import argparse
import importlib
import importlib.util
import json
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy

SEED = 645
INVALID = "INVALID"
INVALID_SHARE = 0.03
"""The share of predictions #645 cannot parse."""
EVERY = 4
"""One clip of the cohort in this many is in a report, to keep the file small."""
FOLDS = 3
KINDS = ("breathy", "hoarse", "rough", "typical")
LETTERS = {"train": "r", "val": "v", "test": "t"}
PACKAGES = ("numpy", "scipy", "sklearn")


def _fixtures(checkout: Path) -> ModuleType:
    """The conftest of #645's evaluation tests, which builds its cohort and its leaking splits."""
    spec = importlib.util.spec_from_file_location("golden_645", checkout / "src/tests/utils/evaluation/conftest.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _text(values: Sequence[object] | numpy.ndarray) -> str:
    return " ".join(str(v) for v in values)


def _predictions(rng: numpy.random.Generator, best: numpy.ndarray) -> numpy.ndarray:
    return numpy.where(rng.random(len(best)) < INVALID_SHARE, INVALID, best)


def _case(  # noqa: PLR0913 - a report's inputs
    name: str,
    truth: numpy.ndarray,
    predicted: numpy.ndarray,
    scores: Mapping[str, numpy.ndarray],
    labels: Sequence[str],
    positive: str | None = None,
) -> dict[str, Any]:
    from senselab.utils.evaluation.classification import score_classification

    given = next(iter(scores.values())) if positive else numpy.column_stack(list(scores.values()))
    report = score_classification(
        truth,
        predicted,
        labels=labels,
        protocol="unseen_subject",
        split_name="test",
        n_dropped=0,
        split_report=None,
        y_score=given,
        positive_label=positive,
    ).to_dict()
    return {
        "name": name,
        "positive": positive,
        "label": _text(truth),
        "predicted": _text(predicted),
        "scores": {label: _text(column) for label, column in scores.items()},
        "report": {
            key: report[key]
            for key in ("n", "labels", "balanced_accuracy", "secondary", "roc_auc", "average_precision")
            + ("per_class", "prevalence", "predicted_prevalence", "confusion_matrix")
        },
    }


def _reports(cohort: Any) -> list[dict[str, Any]]:  # noqa: ANN401 - #645's Cohort
    rng = numpy.random.default_rng(SEED)
    labels = cohort.labels[::EVERY]
    truth = numpy.where(labels == 1, "yes", "no")
    score = numpy.round(numpy.clip(rng.normal(0.35 + 0.25 * labels, 0.2), 0, 1), 3)
    predicted = _predictions(rng, numpy.where(score >= numpy.median(score), "yes", "no"))
    binary = [("binary", numpy.ones(len(truth), bool)), ("positive absent", truth == "no")]
    cases = [
        _case(name, truth[rows], predicted[rows], {"yes": score[rows]}, ("no", "yes"), "yes") for name, rows in binary
    ]
    kind = rng.choice(len(KINDS), size=len(truth), p=(0.05, 0.1, 0.25, 0.6))
    raw = rng.random((len(truth), len(KINDS))) + 0.6 * numpy.eye(len(KINDS))[kind]
    shares = numpy.round(raw / raw.sum(axis=1, keepdims=True), 3)
    names = numpy.array(KINDS)
    best = _predictions(rng, names[shares.argmax(axis=1)])
    for name, rows in (("four labels", kind >= 0), ("one label absent", kind != 1), ("one label alone", kind == 0)):
        columns = {label: shares[rows, j] for j, label in enumerate(KINDS)}
        cases.append(_case(name, names[kind[rows]], best[rows], columns, KINDS))
    return cases


def _leaks(splits: Sequence[Any], cohort: Any) -> int:  # noqa: ANN401 - #645's Split and Cohort
    from senselab.utils.evaluation.protocol import ProtocolViolation
    from senselab.utils.evaluation.splits import check_split

    try:
        check_split(splits, cohort.subjects, labels=cohort.labels, protocol="unseen_subject")
    except ProtocolViolation as refused:
        found = re.match(r"(\d+) subjects appear in more than one partition", str(refused))
        assert found is not None, refused
        return int(found[1])
    return 0


def _splits(cohort: Any, fixtures: ModuleType) -> list[dict[str, Any]]:  # noqa: ANN401 - #645's Cohort
    from senselab.utils.evaluation.splits import Split, grouped_splits

    grouped, _ = grouped_splits(
        cohort.labels,
        cohort.subjects,
        protocol="unseen_subject",
        scheme="stratified_group_kfold",
        seed=SEED,
        n_splits=FOLDS,
        val_inner_splits=FOLDS,
    )
    by_clip = fixtures.clip_level_holdout(cohort.labels, cohort.subjects, cohort.timepoints, SEED)
    leaking = [Split(name="clips", partitions=by_clip)]
    return [
        {
            "name": name,
            "leaking": _leaks(splits, cohort),
            "folds": [_letters(s.partitions, len(cohort.labels)) for s in splits],
        }
        for name, splits in (("grouped", grouped), ("clips", leaking))
    ]


def _letters(parts: Mapping[str, numpy.ndarray], rows: int) -> str:
    letters = numpy.full(rows, "-")
    for name, indices in parts.items():
        letters[indices] = LETTERS[name]
    return "".join(letters)


def main() -> None:
    """Write the goldens to the path the command line names."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("checkout", type=Path)
    args = parser.parse_args()
    fixtures = _fixtures(args.checkout)
    cohort = fixtures.make_cohort()
    golden = {
        "source": "senselab #645 at 3efb00c04",
        "versions": {name: importlib.import_module(name).__version__ for name in PACKAGES},
        "reports": _reports(cohort),
        "splits": _splits(cohort, fixtures),
        "cohort": {"subject": _text(cohort.subjects), "label": _text(cohort.labels)},
    }
    args.out.write_text(json.dumps(golden, indent=4) + "\n")


if __name__ == "__main__":
    main()
