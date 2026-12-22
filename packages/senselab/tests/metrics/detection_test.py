"""`metrics.interval_detection` and `metrics.event_detection`: known answers, tolerance in frames, pooling, refusals."""

import importlib.util
import os
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from senselab.metrics.tasks import event_detection, interval_detection
from senselab.metrics.tasks._detection import EMPTY_VALUE, SETTINGS
from senselab.metrics.tasks.event_detection import EventDetectionParams
from senselab.metrics.tasks.interval_detection import IntervalDetectionParams
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Events, Intervals, Metric
from senselab_core.kernel.wire import from_wire_form
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.consolidation import load_inventory
from senselab_core.testing.contracts import contract_cases
from senselab_worker.digest import file_digest
from senselab_worker.faults import ContentFault

LOCK_RECORDS = packaged_lock_records("senselab")
MEMBERS = Path(__file__).resolve().parents[1] / "consolidation" / "members.yaml"
CLOCK = "clock"
STEP_NS = 10_000_000
S = 1_000_000_000
"""Nanoseconds in a second: the unit the tests write times in."""


def _run(module: Any, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:  # noqa: ANN401
    [result] = module.handle(module.load({}), [{"id": "a", "inputs": inputs}], params)
    return result  # type: ignore[no-any-return]


def _score(module: Any, inputs: dict[str, Any], params: dict[str, Any]) -> Metric:  # noqa: ANN401
    result = _run(module, inputs, params)
    assert "outputs" in result, result
    metric = from_wire_form(result["outputs"]["metric"])
    assert isinstance(metric, Metric)
    return metric


def _fault(module: Any, inputs: dict[str, Any], params: dict[str, Any]) -> Exception:  # noqa: ANN401
    return _run(module, inputs, params)["error"]  # type: ignore[no-any-return]


def intervals(*rows: tuple[Any, ...], clock: str = CLOCK, step: int = STEP_NS) -> Intervals:
    """Return intervals from rows `(label, start_s, end_s)` or `(label, start_s, end_s, score)`."""
    scored = any(len(r) == 4 for r in rows)
    return Intervals(
        start_ns=numpy.array([round(r[1] * S) for r in rows], dtype=numpy.int64),
        end_ns=numpy.array([round(r[2] * S) for r in rows], dtype=numpy.int64),
        label=numpy.array([r[0] for r in rows], dtype=str),
        clock_id=clock,
        time_step_ns=step,
        value_names=("score",) if scored else (),
        value_units=("probability",) if scored else (),
        values=numpy.array([[r[3]] for r in rows], dtype=numpy.float64) if scored else None,
    )


def events(*rows: tuple[str, int], clock: str = CLOCK, step: int = STEP_NS) -> Events:
    """Return events from rows `(label, time_ns)`."""
    return Events(
        time_ns=numpy.array([t for _, t in rows], dtype=numpy.int64),
        label=numpy.array([lab for lab, _ in rows], dtype=str),
        value=None,
        clock_id=clock,
        time_step_ns=step,
    )


def _parts(metric: Metric) -> tuple[float | None, float | None]:
    return metric.numerator, metric.denominator


@pytest.mark.logic
@pytest.mark.parametrize(
    ("measure", "tiou", "parts"),
    [
        ("precision", 0.5, (1.0, 1.0)),
        ("recall", 0.5, (1.0, 1.0)),
        ("f1", 0.5, (2.0, 2.0)),
        ("precision", 0.6, (0.0, 1.0)),
        ("f1", 0.6, (0.0, 2.0)),
    ],
)
def test_one_match_at_tiou_a_half(measure: str, tiou: float, parts: tuple[float, float]) -> None:
    """A hypothesis covering half of a reference has tIoU 0.5: a match at 0.5 (inclusive), none at 0.6."""
    inputs = {"reference": intervals(("a", 0, 10)), "hypothesis": intervals(("a", 0, 5))}
    metric = _score(interval_detection, inputs, {"measure": measure, "tiou": tiou})
    assert _parts(metric) == parts
    assert metric.value == pytest.approx(parts[0] / parts[1])


@pytest.mark.logic
def test_precision_recall_and_f1_have_their_own_denominators() -> None:
    """Two hypotheses, one right, against three references: precision 1/2, recall 1/3, F1 2/5."""
    inputs = {
        "reference": intervals(("a", 0, 10), ("a", 20, 30), ("a", 40, 50)),
        "hypothesis": intervals(("a", 0, 10), ("a", 60, 70)),
    }
    got = {m: _score(interval_detection, inputs, {"measure": m, "tiou": 0.5}) for m in ("precision", "recall", "f1")}
    assert [_parts(got[m]) for m in ("precision", "recall", "f1")] == [(1.0, 2.0), (1.0, 3.0), (2.0, 5.0)]


@pytest.mark.logic
def test_a_reference_is_matched_once_and_the_higher_score_takes_it() -> None:
    """Two detections contest a reference: the higher-scored takes it, which decides if the other finds a second."""
    reference = intervals(("a", 0, 10), ("a", 4, 14))
    wide, narrow = ("a", 2, 11), ("a", 0, 9)
    params = {"measure": "f1", "tiou": 0.5}
    wide_first = intervals((*wide, 0.9), (*narrow, 0.2))
    narrow_first = intervals((*wide, 0.2), (*narrow, 0.9))
    assert _parts(_score(interval_detection, {"reference": reference, "hypothesis": wide_first}, params)) == (2.0, 4.0)
    assert _parts(_score(interval_detection, {"reference": reference, "hypothesis": narrow_first}, params)) == (
        4.0,
        4.0,
    )
    file_order = intervals((*narrow, 0.2), (*wide, 0.9))
    assert _parts(_score(interval_detection, {"reference": reference, "hypothesis": file_order}, params)) == (2.0, 4.0)


@pytest.mark.logic
def test_label_scores_one_label_and_none_pools_every_label() -> None:
    """With `label` only that label's rows count on both sides; with `None` a match need not agree in label."""
    inputs = {
        "reference": intervals(("a", 0, 10), ("b", 20, 30)),
        "hypothesis": intervals(("a", 0, 10), ("a", 20, 30), ("b", 40, 50)),
    }
    one = _score(interval_detection, inputs, {"measure": "f1", "label": "a"})
    pooled = _score(interval_detection, inputs, {"measure": "f1"})
    assert (_parts(one), _parts(pooled)) == ((2.0, 3.0), (4.0, 5.0))


@pytest.mark.logic
def test_ap_of_one_late_true_positive_is_a_half() -> None:
    """A wrong detection ranked above the right one: AP is the area under the interpolated curve, 1/2."""
    inputs = {
        "reference": intervals(("a", 0, 10)),
        "hypothesis": intervals(("a", 0, 10, 0.5), ("a", 50, 60, 0.9)),
    }
    metric = _score(interval_detection, inputs, {"measure": "ap", "tiou": 0.5})
    assert metric.value == pytest.approx(0.5)
    assert (metric.numerator, metric.denominator) == (None, None)


@pytest.mark.logic
def test_ap_is_one_recording_and_does_not_pool() -> None:
    """Two recordings, one detection right and one wrong: AP 1.0 and 0.0, each from its own recording alone."""
    right = {"reference": intervals(("a", 0, 10)), "hypothesis": intervals(("a", 0, 10, 0.2))}
    wrong = {"reference": intervals(("a", 0, 10)), "hypothesis": intervals(("a", 50, 60, 0.9))}
    metrics = [_score(interval_detection, i, {"measure": "ap", "tiou": 0.5}) for i in (right, wrong)]
    assert [m.value for m in metrics] == [1.0, 0.0]
    assert [(m.numerator, m.denominator) for m in metrics] == [(None, None)] * 2


@pytest.mark.logic
def test_ap_takes_the_precision_envelope() -> None:
    """A miss ranked first then two hits: precision 0, 1/2, 2/3 at recalls 0, 1/2, 1, so AP is 2/3 by the envelope."""
    inputs = {
        "reference": intervals(("a", 0, 10), ("a", 20, 30)),
        "hypothesis": intervals(("a", 20, 30, 0.7), ("a", 50, 60, 0.9), ("a", 0, 10, 0.8)),
    }
    assert _score(interval_detection, inputs, {"measure": "ap", "tiou": 0.5}).value == pytest.approx(2 / 3)


@pytest.mark.logic
def test_ap_without_a_tiou_averages_the_packaged_thresholds() -> None:
    """TIoU 0.4 is a hit at 0.3 and 0.4 and a miss at 0.5, 0.6 and 0.7: AP 1 at two of the five thresholds."""
    assert SETTINGS["tiou_thresholds"] == [0.3, 0.4, 0.5, 0.6, 0.7]
    inputs = {"reference": intervals(("a", 0, 10)), "hypothesis": intervals(("a", 0, 4, 1.0))}
    assert _score(interval_detection, inputs, {"measure": "ap"}).value == pytest.approx(2 / 5)
    assert _score(interval_detection, inputs, {"measure": "ap", "tiou": 0.4}).value == pytest.approx(1.0)


@pytest.mark.logic
def test_ap_of_a_label_ignores_the_others() -> None:
    """AP of label `a` is not moved by a hypothesis of label `b` that is ranked above it."""
    inputs = {
        "reference": intervals(("a", 0, 10), ("b", 20, 30)),
        "hypothesis": intervals(("b", 40, 50, 0.99), ("a", 0, 10, 0.5)),
    }
    assert _score(interval_detection, inputs, {"measure": "ap", "label": "a", "tiou": 0.5}).value == 1.0
    assert _score(interval_detection, inputs, {"measure": "ap", "tiou": 0.5}).value == pytest.approx(0.25)


@pytest.mark.logic
def test_ap_refused_without_a_score() -> None:
    """`ap` ranks hypotheses by a `score` value column; one without it is refused, not ranked in file order."""
    inputs = {"reference": intervals(("a", 0, 10)), "hypothesis": intervals(("a", 0, 10))}
    error = _fault(interval_detection, inputs, {"measure": "ap"})
    assert isinstance(error, ContentFault) and "score" in str(error)


@pytest.mark.logic
def test_a_missing_score_is_refused() -> None:
    """A NaN score has no rank."""
    hypothesis = intervals(("a", 0, 10, 0.5), ("a", 20, 30, 0.5))
    hypothesis = Intervals(**{**dict(hypothesis), "values": numpy.array([[0.5], [numpy.nan]])})
    inputs = {"reference": intervals(("a", 0, 10)), "hypothesis": hypothesis}
    assert isinstance(_fault(interval_detection, inputs, {"measure": "ap"}), ContentFault)
    assert isinstance(_fault(interval_detection, inputs, {"measure": "f1"}), ContentFault)


@pytest.mark.logic
def test_a_ratio_with_nothing_on_either_side_is_empty_not_a_fault() -> None:
    """No references and no hypotheses is a correct result that adds nothing to a pooled ratio."""
    metric = _score(interval_detection, {"reference": intervals(), "hypothesis": intervals()}, {"measure": "f1"})
    assert (metric.value, _parts(metric), metric.empty_value, metric.items) == (1.0, (0.0, 0.0), 1.0, 1)


@pytest.mark.logic
def test_ap_of_a_reference_with_nothing_to_find_is_a_content_fault() -> None:
    """AP is undefined without a reference interval of the scored label."""
    inputs = {"reference": intervals(("b", 0, 10)), "hypothesis": intervals(("a", 0, 10, 1.0))}
    assert isinstance(_fault(interval_detection, inputs, {"measure": "ap", "label": "a"}), ContentFault)


@pytest.mark.logic
def test_inputs_must_share_a_clock() -> None:
    """Intervals on different clocks have no overlap to measure."""
    inputs = {"reference": intervals(("a", 0, 10)), "hypothesis": intervals(("a", 0, 10), clock="other")}
    assert isinstance(_fault(interval_detection, inputs, {"measure": "f1"}), ContentFault)
    events_in = {"reference": events(("a", 0)), "hypothesis": events(("a", 0), clock="other")}
    assert isinstance(_fault(event_detection, events_in, {"measure": "f1"}), ContentFault)


@pytest.mark.logic
@pytest.mark.parametrize(
    ("offset_ns", "matched"), [(0, True), (2 * STEP_NS, True), (2 * STEP_NS + 1, False), (-2 * STEP_NS, True)]
)
def test_a_point_event_is_matched_inside_the_tolerance(offset_ns: int, matched: bool) -> None:
    """A hypothesis event within `tolerance_frames` steps of the reference's is a hit, inclusive of the bound."""
    inputs = {"reference": events(("a", 5 * S)), "hypothesis": events(("a", 5 * S + offset_ns))}
    metric = _score(event_detection, inputs, {"measure": "recall", "tolerance_frames": 2})
    assert _parts(metric) == (1.0 if matched else 0.0, 1.0)


@pytest.mark.logic
def test_tolerance_is_in_frames_of_the_reference_step() -> None:
    """The same 25 ms slip is a hit with a 10 ms step and 3 frames, a miss with 2, and a hit at 20 ms and 2 frames."""
    hyp = events(("a", 5 * S + 25_000_000), step=1)
    miss = {"reference": events(("a", 5 * S), step=10_000_000), "hypothesis": hyp}
    assert _parts(_score(event_detection, miss, {"measure": "recall", "tolerance_frames": 3}))[0] == 1.0
    assert _parts(_score(event_detection, miss, {"measure": "recall", "tolerance_frames": 2}))[0] == 0.0
    coarse = {"reference": events(("a", 5 * S), step=20_000_000), "hypothesis": hyp}
    assert _parts(_score(event_detection, coarse, {"measure": "recall", "tolerance_frames": 2}))[0] == 1.0


@pytest.mark.logic
def test_events_pair_one_to_one_closest_first() -> None:
    """The exact pair is taken before the nearer-in-order one, which leaves the other reference to a farther hit."""
    reference = events(("a", 3 * STEP_NS), ("a", 0))
    hypothesis = events(("a", 2 * STEP_NS), ("a", 3 * STEP_NS))
    params = {"measure": "f1", "tolerance_frames": 2}
    assert _parts(_score(event_detection, {"reference": reference, "hypothesis": hypothesis}, params)) == (4.0, 4.0)


@pytest.mark.logic
def test_a_reference_event_is_matched_once() -> None:
    """Two detections near one reference make one true positive and one false positive."""
    inputs = {"reference": events(("a", 0)), "hypothesis": events(("a", 0), ("a", STEP_NS))}
    assert _parts(_score(event_detection, inputs, {"measure": "precision", "tolerance_frames": 2})) == (1.0, 2.0)


@pytest.mark.logic
def test_event_label_scores_one_label_and_none_pools() -> None:
    """A hypothesis of another label matches only when labels are pooled."""
    inputs = {"reference": events(("a", 0), ("b", 5 * S)), "hypothesis": events(("b", 0), ("b", 5 * S))}
    pooled = _score(event_detection, inputs, {"measure": "f1", "tolerance_frames": 0})
    only_b = _score(event_detection, inputs, {"measure": "f1", "tolerance_frames": 0, "label": "b"})
    assert (_parts(pooled), _parts(only_b)) == ((4.0, 4.0), (2.0, 3.0))


@pytest.mark.logic
def test_pooled_over_items_by_parts() -> None:
    """The ratio of the summed parts of two recordings is the score of their pooled events, not the mean of ratios."""
    first = {"reference": intervals(("a", 0, 10)), "hypothesis": intervals(("a", 0, 10))}
    second = {
        "reference": intervals(("a", 0, 10), ("a", 20, 30), ("a", 40, 50)),
        "hypothesis": intervals(("a", 60, 70)),
    }
    one, two = (_score(interval_detection, i, {"measure": "f1", "tiou": 0.5}) for i in (first, second))
    pooled = (one.numerator + two.numerator) / (one.denominator + two.denominator)  # type: ignore[operator]
    assert pooled == pytest.approx(2 / 6)
    assert pooled != pytest.approx((one.value + two.value) / 2)
    ev_a = {"reference": events(("a", 0)), "hypothesis": events(("a", 0))}
    ev_b = {"reference": events(("a", 0), ("a", S)), "hypothesis": events(("a", 5 * S))}
    ea, eb = (_score(event_detection, i, {"measure": "f1", "tolerance_frames": 0}) for i in (ev_a, ev_b))
    assert (ea.numerator + eb.numerator, ea.denominator + eb.denominator) == (2.0, 5.0)  # type: ignore[operator]


@pytest.mark.logic
def test_metrics_name_their_measure() -> None:
    """The metric names its task and measure, so pooled results never mix measures."""
    inputs = {"reference": intervals(("a", 0, 10)), "hypothesis": intervals(("a", 0, 10, 0.5))}
    assert _score(interval_detection, inputs, {"measure": "recall"}).name == "interval_detection_recall"
    assert _score(interval_detection, inputs, {"measure": "ap"}).name == "interval_detection_ap"
    ev = {"reference": events(("a", 0)), "hypothesis": events(("a", 0))}
    assert (
        _score(event_detection, ev, {"measure": "precision", "tolerance_frames": 0}).name == "event_detection_precision"
    )


@pytest.mark.logic
def test_params_refuse_what_cannot_be_scored() -> None:
    """An unknown measure, a tIoU outside (0, 1], a negative tolerance and an unknown key are refused."""
    for bad in (
        {"measure": "auc"},
        {"measure": "f1", "tiou": 0.0},
        {"measure": "f1", "tiou": 1.5},
        {"measure": "f1", "x": 1},
    ):
        with pytest.raises(ValidationError):
            IntervalDetectionParams.model_validate(bad)
    for bad in (
        {"measure": "ap"},
        {"measure": "f1", "tolerance_frames": -1},
        {"measure": "f1", "tolerance_frames": 1.5},
    ):
        with pytest.raises(ValidationError):
            EventDetectionParams.model_validate(bad)


@pytest.mark.logic
def test_defaults_declared_per_member() -> None:
    """Each 1.x member is one measure of these tasks; the thresholds and defaults they share are the packaged ones."""
    members = {m.name: m for g in load_inventory(MEMBERS).groups for m in g.members}
    wanted = {
        "seg_prf": ("metrics.interval_detection", "f1"),
        "event_prf": ("metrics.event_detection", "f1"),
    }
    for name, (task, measure) in wanted.items():
        assert (members[name].task, members[name].status, members[name].params["measure"]) == (task, "ported", measure)
        assert members[name].owner == "29g"
    assert (members["tiou"].task, members["tiou"].status, members["tiou"].owner) == (
        "metrics.interval_detection",
        "ported",
        "29g",
    )
    for name in ("map_tal", "binary_map"):
        assert (members[name].task, members[name].status, members[name].owner) == (
            "metrics.interval_detection",
            "open",
            "Phase 5",
        )
    assert members["map_tal"].former_defaults["thresholds"] == "TIOUS"
    assert members["seg_prf"].former_defaults["by_label"] == "True"
    assert members["event_prf"].former_defaults["by_label"] == "False"
    assert IntervalDetectionParams(measure="ap").tiou is None and IntervalDetectionParams(measure="ap").label is None
    assert EventDetectionParams(measure="f1").tolerance_frames == SETTINGS["event_tolerance_frames"]
    assert IntervalDetectionParams.model_fields["measure"].is_required()


@pytest.mark.logic
@settings(max_examples=60, deadline=None)
@given(
    rows=st.lists(st.tuples(st.integers(0, 40), st.integers(1, 20), st.sampled_from("ab")), max_size=8),
    guesses=st.lists(st.tuples(st.integers(0, 40), st.integers(1, 20), st.sampled_from("ab")), max_size=8),
    tiou=st.sampled_from([0.3, 0.5, 0.7]),
)
def test_counts_obey_the_matching_invariants(
    rows: list[tuple[int, int, str]], guesses: list[tuple[int, int, str]], tiou: float
) -> None:
    """True positives never exceed either side, and F1's parts are the other two measures' parts added."""
    ref = intervals(*[(lab, s, s + d) for s, d, lab in rows])
    hyp = intervals(*[(lab, s, s + d) for s, d, lab in guesses])
    got = {
        m: _score(interval_detection, {"reference": ref, "hypothesis": hyp}, {"measure": m, "tiou": tiou})
        for m in ("precision", "recall", "f1")
    }
    tp = got["precision"].numerator
    assert tp == got["recall"].numerator and got["f1"].numerator == 2 * tp  # type: ignore[operator]
    assert tp <= min(len(rows), len(guesses))  # type: ignore[operator]
    assert got["f1"].denominator == got["precision"].denominator + got["recall"].denominator  # type: ignore[operator]


ONE_X_METRICS = "DETECTION_1X_METRICS"
"""The variable naming `metrics.py` of the pinned 1.x checkout (#636): the 1.x module the parity tests run."""
PARITY_CASES = 300
"""How many random recordings each parity test compares."""
GRID_S = 0.125  # invariant: 1/8 s is a binary fraction, so a time in 1.x seconds and in 2.x ns is the same number
LABELS = "ab"


def _one_x() -> ModuleType:
    """Return 1.x's `metrics.py`, after checking that it is the file the inventory pins for `seg_prf`."""
    path = os.environ.get(ONE_X_METRICS)
    if not path:
        pytest.skip(f"{ONE_X_METRICS} names no 1.x metrics.py; the ORCD parity step sets it")
    pinned = {m.name: m for g in load_inventory(MEMBERS).groups for m in g.members}["seg_prf"].sha256
    assert file_digest("file@1", Path(path)) == pinned, "the 1.x file is not the one the inventory pins"
    spec = importlib.util.spec_from_file_location("detection_1x", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _random_rows(rng: numpy.random.Generator, scored: bool) -> list[tuple[Any, ...]]:
    """Return up to six `(label, start_s, end_s[, score])` rows on the 1/8 s grid."""
    rows = []
    for _ in range(int(rng.integers(0, 7))):
        start = int(rng.integers(0, 40)) * GRID_S
        row = (str(rng.choice(list(LABELS))), start, start + int(rng.integers(1, 17)) * GRID_S)
        rows.append((*row, int(rng.integers(0, 21)) / 20) if scored else row)
    return rows


def _one_x_rows(rows: list[tuple[Any, ...]]) -> list[dict[str, Any]]:
    return [
        {"video": "v", "label": r[0], "start_s": r[1], "end_s": r[2], **({"score": r[3]} if len(r) == 4 else {})}
        for r in rows
    ]


def _one_x_points(rows: list[tuple[Any, ...]]) -> list[dict[str, Any]]:
    return [{"video": "v", "label": r[0], "start_s": r[1], "end_s": r[1]} for r in rows]


@pytest.mark.usecase
@pytest.mark.parametrize("tiou", [0.3, 0.5, 0.7])
def test_member_seg_prf_parity(tiou: float) -> None:
    """Precision, recall and F1 match 1.x `seg_prf` on random recordings, pooled and by label, with tied scores."""
    one_x, rng = _one_x(), numpy.random.default_rng(1)
    for _ in range(PARITY_CASES):
        reference, detected = _random_rows(rng, False), _random_rows(rng, True)
        inputs = {"reference": intervals(*reference), "hypothesis": intervals(*detected)}
        pooled = one_x.seg_prf(_one_x_rows(detected), _one_x_rows(reference), tiou, by_label=False)
        got = {
            m: _score(interval_detection, inputs, {"measure": m, "tiou": tiou}) for m in ("precision", "recall", "f1")
        }
        assert got["precision"].numerator == pooled["tp"], (reference, detected)
        assert got["precision"].denominator == pooled["tp"] + pooled["fp"]
        assert got["recall"].denominator == pooled["tp"] + pooled["fn"]
        for measure, metric in got.items():
            if metric.denominator:
                assert metric.value == pytest.approx(pooled[measure], abs=1e-12), (measure, reference, detected)
            else:
                assert (metric.value, pooled[measure]) == (EMPTY_VALUE, 0.0), (measure, reference, detected)
        by_label = one_x.seg_prf(_one_x_rows(detected), _one_x_rows(reference), tiou, by_label=True)
        per_label = [
            _score(interval_detection, inputs, {"measure": "precision", "tiou": tiou, "label": lab}) for lab in LABELS
        ]
        assert sum(m.numerator for m in per_label) == by_label["tp"]  # type: ignore[misc]


@pytest.mark.usecase
def test_member_tiou_parity() -> None:
    """The overlap every measure thresholds equals 1.x `tiou` on random pairs of intervals."""
    one_x, rng = _one_x(), numpy.random.default_rng(2)
    for _ in range(PARITY_CASES):
        a, b = (_random_rows(rng, False) or [("a", 0.0, GRID_S)] for _ in range(2))
        (_, a_start, a_end), (_, b_start, b_end) = a[0], b[0]
        ref_start, ref_end = (numpy.array([round(x * S)], dtype=numpy.int64) for x in (b_start, b_end))
        got = interval_detection._tiou(ref_start, ref_end, round(a_start * S), round(a_end * S))[0]
        assert got == pytest.approx(one_x.tiou((a_start, a_end), (b_start, b_end)), abs=1e-15)


@pytest.mark.usecase
def test_per_recording_ap_parity() -> None:
    """`ap` of one recording is 1.x `map_tal` per label and `binary_map` pooled over a dataset of that one recording."""
    one_x, rng = _one_x(), numpy.random.default_rng(3)
    assert tuple(SETTINGS["tiou_thresholds"]) == one_x.TIOUS
    for _ in range(PARITY_CASES):
        reference, detected = _random_rows(rng, False), _random_rows(rng, True)
        inputs = {"reference": intervals(*reference), "hypothesis": intervals(*detected)}
        want = one_x.map_tal(_one_x_rows(detected), _one_x_rows(reference))
        for label, per_threshold in want["ap"].items():
            got = _score(interval_detection, inputs, {"measure": "ap", "label": label}).value
            assert got == pytest.approx(sum(per_threshold.values()) / len(per_threshold), abs=1e-12)
        if reference:
            pooled = one_x.binary_map(_one_x_rows(detected), _one_x_rows(reference))["avg_map"]
            assert _score(interval_detection, inputs, {"measure": "ap"}).value == pytest.approx(pooled, abs=1e-12)


@pytest.mark.usecase
def test_ap_of_two_recordings_is_not_1x_dataset_map() -> None:
    """1.x ranks the detections of both recordings together: `binary_map` 0.25 where each recording's AP is 1.0, 0.0."""
    one_x = _one_x()
    references = [{"video": v, "label": "a", "start_s": 0.0, "end_s": 10.0} for v in ("v1", "v2")]
    detections = [
        {"video": "v1", "label": "a", "start_s": 0.0, "end_s": 10.0, "score": 0.2},
        {"video": "v2", "label": "a", "start_s": 50.0, "end_s": 60.0, "score": 0.9},
    ]
    assert one_x.binary_map(detections, references, thresholds=(0.5,))["avg_map"] == pytest.approx(0.25)


@pytest.mark.usecase
@pytest.mark.parametrize("frames", [0, 1, 3])
def test_member_event_prf_parity(frames: int) -> None:
    """Events match 1.x `event_prf` on segments of zero length: the same pairs, in frames of the reference step."""
    one_x, rng = _one_x(), numpy.random.default_rng(4)
    step_ns = round(GRID_S * S)
    for _ in range(PARITY_CASES):
        reference, detected = _random_rows(rng, False), _random_rows(rng, False)
        ref_events = events(*[(r[0], round(r[1] * S)) for r in reference], step=step_ns)
        det_events = events(*[(r[0], round(r[1] * S)) for r in detected], step=step_ns)
        want = one_x.event_prf(_one_x_points(detected), _one_x_points(reference), frames * GRID_S, by_label=False)
        inputs = {"reference": ref_events, "hypothesis": det_events}
        precision = _score(event_detection, inputs, {"measure": "precision", "tolerance_frames": frames})
        recall = _score(event_detection, inputs, {"measure": "recall", "tolerance_frames": frames})
        assert (precision.numerator, precision.denominator) == (want["tp"], want["tp"] + want["fp"])
        assert recall.denominator == want["tp"] + want["fn"]


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(
            (
                "metrics.interval_detection::",
                "metrics.event_detection::",
                "numpy-interval-detection::",
                "numpy-event-detection::",
            )
        )
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """Each detection metric task and backend satisfies the generated contract."""
    case()
