"""`labels.membership`: the top labels of each window of scores, a host task that never reruns the model."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp
from pydantic import ValidationError
from senselab._api.call import ApiError
from senselab._api.declarations import ClassifyParams, MembershipParams
from senselab.audio.tasks.classify import (
    transformers_backend,  # noqa: F401 - declares the classify backends
    yamnet_backend,  # noqa: F401 - as above
)
from senselab.labels.tasks import membership
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Events, Intervals, TextSpans
from senselab_core.kernel.signals import PlainText
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.audio_io import READER
from senselab_core.runtime.keys import Call, Placement, call_identity_of
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.consolidation import load_inventory
from senselab_core.testing.contracts import contract_cases
from senselab_worker.faults import ContentFault

import senselab as sl

LOCK_RECORDS = packaged_lock_records("senselab")
MEMBERS = Path(__file__).resolve().parents[1] / "consolidation" / "members.yaml"
NAMES = ("speech", "music", "noise", "silence")
CLOCK = "clock:a"
SLOW = settings(max_examples=60)


def _scores(values: Any, names: tuple[str, ...] = NAMES, units: tuple[str, ...] | None = None) -> Intervals:  # noqa: ANN401
    matrix = numpy.asarray(values, dtype=numpy.float64).reshape(-1, len(names))
    rows = len(matrix)
    return Intervals(
        start_ns=numpy.arange(rows, dtype=numpy.int64) * 500,
        end_ns=numpy.arange(rows, dtype=numpy.int64) * 500 + 1000,
        label=numpy.arange(rows, dtype=numpy.int64),
        clock_id=CLOCK,
        time_step_ns=500,
        value_names=names,
        value_units=("1",) * len(names) if units is None else units,
        values=matrix,
    )


def _top(scores: Intervals, **params: Any) -> Intervals:  # noqa: ANN401
    wired = wire_form(scores, READER)
    [result] = membership.handle(None, [{"id": "a", "inputs": {"scores": wired}}], {**params, "backend_params": {}})
    if "error" in result:
        raise result["error"]
    out = from_wire_form(result["outputs"]["labels"])
    assert isinstance(out, Intervals)
    return out


TEXT = PlainText(content="a fine day, then rain")


def _text_spans(*rows: tuple[int, int, str, float]) -> TextSpans:
    """Return `TextSpans` over `TEXT` from `(start, end, label, score)` rows."""
    start, end, label, score = zip(*rows, strict=True) if rows else ((), (), (), ())
    return TextSpans.over(
        TEXT,
        start=numpy.array(start, dtype=numpy.int64),
        end=numpy.array(end, dtype=numpy.int64),
        label=numpy.array(label, dtype=str),
        score=numpy.array(score, dtype=numpy.float64),
    )


def _top_text(scores: TextSpans, **params: Any) -> TextSpans:  # noqa: ANN401
    wired = wire_form(scores)
    [result] = membership.handle(None, [{"id": "a", "inputs": {"scores": wired}}], {**params, "backend_params": {}})
    if "error" in result:
        raise result["error"]
    out = from_wire_form(result["outputs"]["labels"])
    assert isinstance(out, TextSpans)
    assert (out.text, out.length) == (scores.text, scores.length)
    return out


@pytest.mark.logic
def test_each_text_span_keeps_its_top_labels_with_ties_in_row_order() -> None:
    """Spans come out in their first order, each best first, however their rows are ordered."""
    spans = _text_spans(
        (5, 21, "negative", 0.3),
        (0, 21, "negative", 0.1),
        (5, 21, "neutral", 0.3),
        (0, 21, "neutral", 0.2),
        (5, 21, "positive", 0.4),
        (0, 21, "positive", 0.7),
    )
    top = _top_text(spans)
    assert (top.start.tolist(), top.end.tolist()) == ([5, 0], [21, 21])
    assert top.label.tolist() == ["positive", "positive"]
    assert top.score is not None and top.score.tolist() == [0.4, 0.7]
    every = _top_text(spans, top_k=9)
    assert every.label.tolist() == ["positive", "negative", "neutral", "positive", "neutral", "negative"]
    assert _top_text(spans, top_k=2).label.tolist() == ["positive", "negative", "positive", "neutral"]


@pytest.mark.logic
def test_text_with_no_scores_to_rank() -> None:
    """A blank text has no rows and no labels; unscored spans and a label twice in a span are content faults."""
    assert len(_top_text(_text_spans()).label) == 0
    unscored = TextSpans.over(TEXT, start=[0], end=[5], label=numpy.array(["name"]))
    twice = _text_spans((0, 21, "positive", 0.7), (0, 21, "positive", 0.2))
    for bad in (unscored, twice):
        with pytest.raises(ContentFault):
            _top_text(bad)


@pytest.mark.logic
def test_labels_without_scores_to_rank_are_refused_before_the_run() -> None:
    """A pipeline cannot wire `Events` into `scores`, a call with them is refused, and `describe` names both types."""

    def of_events(found: Events) -> Any:  # noqa: ANN401 - a pipeline's return
        return {"labels": sl.labels.membership(scores=found).labels}  # type: ignore[arg-type]

    with pytest.raises(Exception, match="Events") as refused:
        sl.pipeline(of_events).write()
    print(type(refused.value).__name__, refused.value)
    events = Events(time_ns=numpy.array([0]), label=numpy.array(["a"]), value=None, clock_id=CLOCK, time_step_ns=1)
    with pytest.raises(ApiError, match="takes LabelScores|LabelScores, got Events"):
        sl.labels.membership(events)  # type: ignore[arg-type]
    port = sl.describe("labels.membership")["inputs"]["properties"]["scores"]
    assert [ref["$ref"].rsplit("/", 1)[1] for ref in port["anyOf"]] == ["Intervals", "TextSpans"]


@pytest.mark.logic
def test_a_pipeline_gives_labels_of_the_type_of_its_scores() -> None:
    """The output port takes the type wired into `scores`."""
    from senselab_core.kernel.graph import typed_outputs

    def top_text(scores: TextSpans) -> Any:  # noqa: ANN401 - a pipeline's return
        return {"labels": sl.labels.membership(scores=scores).labels}

    written = sl.pipeline(top_text).write()
    assert typed_outputs(written.graph, REGISTRY) == ({"labels": "TextSpans"}, [])


@pytest.mark.logic
def test_the_top_label_of_each_window_with_its_score_and_span() -> None:
    """By default each window keeps its highest-scoring label, in its own span, the score as the one value."""
    out = _top(_scores([[0.1, 0.7, 0.1, 0.1], [0.5, 0.2, 0.2, 0.1], [0.0, 0.0, 0.0, 1.0]]))
    assert out.label.tolist() == ["music", "speech", "silence"]
    assert out.start_ns.tolist() == [0, 500, 1000] and out.end_ns.tolist() == [1000, 1500, 2000]
    assert out.value_names == ("score",) and out.value_units == ("1",) and out.clock_id == CLOCK
    assert out.time_step_ns == 500 and out.values is not None and out.values[:, 0].tolist() == [0.7, 0.5, 1.0]


@pytest.mark.logic
def test_top_k_keeps_k_labels_per_window_in_rank_order_and_all_when_k_exceeds_the_labels() -> None:
    """Three labels per window, best first; more than the labels keeps them all; ties keep the earlier column."""
    scores = _scores([[0.2, 0.2, 0.5, 0.1], [0.3, 0.3, 0.3, 0.1]])
    out = _top(scores, top_k=3)
    assert out.label.tolist() == ["noise", "speech", "music", "speech", "music", "noise"]
    assert out.start_ns.tolist() == [0, 0, 0, 500, 500, 500] and out.end_ns.tolist() == [1000] * 3 + [1500] * 3
    assert out.values is not None and out.values[:, 0].tolist() == [0.5, 0.2, 0.2, 0.3, 0.3, 0.3]
    assert len(_top(scores, top_k=9).label) == 8


@pytest.mark.logic
def test_a_score_set_with_no_window_has_no_labels() -> None:
    """Zero windows give zero labels, still a valid `Intervals`."""
    out = _top(_scores(numpy.empty((0, 4))))
    assert len(out.label) == 0 and out.values is not None and out.values.shape == (0, 1)


@pytest.mark.logic
def test_scores_without_values_or_in_mixed_units_are_content_faults() -> None:
    """A ranking needs values, and columns that cannot be compared are refused rather than ranked."""
    bare = Intervals(
        start_ns=numpy.array([0], dtype=numpy.int64),
        end_ns=numpy.array([1], dtype=numpy.int64),
        label=numpy.array([0], dtype=numpy.int64),
        clock_id=CLOCK,
        time_step_ns=1,
    )
    with pytest.raises(ContentFault, match="values"):
        _top(bare)
    with pytest.raises(ContentFault, match="units"):
        _top(_scores([[1, 2, 3, 4]], units=("1", "1", "dB", "1")))


@pytest.mark.logic
def test_top_k_is_at_least_one_and_defaults_to_one() -> None:
    """The only param is `top_k`, positive; a floor is not a param."""
    assert MembershipParams().top_k == 1 and list(MembershipParams.model_fields) == ["top_k"]
    for bad in (0, -1):
        with pytest.raises(ValidationError):
            MembershipParams(top_k=bad)
    with pytest.raises(ValidationError, match="floor"):
        MembershipParams(floor=0.1)  # type: ignore[call-arg]


@pytest.mark.logic
@SLOW
@given(
    matrix=hnp.arrays(
        numpy.float64,
        st.tuples(st.integers(0, 8), st.integers(1, 6)),
        elements=st.floats(0, 1, allow_nan=False),
    ),
    k=st.integers(1, 8),
)
def test_every_window_keeps_its_k_largest_scores_best_first(matrix: numpy.ndarray, k: int) -> None:
    """Each window yields `min(k, labels)` rows whose scores are its largest, descending, each a distinct column."""
    names = tuple(f"c{i}" for i in range(matrix.shape[1]))
    out = _top(_scores(matrix, names), top_k=k)
    keep = min(k, matrix.shape[1])
    assert len(out.label) == keep * len(matrix) and out.values is not None
    for row, window in enumerate(matrix):
        got = out.values[row * keep : (row + 1) * keep, 0]
        assert got.tolist() == sorted(window.tolist(), reverse=True)[:keep]
        labels = out.label[row * keep : (row + 1) * keep].tolist()
        assert len(set(labels)) == keep and [window[names.index(label)] for label in labels] == got.tolist()


@pytest.mark.contract
def test_membership_change_does_not_rekey_classify() -> None:
    """Membership is a host task with no model; `top_k` is no param of classify, so only its own key changes."""
    assert "top_k" not in ClassifyParams.model_fields
    (backend,) = REGISTRY.backends("labels.membership")
    assert backend.env.kind == "host" and backend.models == () and backend.batch_invariant
    classify = next(b for b in REGISTRY.backends("audio.classify") if b.name == "transformers")
    audio = {"audio": "content:" + "a" * 64}
    placement = Placement(
        backend=classify, backend_params=classify.params(), device="cpu", batch_formation=None, chunk_grid=None
    )
    classify_key = call_identity_of(
        Call(task=REGISTRY.spec("audio.classify"), params=ClassifyParams(), inputs=audio),
        placement,
    )
    scores = {"scores": "content:" + "b" * 64}
    task = REGISTRY.spec("labels.membership")
    own = Placement(
        backend=backend, backend_params=backend.params(), device="cpu", batch_formation=None, chunk_grid=None
    )
    one, three = (
        call_identity_of(Call(task=task, params=MembershipParams(top_k=k), inputs=scores), own) for k in (1, 3)
    )
    assert one.digest() != three.digest() and one.model is None
    again = call_identity_of(
        Call(task=REGISTRY.spec("audio.classify"), params=ClassifyParams(), inputs=audio),
        replace(placement),
    )
    assert again.digest() == classify_key.digest()


@pytest.mark.logic
def test_defaults_declared_per_member() -> None:
    """The kept members are `top_label` (k = 1) and `level_probe_top_k_labels`; the task's default is the 1.x one."""
    members = {m.name: m for g in load_inventory(MEMBERS).groups for m in g.members}
    assert (members["top_label"].task, members["level_probe_top_k_labels"].task) == ("labels.membership",) * 2
    assert members["top_label"].status == members["level_probe_top_k_labels"].status == "ported"
    given = {k: v for k, v in members["top_label"].params.items() if k != "floor"}
    assert MembershipParams.model_validate(given) == MembershipParams()
    for name in ("classify_audios", "classify_audios_yamnet", "classify_emotions"):
        assert members[name].task == "audio.classify" and members[name].status == "ported"
    routes = ("classify_emotions_speechbrain", "classify_emotions_custom_head", "classify_emotions_regression")
    for name in routes:
        assert (members[name].task, members[name].status, members[name].owner) == ("audio.classify", "open", "Phase 5")
        assert members[name].source == members["classify_emotions"].source
    assert members["classify_emotions"].model == "superb/wav2vec2-base-superb-er"
    assert members["classify_audios"].former_defaults == {"win_length": "None", "hop_length": "None", "top_k": "None"}
    assert (ClassifyParams().win_length_s, ClassifyParams().hop_length_s) == (None, None)


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("labels.membership::", "labels.membership/numpy::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()
