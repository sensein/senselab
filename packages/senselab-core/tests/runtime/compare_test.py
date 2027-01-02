"""Per-type output comparison: hash, exact and `isclose` within named thresholds, with a field-level diff."""

import itertools
import json
import math
from pathlib import Path
from typing import Any

import numpy
import pytest
from senselab_core.kernel._base import thawed
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.identity import TIME_STEP_FIELD, index_free
from senselab_core.kernel.results import EmbeddingRows, Intervals, Transcript, TranscriptNode
from senselab_core.kernel.signals import ChannelInfo, IrregularGroup, Recording
from senselab_core.kernel.time import Span, TimeAnchor
from senselab_core.kernel.wire import WIRE_FORMATS, wire_form
from senselab_core.runtime.audio_io import READER
from senselab_core.runtime.compare import (
    COMPARISONS,
    FLATTEN_VERSION,
    FRAMES,
    Fields,
    NotWireForm,
    Rule,
    RunConfigFile,
    Threshold,
    Thresholds,
    UndeclaredComparison,
    UnknownThreshold,
    best_assignment,
    compare,
    compare_fields,
    flatten,
    holds_content,
    parse_comparisons,
    relabel,
    typed_values,
)
from senselab_core.testing.values import samples_of

ATOL = 0.5
NAMES = sorted({r.threshold for t in COMPARISONS.values() for _, r in t.fields if r.frames is None and r.threshold})
STEP_NS = 1_000_000  # invariant: a model grid of one millisecond, wider than every perturbation of a threshold test
THRESHOLDS = Thresholds(by_name={n: Threshold(rtol=0.0, atol=ATOL) for n in NAMES})


def _type_key(tag: str) -> str:
    return tag.split(".", 1)[0]


def _leaves(tag: str) -> Fields:
    return flatten({"out": wire_form(samples_of(WIRE_FORMATS[tag])[0], READER)})


def _owned(fields: Fields, path: str) -> tuple[str, Rule | None]:
    """Return the prefix of the innermost kernel value holding `path`, and the rule its type declares for it."""
    typed = typed_values(fields)
    owner = max((p for p in typed if path.startswith(f"{p}.")), key=len)
    return owner, COMPARISONS[typed[owner]].rule(path.removeprefix(f"{owner}."))


@pytest.mark.logic
def test_every_wire_format_declares_a_comparison() -> None:
    """Every kernel type a port may carry has a comparison, and every leaf of its samples is declared."""
    assert {_type_key(t) for t in WIRE_FORMATS} == set(COMPARISONS)
    for tag in WIRE_FORMATS:
        for sample in samples_of(WIRE_FORMATS[tag]):
            fields = flatten({"out": wire_form(sample, READER)})
            undeclared = [p for p in fields if _owned(fields, p)[1] is None]
            assert not undeclared, (tag, undeclared)


def _bound_of(rule: Rule, reference: Fields, owner: str) -> Threshold | None:
    """Return the bound `rule` judges a leaf of `reference` by: its threshold, or its frames of the value's step."""
    if rule.frames is None:
        return None if rule.threshold is None else THRESHOLDS.by_name[rule.threshold]
    held = reference[f"{owner}.{TIME_STEP_FIELD}"]
    assert isinstance(held, list) and held[0] is not None
    step = held[0]
    return Threshold(rtol=0.0, atol=rule.frames * step)


def _perturbed(leaf: list[float | None], delta: float) -> list[float | None]:
    if not leaf:
        return [1.0]
    first = leaf[0]
    return [1.0 if first is None else first + delta, *leaf[1:]]


@pytest.mark.logic
@pytest.mark.parametrize("tag", sorted(WIRE_FORMATS))
def test_each_field_compares_by_its_declared_rule(tag: str) -> None:
    """Changing one leaf of a kernel value differs at exactly that path, judged by its type's rule and threshold.

    A label a moved time leaves unmatched may differ too; a frame rule's bound is its frames of the value's step.

    A text leaf differs whatever its rule; a number within `atol` agrees under `close` and differs under `exact`;
    beyond it, both differ and the difference names the threshold and its bounds.
    """
    reference = _leaves(tag)
    columns = {p: COMPARISONS[t].match_labels for p, t in typed_values(reference).items()}
    labels = {f"{p}.{c[0]}" for p, c in columns.items() if c}
    assert compare_fields(reference, dict(reference), THRESHOLDS).agree
    for path, leaf in reference.items():
        owner, rule = _owned(reference, path)
        if path == f"{owner}.format" or index_free(path).split("[")[0] in labels:
            continue
        assert rule is not None, path
        if rule.kind == "ignored":
            assert compare_fields(reference, {**reference, path: json.dumps("changed")}, THRESHOLDS).agree, path
            continue
        if isinstance(leaf, str):
            found = compare_fields(reference, {**reference, path: json.dumps("changed")}, THRESHOLDS)
            assert [(d.path, d.rule) for d in found.differences] == [(path, rule.kind)], path
            continue
        bound = _bound_of(rule, reference, owner)
        atol = ATOL if bound is None else bound.atol
        scale = max([1.0, *(abs(x) for x in leaf if x is not None)])
        if scale < 1e6 and leaf and leaf[0] is not None:
            within = compare_fields(reference, {**reference, path: _perturbed(leaf, atol / 2)}, THRESHOLDS)
            assert within.agree is (rule.kind == "close"), path
        beyond = compare_fields(reference, {**reference, path: _perturbed(leaf, scale * 1e-3 + 2 * atol)}, THRESHOLDS)
        [difference] = [d for d in beyond.differences if index_free(d.path).split("[")[0] not in labels]
        assert (difference.path, difference.rule, difference.threshold) == (path, rule.kind, rule.threshold)
        if rule.threshold is not None:
            assert difference.bound == bound
            assert difference.detail


@pytest.mark.logic
def test_equal_hashes_agree_and_the_digest_names_the_thresholds() -> None:
    """Equal outputs agree with no difference; every comparison records the digest of the thresholds that judged it."""
    outputs = {"embedding": wire_form(samples_of(WIRE_FORMATS["embedding@1.0"])[0], READER)}
    same = compare(outputs, dict(outputs), THRESHOLDS)
    assert same.agree and same.differences == () and same.thresholds == THRESHOLDS.canonical_digest()
    vector = numpy.asarray(outputs["embedding"]["vector"]) + 10.0
    other = compare(outputs, {"embedding": {**outputs["embedding"], "vector": vector}}, THRESHOLDS)
    assert not other.agree and other.paths == ("embedding.vector",)
    assert other.thresholds == THRESHOLDS.canonical_digest()


@pytest.mark.logic
def test_a_close_threshold_is_relative_and_absolute() -> None:
    """`isclose`: a difference agrees within `atol + rtol * |expected|`, and beyond it differs."""
    expected: Fields = {"e.format": '"embedding@1.0"', "e.space": '"s"', "e.vector": [100.0, 0.0]}
    loose = Thresholds(by_name={**THRESHOLDS.by_name, "embedding": Threshold(rtol=0.01, atol=0.0)})
    assert compare_fields(expected, {**expected, "e.vector": [100.9, 0.0]}, loose).agree
    assert not compare_fields(expected, {**expected, "e.vector": [101.1, 0.0]}, loose).agree
    assert not compare_fields(expected, {**expected, "e.vector": [100.0, 1e-9]}, loose).agree


@pytest.mark.logic
def test_a_difference_carries_both_values_the_gap_and_the_bound() -> None:
    """A close difference holds both sides, the largest absolute and relative gap, and the threshold key and bound."""
    expected: Fields = {"e.format": '"embedding@1.0"', "e.space": '"s"', "e.vector": [1.0, 2.0, 0.0]}
    [small] = compare_fields(expected, {**expected, "e.vector": [1.0, 3.0, 0.0]}, THRESHOLDS).differences
    assert (small.path, small.rule, small.threshold, small.bound) == (
        "e.vector",
        "close",
        "embedding",
        THRESHOLDS.by_name["embedding"],
    )
    assert (small.expected, small.actual) == ("[1.0, 2.0, 0.0]", "[1.0, 3.0, 0.0]")
    assert small.absolute == 1.0 and small.relative == 0.5
    big: Fields = {**expected, "e.vector": [0.0, 1.0, 2.0, 3.0, 4.0]}
    [wide] = compare_fields(big, {**big, "e.vector": [0.0, 1.0, 2.0, 3.0, 7.0]}, THRESHOLDS).differences
    assert wide.expected == "5 values in [0, 4]" and wide.actual == "5 values in [0, 7]" and wide.absolute == 3.0


@pytest.mark.logic
@pytest.mark.parametrize(
    ("a", "b", "agree"),
    [
        ([math.inf, 1.0], [math.inf, 1.0], True),
        ([math.inf], [-math.inf], False),
        ([math.inf], [1.0], False),
        ([None, 1.0], [None, 1.0], True),
        ([None], [1.0], False),
        ([1.0], [1.0, 1.0], False),
    ],
)
def test_close_on_non_finite_absent_and_shape(a: list[float | None], b: list[float | None], agree: bool) -> None:  # noqa: FBT001
    """An equal infinity agrees; any other non-finite pair, a None against a number or a length change differs."""
    expected: Fields = {"e.format": '"embedding@1.0"', "e.vector": a}
    assert compare_fields(expected, {**expected, "e.vector": b}, THRESHOLDS).agree is agree


@pytest.mark.logic
def test_a_leaf_on_one_side_is_a_difference_and_an_undeclared_path_is_refused() -> None:
    """A missing or added leaf is a difference, plain leaves are exact, a differing path with no rule raises."""
    expected: Fields = {"e.format": '"embedding@1.0"', "e.vector": [1.0], "e.extra": [1.0], "plain": [1.0]}
    same: Fields = {**expected, "added": '"x"', "plain": [1.1]}
    found = compare_fields(expected, same, THRESHOLDS)
    assert {d.path: d.rule for d in found.differences} == {"added": "missing", "plain": "exact"}
    assert compare_fields(expected, dict(expected), THRESHOLDS).agree
    with pytest.raises(UndeclaredComparison, match="'embedding@1'.*'e.extra'") as raised:
        compare_fields(expected, {**expected, "e.extra": [2.0]}, THRESHOLDS)
    assert (raised.value.tag, raised.value.path) == ("embedding@1", "e.extra")


def _node(span: bool) -> Fields:
    timed = {"start_ns": 0, "end_ns": 5_000_000, "clock_id": "c"}
    node: dict[str, object] = {"text": "hi", "span": timed if span else None, "confidence": 0.5, "children": []}
    return flatten({"t": {"format": "transcript@3.0", "segments": [node], "time_step_ns": STEP_NS}})


@pytest.mark.logic
def test_an_optional_parent_agrees_when_absent_on_both_sides_and_differs_against_a_value() -> None:
    """Two untimed nodes agree; untimed against timed differs once at the parent; timed nodes compare times."""
    assert _node(False)["t.segments[0].span"] == [None]
    assert compare_fields(_node(False), _node(False), THRESHOLDS).agree
    found = compare_fields(_node(False), _node(True), THRESHOLDS)
    [difference] = found.differences
    assert (difference.path, difference.rule, difference.expected, difference.actual) == (
        "t.segments[0].span",
        "optional",
        "absent",
        "present",
    )
    [reverse] = compare_fields(_node(True), _node(False), THRESHOLDS).differences
    assert (reverse.expected, reverse.actual) == ("present", "absent")
    later: Fields = {**_node(True), "t.segments[0].span.end_ns": [9_000_000.0]}
    [moved] = compare_fields(_node(True), later, THRESHOLDS).differences
    assert (moved.path, moved.rule, moved.threshold) == ("t.segments[0].span.end_ns", "close", FRAMES)
    assert moved.bound == Threshold(rtol=0.0, atol=STEP_NS)


def _turns(labels: list[str], ends: list[int] | None = None) -> Fields:
    """The flattened wire form of an `Intervals` output on port `spans`, one 10 ns turn per label by default."""
    starts = [10 * n for n in range(len(labels))]
    ends = ends or [s + 10 for s in starts]
    spans = Intervals(
        start_ns=numpy.array(starts), end_ns=numpy.array(ends), label=numpy.array(labels), clock_id="c", time_step_ns=1
    )
    return flatten({"spans": wire_form(spans, READER)})


@pytest.mark.logic
def test_intervals_compare_under_the_best_label_map() -> None:
    """Labels are matched one to one by shared time (P2-89); a renamed speaker agrees, a merged one differs."""
    ref = _turns(["S0", "S1"], ends=[10, 15])
    assert relabel(ref, _turns(["S1", "S0"], ends=[10, 15])) == ref
    assert compare_fields(ref, _turns(["B", "A"], ends=[10, 15]), THRESHOLDS).agree
    assert compare_fields(ref, _turns(["S0", "S0"], ends=[10, 15]), THRESHOLDS).paths == ("spans.label[1]",)


@pytest.mark.logic
def test_one_label_of_2000_differing_disagrees() -> None:
    """A long label array differing at one index is a difference at that index."""
    labels = ["A"] * 1000 + ["B"] * 1000
    changed = [*labels]
    changed[1500] = "A"
    ref = _turns(labels)
    assert compare_fields(ref, _turns(changed), THRESHOLDS).paths == ("spans.label[1500]",)
    assert compare_fields(ref, _turns(labels), THRESHOLDS).agree


@pytest.mark.logic
def test_best_assignment_is_optimal() -> None:
    """The assignment of largest total weight, against every permutation of a rectangular matrix."""
    rng = numpy.random.default_rng(0)
    for n, m in ((1, 1), (3, 3), (2, 4), (4, 2), (5, 5)):
        weights = rng.integers(0, 10, size=(n, m)).astype(float).tolist()
        pairs = best_assignment(weights)
        assert len(pairs) == min(n, m) and len({r for r, _ in pairs}) == len({c for _, c in pairs}) == min(n, m)
        best = max(
            sum(weights[r][c] for r, c in zip(rows, cols, strict=False))
            for rows in itertools.permutations(range(n), min(n, m))
            for cols in itertools.permutations(range(m), min(n, m))
        )
        assert sum(weights[r][c] for r, c in pairs) == best
    assert best_assignment([]) == []


@pytest.mark.logic
def test_flatten2_leaves() -> None:
    """Numbers, None and NaN as float lists (absent as None); a string array element by element, like a list."""
    assert FLATTEN_VERSION == "flatten@2"
    assert flatten({"span": None, "x": float("nan"), "v": [1, None]}) == {"span": [None], "v": [1.0, None], "x": [None]}
    flat = flatten({"label": numpy.array(["A"] * 1000 + ["B"])})
    assert len(flat) == 1001 and flat["label[1000]"] == '"B"'
    assert flatten({"m": numpy.zeros((2, 2))}) == {"m": [0.0, 0.0, 0.0, 0.0]}
    assert index_free("t.segments[12].words[3].text") == "t.segments[*].words[*].text"


@pytest.mark.logic
def test_a_decoded_kernel_value_is_refused_and_its_wire_form_compares_under_its_rules() -> None:
    """A kernel value or other object is no wire form; as its wire form a confidence within its threshold agrees."""

    def transcript(confidence: float) -> Transcript:
        return Transcript(segments=(TranscriptNode(text="a", confidence=confidence),))

    one, other = transcript(ATOL / 2), transcript(0.0)
    for leaf in (one, Path("x"), object()):
        with pytest.raises(NotWireForm, match=f"t.u is a {type(leaf).__name__}"):
            compare({"t": {"u": leaf}}, {"t": {"u": leaf}}, THRESHOLDS)
    found = compare({"t": wire_form(one, READER)}, {"t": wire_form(other, READER)}, THRESHOLDS)
    assert found.agree and found.differences == ()
    beyond = compare({"t": wire_form(transcript(1.0), READER)}, {"t": wire_form(other, READER)}, THRESHOLDS)
    assert beyond.paths == ("t.segments[0].confidence",)


@pytest.mark.logic
def test_a_transcript_with_whisper_scores_compares_under_its_rules() -> None:
    """`no_speech_prob` compares as a probability and `token_entropy` as a value; a score on one side only differs."""

    def scored(no_speech: float, entropy: float) -> Transcript:
        return Transcript(
            segments=(TranscriptNode(text="a", no_speech_prob=no_speech, token_entropy=entropy),), language="en"
        )

    def plain() -> Transcript:
        return Transcript(segments=(TranscriptNode(text="a"),), language="en")

    within = compare(
        {"t": wire_form(scored(0.02, 0.8), READER)}, {"t": wire_form(scored(0.0, 0.9), READER)}, THRESHOLDS
    )
    assert within.agree and within.differences == ()
    beyond = compare({"t": wire_form(scored(1.0, 2.0), READER)}, {"t": wire_form(scored(0.0, 0.8), READER)}, THRESHOLDS)
    assert beyond.paths == ("t.segments[0].no_speech_prob", "t.segments[0].token_entropy")
    absent = compare({"t": wire_form(scored(0.02, 0.8), READER)}, {"t": wire_form(plain(), READER)}, THRESHOLDS)
    assert not absent.agree and absent.paths == (
        "t.format",
        "t.segments[0].no_speech_prob",
        "t.segments[0].token_entropy",
    )


@pytest.mark.logic
def test_packaged_thresholds_cover_every_rule_and_a_run_config_overrides_one(tmp_path: Path) -> None:
    """The packaged run config names every threshold a rule reads; a user's run config replaces one bound of one."""
    packaged = RunConfigFile.load().thresholds
    assert set(NAMES) <= set(packaged.by_name)
    config = tmp_path / "run.yaml"
    config.write_text("thresholds:\n  embedding:\n    atol: 2\n", "utf-8")
    mine = RunConfigFile.load(config).thresholds
    assert mine.by_name["embedding"] == Threshold(rtol=packaged.by_name["embedding"].rtol, atol=2.0)
    assert {n: b for n, b in mine.by_name.items() if n != "embedding"} == {
        n: b for n, b in packaged.by_name.items() if n != "embedding"
    }
    assert (
        mine.canonical_digest() != packaged.canonical_digest() == RunConfigFile.load({}).thresholds.canonical_digest()
    )
    expected: Fields = {"e.format": '"embedding@1.0"', "e.vector": [0.0]}
    moved: Fields = {**expected, "e.vector": [1.5]}
    assert not compare_fields(expected, moved, packaged).agree
    assert compare_fields(expected, moved, mine).agree


@pytest.mark.logic
@pytest.mark.parametrize(
    ("override", "match"),
    [
        ({"thresholds": {"embeddingz": {"atol": 1.0}}}, "did you mean 'embedding'"),
        ({"threshold": {}}, "did you mean 'thresholds'"),
        ({"thresholds": {"embedding": {"tol": 1.0}}}, "unknown key"),
        ({"thresholds": {"embedding": {"atol": 1.0, "derivation": "mine"}}}, "unknown key"),
    ],
)
def test_an_unknown_threshold_is_refused(override: dict[str, Any], match: str) -> None:
    """A misspelt threshold, run config key or bound, or a derivation, is refused, naming the closest one."""
    with pytest.raises(UnknownThreshold, match=match):
        RunConfigFile.load(override)


@pytest.mark.logic
def test_a_negative_bound_is_refused() -> None:
    """A bound is a finite non-negative number."""
    with pytest.raises(ValueError, match="greater than or equal"):
        RunConfigFile.load({"thresholds": {"time_ns": {"atol": -1}}})


@pytest.mark.logic
def test_a_kernel_type_without_a_comparison_is_refused() -> None:
    """A kernel value whose type the table does not declare raises naming its tag, equal outputs or not."""
    without = {k: v for k, v in COMPARISONS.items() if k != "embedding@1"}
    outputs = {"embedding": wire_form(samples_of(WIRE_FORMATS["embedding@1.0"])[0], READER)}
    with pytest.raises(UndeclaredComparison, match="embedding@1.0") as raised:
        compare(outputs, dict(outputs), THRESHOLDS, without)
    assert raised.value.tag == "embedding@1.0"
    with pytest.raises(UndeclaredComparison, match="embedding@1.0"):
        compare_fields(flatten(outputs), flatten(outputs), THRESHOLDS, without)
    plain: Fields = {"x.format": '"mine@1.0"', "x.v": [1.0]}
    assert compare_fields(plain, dict(plain), THRESHOLDS, without).agree


@pytest.mark.logic
def test_best_assignment_tie_break_is_pinned() -> None:
    """Among equal optima the lexically smallest sorted `(row, column)` sequence is returned."""
    rng = numpy.random.default_rng(1)
    for n, m in ((2, 2), (3, 3), (2, 3), (3, 2), (4, 4)):
        for _ in range(20):
            weights = rng.integers(0, 3, size=(n, m)).astype(float).tolist()
            k = min(n, m)
            optima = [
                sorted(zip(rows, cols, strict=True))
                for rows in itertools.combinations(range(n), k)
                for cols in itertools.permutations(range(m), k)
            ]
            best = max(sum(weights[r][c] for r, c in o) for o in optima)
            expected = min(o for o in optima if sum(weights[r][c] for r, c in o) == best)
            assert best_assignment(weights) == expected
    assert best_assignment([[1.0, 1.0], [1.0, 1.0]]) == [(0, 0), (1, 1)]


@pytest.mark.logic
def test_a_frames_rule_is_within_frames_of_the_values_own_step() -> None:
    """A frame rule's bound is `frames * time_step_ns` of the value holding the field, read per value."""
    for step in (STEP_NS, 20 * STEP_NS):
        timed: Fields = {**_node(True), "t.time_step_ns": [float(step)]}
        within: Fields = {**timed, "t.segments[0].span.end_ns": [5_000_000.0 + step]}
        beyond: Fields = {**timed, "t.segments[0].span.end_ns": [5_000_000.0 + step + 1]}
        assert compare_fields(timed, within, THRESHOLDS).agree
        [difference] = compare_fields(timed, beyond, THRESHOLDS).differences
        assert difference.bound == Threshold(rtol=0.0, atol=step)


@pytest.mark.logic
def test_two_steps_differ_and_a_frames_rule_without_a_step_is_refused() -> None:
    """The step compares exact; a frame rule over a value holding no step raises, naming where it read."""
    other: Fields = {**_node(True), "t.time_step_ns": [2.0 * STEP_NS]}
    assert compare_fields(_node(True), other, THRESHOLDS).paths == ("t.time_step_ns",)
    stepless: Fields = {k: v for k, v in _node(True).items() if k != "t.time_step_ns"}
    with pytest.raises(ValueError, match="t.time_step_ns"):
        compare_fields(stepless, {**stepless, "t.segments[0].span.end_ns": [9_000_000.0]}, THRESHOLDS)


@pytest.mark.logic
@pytest.mark.parametrize(
    "raw",
    [{"close": "frames"}, {"close": "frames", "frames": 0}, {"close": "frames", "frames": 1.5}, {"frames": 1}],
)
def test_a_malformed_frames_rule_is_refused(raw: dict[str, object]) -> None:
    """A frame rule names a whole number of frames, at least 1, beside `close: frames`."""
    text = json.dumps({"format": "comparison@1.0", "types": {"t@1": {"fields": {"x": raw}}}})
    with pytest.raises(ValueError, match="frames"):
        parse_comparisons(text)


def _moved(frames: float) -> tuple[Fields, Fields]:
    """A timed transcript and the same with its span end moved by `frames` steps."""
    moved: Fields = {**_node(True), "t.segments[0].span.end_ns": [5_000_000.0 + frames * STEP_NS]}
    return _node(True), moved


@pytest.mark.logic
def test_a_run_config_sets_a_types_frames_and_zero_is_exact() -> None:
    """`thresholds.<type>.frames` defaults to comparison.yaml's, is in the config hash, and 0 compares exact."""
    packaged = RunConfigFile.load()
    assert packaged.thresholds.frames["transcript@3"] == 1 and "transcript@3" not in packaged.thresholds.by_name
    exact, wide = (RunConfigFile.load({"thresholds": {"transcript@3": {"frames": n}}}) for n in (0, 2))
    assert len({packaged.config_hash, exact.config_hash, wide.config_hash}) == 3
    for config in (packaged, exact):
        assert RunConfigFile.load(thawed(config.model_dump(mode="json"))).config_hash == config.config_hash
    assert compare_fields(*_moved(1), packaged.thresholds).agree
    assert not compare_fields(*_moved(1e-6), exact.thresholds).agree
    assert compare_fields(*_moved(2), wide.thresholds).agree
    assert not compare_fields(*_moved(3), wide.thresholds).agree
    assert compare_fields(*_moved(1), packaged.thresholds).frames == {"transcript@3": 1}
    assert compare_fields(*_moved(1), exact.thresholds).frames == {"transcript@3": 0}


@pytest.mark.logic
@pytest.mark.parametrize(
    ("override", "match"),
    [
        ({"thresholds": {"transcript@9": {"frames": 1}}}, "unknown threshold 'transcript@9'"),
        ({"thresholds": {"transcript@3": {"atol": 1.0}}}, "unknown key of threshold 'transcript@3'"),
        ({"thresholds": {"time_ns": {"frames": 1}}}, "unknown key of threshold 'time_ns'"),
    ],
)
def test_a_frames_threshold_names_a_type_with_a_frames_rule(override: dict[str, Any], match: str) -> None:
    """Only a kernel type that has a frames rule takes `frames`, and it takes nothing else."""
    with pytest.raises(UnknownThreshold, match=match):
        RunConfigFile.load(override)


def _transcript(*texts: str) -> object:
    span = Span(start_ns=0, end_ns=1_000_000_000, clock_id="c")
    nodes = tuple(TranscriptNode(text=t, span=span) for t in texts)
    return wire_form(Transcript(segments=nodes, extent=span, time_step_ns=20_000_000))


@pytest.mark.logic
def test_a_value_holds_content_by_its_types_holds_rule() -> None:
    """A transcript holds content only with a segment of text; its extent and time step are not content."""
    assert holds_content({"t": _transcript("hello")})
    assert not holds_content({"t": _transcript()})
    assert not holds_content({"t": _transcript("")})
    assert holds_content({"x": 1.0}) and not holds_content({"x": ""})


@pytest.mark.logic
def test_an_absent_holds_no_content_wherever_it_lies() -> None:
    """An `Absent` is empty at the root and under a key; a value beside it still holds content."""
    gone = wire_form(Absent(cause_class="content", cause="no-audio"))
    assert not holds_content(gone) and not holds_content({"a": gone})
    assert holds_content({"a": gone, "x": 1.0})


def _recording(frames: int, channels: int = 1) -> object:
    group = IrregularGroup(
        channels=tuple(ChannelInfo(name=f"c{i}", type="voice", units="Hz") for i in range(channels)),
        timestamps_ns=numpy.arange(1, frames + 1, dtype=numpy.int64),
        data=numpy.ones((channels, frames)),
    )
    return wire_form(Recording(groups={"g": group}, anchor=TimeAnchor(clock_id="c", absolute_start_ns=None)))


@pytest.mark.logic
def test_a_recording_holds_content_only_with_a_frame_in_a_group() -> None:
    """A recording whose groups have no frames is empty, so a track output with none fails a batch case."""
    assert holds_content({"r": _recording(3)}) and holds_content({"r": _recording(1, channels=2)})
    assert not holds_content({"r": _recording(0)}) and not holds_content({"r": _recording(0, channels=3)})


@pytest.mark.logic
def test_a_holds_rule_is_a_field_pattern() -> None:
    """`holds` is a non-empty field pattern of a type; anything else is refused."""
    table = {"format": "comparison@1.1", "types": {"t@1": {"fields": {"x": "exact"}, "holds": "x"}}}
    assert parse_comparisons(json.dumps(table))["t@1"].holds == "x"
    with pytest.raises(ValueError, match="holds"):
        parse_comparisons(json.dumps({**table, "types": {"t@1": {"fields": {"x": "exact"}, "holds": ""}}}))


def _intervals(*starts: int) -> object:
    ns = numpy.asarray(starts, dtype=numpy.int64)
    labels = numpy.asarray(["s"] * len(starts))
    return wire_form(Intervals(start_ns=ns, end_ns=ns + 1, label=labels, clock_id="c", time_step_ns=20_000_000))


def _spans(*starts: int) -> object:
    at = numpy.asarray(starts, dtype=numpy.int64)
    return {
        "format": "text-spans@1.0",
        "text": "content:" + "1" * 64,
        "length": 20,
        "start": at,
        "end": at + 1,
        "label": numpy.asarray(["NAME"] * len(starts)),
    }


@pytest.mark.logic
def test_intervals_and_text_spans_hold_content_only_with_rows() -> None:
    """Intervals with no rows and text spans with no span hold nothing, whatever clock, step or text they name."""
    assert holds_content({"t": _intervals(0)}) and not holds_content({"t": _intervals()})
    assert holds_content({"s": _spans(3)}) and not holds_content({"s": _spans()})


@pytest.mark.logic
def test_embedding_rows_hold_content_only_with_an_embedding() -> None:
    """Rows that are all missing, and no rows, are a video without a face that can be used."""
    one = {"vectors": [[1.0, 2.0], [numpy.nan, numpy.nan]], "missing": (None, "no-face")}
    none = {"vectors": [[numpy.nan, numpy.nan]], "missing": ("no-face",)}
    empty = {"vectors": numpy.zeros((0, 2)), "missing": ()}
    held = [holds_content(wire_form(EmbeddingRows(space="s", **rows))) for rows in (one, none, empty)]
    assert held == [True, False, False]


@pytest.mark.logic
def test_a_kernel_value_at_the_root_holds_content_by_its_rule() -> None:
    """A port's own wire form, its `format` at the root, is judged by its type's rule as one nested in a mapping is."""
    assert holds_content(_transcript("hello")) and not holds_content(_transcript())
    assert holds_content(_intervals(0)) and not holds_content(_intervals())
    assert holds_content(_spans(3)) and not holds_content(_spans())


@pytest.mark.logic
def test_transcripts_that_differ_in_language_alone_do_not_agree() -> None:
    """Another language, or one that only one of them names, is a difference."""
    plain, french, english = (
        {"t": wire_form(Transcript(segments=(TranscriptNode(text="on"),), language=code))}
        for code in (None, "fr", "en")
    )
    assert compare(french, dict(french), THRESHOLDS).agree and compare(plain, dict(plain), THRESHOLDS).agree
    assert not compare(french, english, THRESHOLDS).agree and not compare(plain, french, THRESHOLDS).agree
