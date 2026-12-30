"""`metrics.mer`, `metrics.wil`, `metrics.wip` and `metrics.cer`: hand-computed values, faults and properties."""

from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from senselab.evaluation.pooling import pool
from senselab.metrics.tasks import cer, mer, wer, wil, wip
from senselab.metrics.tasks._error_rates import align, cost_table
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Metric, Transcript, TranscriptNode
from senselab_core.kernel.wire import from_wire_form
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_worker.faults import ContentFault

LOCK_RECORDS = packaged_lock_records("senselab")
NONE = {"normalise": "none"}


def transcript(*texts: str) -> Transcript:
    """Return a transcript of one untimed segment per text."""
    return Transcript(segments=tuple(TranscriptNode(text=t) for t in texts))


def _score(module: Any, inputs: dict[str, Any], params: dict[str, Any] | None = None) -> Metric:  # noqa: ANN401
    [result] = module.handle(module.load({}), [{"id": "a", "inputs": inputs}], params or {})
    assert "outputs" in result, result
    metric = from_wire_form(result["outputs"]["metric"])
    assert isinstance(metric, Metric)
    return metric


def _fault(module: Any, inputs: dict[str, Any], params: dict[str, Any] | None = None) -> Exception:  # noqa: ANN401
    [result] = module.handle(module.load({}), [{"id": "a", "inputs": inputs}], params or {})
    return result["error"]  # type: ignore[no-any-return]


ROWS: list[tuple[Any, str, str, dict[str, Any], float]] = [
    # (module, reference, hypothesis, params, expected value)
    (mer, "hello world", "hello duck", NONE, 0.5),
    (wil, "hello world", "hello duck", NONE, 0.75),
    (wip, "hello world", "hello duck", NONE, 0.25),
    (cer, "hello world", "hello duck", NONE, 5 / 11),
    (mer, "red green blue", "red green blue", NONE, 0.0),
    (wil, "red green blue", "red green blue", NONE, 0.0),
    (wip, "red green blue", "red green blue", NONE, 1.0),
    (cer, "red green blue", "red green blue", NONE, 0.0),
    (mer, "hello", "duck", NONE, 1.0),
    (wil, "hello", "duck", NONE, 1.0),
    (wip, "hello", "duck", NONE, 0.0),
    (cer, "hello", "duck", NONE, 1.0),
    (mer, "red green blue black", "red green blue", NONE, 0.25),
    (wip, "red green blue black", "red green blue", NONE, 0.75),
    (wil, "red green blue black", "red green blue", NONE, 0.25),
    (cer, "red green blue black", "red green blue", NONE, 6 / 20),
    (mer, "hello", "hello world", NONE, 0.5),
    (wip, "hello", "hello world", NONE, 0.5),
    (wil, "hello", "hello world", NONE, 0.5),
    (cer, "hello", "hello world", NONE, 6 / 5),
    (mer, "hello world", "", NONE, 1.0),
    (wil, "hello world", "", NONE, 1.0),
    (wip, "hello world", "", NONE, 0.0),
    (cer, "hello world", "", NONE, 1.0),
    (mer, "a white paper", "a whitepaper", NONE, 0.0),
    (wil, "a white paper", "a whitepaper", NONE, 0.0),
    (wip, "a white paper", "a whitepaper", NONE, 1.0),
    (cer, "a white paper", "a whitepaper", NONE, 1 / 13),
    (mer, "Mr. Smith has twenty two dogs", "mister smith has 22 dogs", {}, 0.0),
    (wil, "Mr. Smith has twenty two dogs", "mister smith has 22 dogs", {}, 0.0),
    (wip, "Mr. Smith has twenty two dogs", "mister smith has 22 dogs", {}, 1.0),
    (cer, "Mr. Smith has twenty two dogs", "mister smith has 22 dogs", {}, 0.0),
]


@pytest.mark.logic
@pytest.mark.parametrize("row", ROWS, ids=lambda r: f"{r[0].__name__.rsplit('.', 1)[-1]}-{r[1]!r}-{r[2]!r}")
def test_error_rate_matches_hand_computed_value(row: tuple[Any, str, str, dict[str, Any], float]) -> None:
    """Each metric reproduces its hand-computed value, including empty hypothesis and a compound merge."""
    module, reference, hypothesis, params, expected = row
    metric = _score(module, {"reference": transcript(reference), "hypothesis": transcript(hypothesis)}, params)
    assert metric.value == pytest.approx(expected, abs=1e-12)


@pytest.mark.logic
def test_error_rates_carry_name_unit_items_and_parts() -> None:
    """Each metric names its task and is a ratio over the reference words, or characters for `cer`."""
    assert (
        _score(
            mer, {"reference": transcript("red green blue black"), "hypothesis": transcript("red green")}, NONE
        ).model_dump()
    ) == {
        "format": "metric@2.0",
        "name": "mer",
        "value": 0.5,
        "unit": "ratio",
        "items": 4,
        "numerator": 2,
        "denominator": 4,
        "empty_value": None,
    }
    cer_metric = _score(cer, {"reference": transcript("hello world"), "hypothesis": transcript("hello duck")}, NONE)
    assert (cer_metric.name, cer_metric.unit, cer_metric.items) == ("cer", "ratio", 11)
    assert (cer_metric.numerator, cer_metric.denominator) == (5, 11)
    wil_metric = _score(wil, {"reference": transcript("hello world"), "hypothesis": transcript("hello duck")}, NONE)
    wip_metric = _score(wip, {"reference": transcript("hello world"), "hypothesis": transcript("hello duck")}, NONE)
    assert (wil_metric.numerator, wil_metric.denominator) == (None, None)
    assert (wip_metric.numerator, wip_metric.denominator) == (None, None)


@pytest.mark.logic
@pytest.mark.parametrize("module", [wer, mer, wil, wip, cer], ids=lambda m: m.__name__.rsplit(".", 1)[-1])
@pytest.mark.parametrize(("reference", "hypothesis"), [("", "a"), ("", ""), (" ", "a")])
def test_empty_reference_is_a_content_fault(module: Any, reference: str, hypothesis: str) -> None:  # noqa: ANN401
    """A reference with no words, or no characters, has no defined rate, whatever the hypothesis."""
    inputs = {"reference": transcript(reference), "hypothesis": transcript(hypothesis)}
    assert isinstance(_fault(module, inputs, NONE), ContentFault)


@pytest.mark.logic
@pytest.mark.parametrize(
    ("module", "params"),
    [
        (mer, mer.MerParams),
        (wil, wil.WilParams),
        (wip, wip.WipParams),
        (cer, cer.CerParams),
    ],
    ids=["mer", "wil", "wip", "cer"],
)
def test_bad_normalise_is_refused_naming_the_setting(module: Any, params: Any) -> None:  # noqa: ANN401
    """A `normalise` value other than `open_asr` or `none` is refused, and the error names it."""
    with pytest.raises(ValidationError, match="normalise"):
        params.model_validate({"normalise": "lower"})


@pytest.mark.logic
def test_alignment_counts_a_compound_merge_as_correct_on_both_sides() -> None:
    """A run of words that concatenates to one word of the other side is correct, word for word on each side."""
    found = align(["a", "white", "paper"], ["a", "whitepaper"])
    assert (found.correct_ref, found.correct_hyp, found.errors) == (3, 2, 0)


@pytest.mark.logic
@pytest.mark.parametrize(
    ("reference", "hypothesis", "counts"),
    [
        ("a b", "b a", (1, 0, 1, 1)),
        ("a b", "b c", (0, 2, 0, 0)),
        ("a b c", "b c c", (1, 2, 0, 0)),
        ("a b a", "a a b a", (3, 0, 0, 1)),
    ],
)
def test_of_equally_cheap_alignments_the_one_of_jiwer_is_counted(
    reference: str, hypothesis: str, counts: tuple[int, int, int, int]
) -> None:
    """The counts (correct, substituted, deleted, inserted) are those jiwer 4.0.0 gives for the same texts."""
    found = align(reference.split(), hypothesis.split())
    assert found.correct_ref == found.correct_hyp
    assert (found.correct_ref, found.substitutions, found.deletions, found.insertions) == counts


@pytest.mark.logic
def test_the_search_for_words_written_together_ends_at_the_length_of_the_word() -> None:
    """No run of words longer than the word it could make is tried, whatever the length of the transcript."""
    words = ["ab"] * 40
    looked: list[int] = []

    class Counted(str):
        def __add__(self, other: str) -> "Counted":
            looked.append(len(self) + len(other))
            return Counted(str(self) + other)

    cost_table([Counted(w) for w in words], ["abc"])
    assert max(looked) <= len("abc") + len("ab")


@pytest.mark.logic
@pytest.mark.parametrize(
    ("reference", "hypothesis", "params", "expected"),
    [
        (("hello  world",), (" hello", " world "), NONE, 0.0),
        (("今日は晴れ",), ("今日は", "晴れ"), NONE, 1 / 5),
        (("今日は晴れ",), ("今日は", "晴れ"), {**NONE, "count_spaces": False}, 0.0),
        (("今日は晴れ",), ("今日は雨",), {**NONE, "count_spaces": False}, 2 / 5),
    ],
)
def test_cer_counts_one_space_between_words_or_none(
    reference: tuple[str, ...], hypothesis: tuple[str, ...], params: dict[str, Any], expected: float
) -> None:
    """Spaces around segments do not count, and with `count_spaces` off no space does."""
    inputs = {"reference": transcript(*reference), "hypothesis": transcript(*hypothesis)}
    assert _score(cer, inputs, params).value == pytest.approx(expected, abs=1e-12)


@pytest.mark.logic
def test_recordings_pool_by_their_counts_and_wip_by_its_reference_words() -> None:
    """`mer` and `cer` are the ratio of the sums; `wil` and `wip`, which have no counts, a mean weighted by words."""
    pairs = [("a b c d", "a b c d"), ("a", "x y")]
    pooled = {
        m.__name__.rsplit(".", 1)[-1]: pool(
            [_score(m, {"reference": transcript(r), "hypothesis": transcript(h)}, NONE) for r, h in pairs]
        )
        for m in (mer, wil, wip, cer)
    }
    assert pooled == pytest.approx({"mer": 2 / 6, "wil": 1 / 5, "wip": 4 / 5, "cer": 3 / 8})


_WORDS = st.lists(st.sampled_from(["a", "b", "c", "hello", "world"]), min_size=1, max_size=6)


@settings(max_examples=30)
@given(reference=_WORDS, hypothesis=st.lists(st.sampled_from(["a", "b", "c", "hello", "world"]), max_size=6))
@pytest.mark.logic
def test_error_rates_stay_in_range_and_wil_and_wip_sum_to_one(reference: list[str], hypothesis: list[str]) -> None:
    """MER, WIL and WIP lie in [0, 1], WIL is the complement of WIP, and identical texts score perfectly."""
    inputs = {"reference": transcript(" ".join(reference)), "hypothesis": transcript(" ".join(hypothesis))}
    mer_value = mer.score(inputs, mer.MerParams(normalise="none")).value
    wil_value = wil.score(inputs, wil.WilParams(normalise="none")).value
    wip_value = wip.score(inputs, wip.WipParams(normalise="none")).value
    cer_value = cer.score(inputs, cer.CerParams(normalise="none")).value
    assert 0.0 <= mer_value <= 1.0
    assert 0.0 <= wil_value <= 1.0 and 0.0 <= wip_value <= 1.0
    assert wil_value + wip_value == pytest.approx(1.0, abs=1e-12)
    assert cer_value >= 0.0
    if reference == hypothesis:
        assert (mer_value, wil_value, cer_value, wip_value) == (0.0, 0.0, 0.0, 1.0)


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(
            (
                "metrics.mer::",
                "metrics.wil::",
                "metrics.wip::",
                "metrics.cer::",
                "numpy-mer::",
                "numpy-wil::",
                "numpy-wip::",
                "numpy-cer::",
            )
        )
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """Each new task and backend satisfies the generated contract."""
    case()
