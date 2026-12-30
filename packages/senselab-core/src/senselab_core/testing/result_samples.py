"""Samples of the result types with rows and columns, for the contracts."""

from collections.abc import Callable

import numpy

from senselab_core.kernel.absent import Absent
from senselab_core.kernel.embedding_groups import EmbeddingGroups, GroupPair
from senselab_core.kernel.option_probabilities import OptionProbabilities
from senselab_core.kernel.reduced_embeddings import ReducedEmbeddings
from senselab_core.kernel.results import EmbeddingRows, Intervals, LayerEmbeddings, RecognizerAgreement
from senselab_core.kernel.time import Span
from senselab_core.kernel.word_agreement import WordAgreement
from senselab_core.kernel.word_comparison import WordComparison

Register = Callable[..., None]

STEP_NS = 5
"""The frame step of the samples, in ns."""


def register_result_samples(register: Register) -> None:
    """Register the samples of this module's types with `register` (`values.register_samples`)."""
    _register_rows(register)
    _register_layers(register)
    _register_word_agreement(register)
    _register_word_comparison(register)
    _register_agreement(register)
    _register_groups(register)
    _register_reduced(register)
    _register_option_probabilities(register)


def _register_rows(register: Register) -> None:
    gone = [numpy.nan, numpy.nan]

    def sample(vectors: object, missing: tuple[str | None, ...]) -> EmbeddingRows:
        return EmbeddingRows(vectors=numpy.array(vectors, dtype=numpy.float32), missing=missing, space="s")

    register(
        EmbeddingRows,
        lambda: [sample([[1, 2], gone, [2, 1]], (None, "too-short", None)), sample([[1, 2]], (None,))],
        invalid_updates=[
            {"vectors": numpy.ones(3)},
            {"vectors": numpy.array([[1, 2], [1, numpy.nan], [2, 1]])},
            {"missing": (None, None, None)},
            {"missing": (None, "too-short")},
        ],
    )


def _register_option_probabilities(register: Register) -> None:
    def sample(yes: float) -> OptionProbabilities:
        return OptionProbabilities(question=("a", "a"), option=("yes", "no"), probability=numpy.array([yes, 1 - yes]))

    register(
        OptionProbabilities,
        lambda: [sample(0.75), sample(0.5)],
        invalid_updates=[
            {"question": ("a",)},
            {"option": ("yes", "yes")},
            {"probability": numpy.array([0.75, numpy.nan])},
            {"probability": numpy.array([1.75, 0.0])},
        ],
    )


def _register_layers(register: Register) -> None:
    starts = numpy.array([0, 10, 20])

    def sample(states: numpy.ndarray, layers: tuple[int, ...], step: int) -> LayerEmbeddings:
        return LayerEmbeddings(
            states=states,
            layers=layers,
            start_ns=starts,
            end_ns=starts + STEP_NS,
            clock_id="c",
            time_step_ns=step,
            space="s",
        )

    register(
        LayerEmbeddings,
        lambda: [
            sample(numpy.arange(12, dtype=numpy.float32).reshape(2, 3, 2), (0, 12), STEP_NS),
            sample(numpy.ones((1, 3, 1)), (4,), 1),
        ],
        invalid_updates=[
            {"states": numpy.ones((3, 2))},
            {"states": numpy.full((2, 3, 2), numpy.nan)},
            {"layers": (1, 2, 3)},
            {"layers": (3, 3)},
            {"end_ns": starts - 1},
            {"time_step_ns": 0},
        ],
    )


def _register_word_comparison(register: Register) -> None:
    spans = [Span(start_ns=start, end_ns=start + 10, clock_id="c") for start in (0, 10, 20)]

    def sample(second: str) -> WordComparison:
        return WordComparison(
            status=("as_expected", "replaced", "left_out", "added"),
            expected=("cat", "dog", "sat", None),
            said=("cat", second, None, "again"),
            span=(spans[0], spans[1], None, spans[2]),
        )

    register(
        WordComparison,
        lambda: [sample("duck"), sample("fox")],
        invalid_updates=[
            {"status": ("as_expected",) * 4},
            {"expected": (None, "dog", "sat", None)},
            {"said": ("cat", "duck", None)},
            {"span": (spans[0], spans[1], Span(start_ns=0, end_ns=1, clock_id="c"), spans[2])},
            {"span": (spans[0], Span(start_ns=0, end_ns=1, clock_id="d"), None, spans[2])},
        ],
    )


def _register_agreement(register: Register) -> None:
    def sample(value: float, cause: str) -> RecognizerAgreement:
        measures = Intervals(
            start_ns=numpy.array([0]),
            end_ns=numpy.array([10]),
            label=numpy.array(["a"]),
            clock_id="c",
            time_step_ns=10,
            value_names=("d",),
            value_units=("ratio",),
            values=numpy.array([[value]]),
        )
        return RecognizerAgreement(measures=measures, estimate=Absent(cause_class="content", cause=cause))

    register(
        RecognizerAgreement,
        lambda: [sample(0.2, "no-verified-producer"), sample(0.4, "unfitted")],
        invalid_updates=[{"estimate": None}, {"measures": None}, {"format": "recognizer-agreement@2.0"}],
    )


def _register_groups(register: Register) -> None:
    def sample(space: str, **fields: object) -> EmbeddingGroups:
        return EmbeddingGroups.model_validate(
            {
                "space": space,
                "same_from": 0.4,
                "different_below": 0.3,
                "source": [0, 0, 0, 1, 2],
                "row": [0, 1, 3, 0, 0],
                "label": ("P0", "P0", "P1", "P1", None),
                "status": ("grouped",) * 4 + ("unsure",),
                "reason": (None,) * 4 + ("near-a-group",),
                "nearest": ("P0", "P0", "P1", "P1", "P0"),
                "similarity": [0.7, 0.7, 0.5, 0.5, 0.35],
                "second_nearest": ("P1", "P1", "P0", "P0", "P1"),
                "second_similarity": [0.31, 0.2, 0.31, 0.2, 0.1],
                "clustered": 5,
                "lowest_similarity": [0.7, 0.5],
                "absent_source": [3],
                "absent_cause": ("unreadable",),
            }
            | fields
        )

    register(
        GroupPair,
        lambda: [
            GroupPair(first="P0", second="P1", similarity=0.31),
            GroupPair(first="P0", second="P2", similarity=0.32),
        ],
        invalid_updates=[{"similarity": 2.0}, {"first": ""}],
    )
    register(
        EmbeddingGroups,
        lambda: [
            sample("s", may_be_one=(GroupPair(first="P0", second="P1", similarity=0.31),), may_be_one_count=1),
            sample("t", same_from=0.5),
        ],
        invalid_updates=[
            {"label": ("P0", "P0", "P1", "P1", "P0")},
            {"status": ("grouped",) * 5},
            {"reason": (None,) * 5},
            {"different_below": 0.6},
            {"source": numpy.array([0, 0, 0, 1])},
            {"row": numpy.array([0, 0, 0, 0, 0])},
            {"similarity": numpy.array([0.1])},
            {"clustered": 6},
            {"lowest_similarity": numpy.array([0.7])},
            {"may_be_one_count": 2},
            {"absent_cause": ()},
        ],
    )


def _register_reduced(register: Register) -> None:
    def sample(space: str) -> ReducedEmbeddings:
        return ReducedEmbeddings(
            space=space,
            method="pca",
            vectors=numpy.array([[1.0, 0.5], [numpy.nan, numpy.nan], [0.0, -1.0], [2.0, 0.0]]),
            missing=(None, "too-small", None, None),
            source=numpy.array([0, 0, 1, 1]),
            row=numpy.array([0, 1, 0, 1]),
            explained_variance_ratio=numpy.array([0.75, 0.25]),
            absent_source=numpy.array([2]),
            absent_cause=("unreadable",),
        )

    register(
        ReducedEmbeddings,
        lambda: [sample("s"), sample("t")],
        invalid_updates=[
            {"explained_variance_ratio": None},
            {"explained_variance_ratio": numpy.array([0.5])},
            {"explained_variance_ratio": numpy.array([1.5, 0.25])},
            {"explained_variance_ratio": numpy.array([0.25, 0.75])},
            {"source": numpy.array([0, 0])},
            {"row": numpy.array([0, 0, 0])},
            {"missing": (None, None, None, None)},
            {"missing": (None, "too-small", None)},
            {"vectors": numpy.array([[1.0, numpy.nan], [numpy.nan, numpy.nan], [0.0, -1.0], [2.0, 0.0]])},
            {"absent_source": numpy.array([1])},
            {"method": "tsne"},
        ],
    )


def _register_word_agreement(register: Register) -> None:
    nan = float("nan")
    spans = [Span(start_ns=start, end_ns=start + 10, clock_id="c") for start in (0, 5, 20)]

    def sample(spread: float) -> WordAgreement:
        return WordAgreement.model_validate(
            {
                "transcripts": 3,
                "absent_source": [1],
                "absent_cause": ("unreadable",),
                "agreement": [1.0, 0.5],
                "read_by": [2, 1],
                "timed_by": [2, 0],
                "start_spread_s": [spread, nan],
                "end_spread_s": [spread, nan],
                "moved_s": [spread, nan],
                "word": [0, 0, 1],
                "recognizer": [0, 2, 0],
                "text": ("Good", "good", "day."),
                "agrees": [True, True, True],
                "confidence": [0.9, nan, 0.8],
                "span": (spans[0], spans[1], None),
            }
        )

    register(
        WordAgreement,
        lambda: [sample(5e-9), sample(0.2)],
        invalid_updates=[
            {"transcripts": 2},
            {"absent_source": numpy.array([0])},
            {"agreement": numpy.array([1.0, 1.0])},
            {"agrees": numpy.array([True, True, False])},
            {"read_by": numpy.array([1, 2])},
            {"timed_by": numpy.array([1, 0])},
            {"start_spread_s": numpy.array([nan, nan])},
            {"end_spread_s": numpy.array([0.1, 0.1])},
            {"word": numpy.array([0, 0, 2])},
            {"recognizer": numpy.array([0, 0, 0])},
            {"text": ("Good", "good")},
            {"span": (spans[0], Span(start_ns=0, end_ns=1, clock_id="d"), None)},
        ],
    )
