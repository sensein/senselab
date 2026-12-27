"""`EmbeddingGroups`: its rows' invariants, derived counts, wire form, comparison and the text it prints."""

from typing import cast

import numpy
import pytest
from pydantic import ValidationError
from senselab_core.kernel.declare import REGISTRY, BackendSpec, Env, TaskParams, TaskSpec
from senselab_core.kernel.embedding_groups import LINES, EmbeddingGroups, GroupPair
from senselab_core.kernel.embedding_purposes import EmbeddingPurpose
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.compare import RunConfigFile, compare, holds_content

NAN = float("nan")
VOICE = "org/voice"
SPACE = f"{VOICE}@{'a' * 40}"
NONE_ABSENT: dict[str, object] = {"absent_source": numpy.array([], dtype=int), "absent_cause": ()}
PAIR = GroupPair(first="P0", second="P1", similarity=0.31)


def _groups(**changes: object) -> EmbeddingGroups:
    fields = {
        "space": SPACE,
        "same_from": 0.4,
        "different_below": 0.3,
        "label": ("P0", "P1", None, "P0", None),
        "status": ("grouped", "grouped", "unsure", "grouped", "left_out"),
        "reason": (None, None, "near-a-group", None, "small-group"),
        "nearest": ("P0", None, "P1", "P0", "P0"),
        "similarity": [0.8, NAN, 0.35, 0.8, 0.1],
        "second_nearest": ("P1", "P0", "P0", "P1", "P1"),
        "second_similarity": [0.31, 0.31, 0.2, 0.31, 0.0],
        "clustered": 5,
        "lowest_similarity": [0.8, NAN],
        "may_be_one": (PAIR,),
        "may_be_one_count": 1,
        "source": [0, 0, 2, 3, 3],
        "row": [0, 4, 1, 0, 1],
        **NONE_ABSENT,
    }
    return EmbeddingGroups.model_validate(fields | changes)


@pytest.mark.logic
def test_groups_round_trip_and_hold_no_vector() -> None:
    """The value survives the wire, missing similarities and labels included, and has no field for an embedding."""
    held = _groups()
    wire = wire_form(held)
    assert wire["format"] == "embedding-groups@2.0"
    assert cast(EmbeddingGroups, from_wire_form(wire)) == held
    assert holds_content({"g": wire})
    assert not {"vector", "vectors", "embedding"} & set(wire)


@pytest.mark.logic
@pytest.mark.parametrize(
    "changes",
    [
        {"source": [0, 0, 2, 3]},
        {"row": [0, 4, 1, 0]},
        {"row": [-1, 4, 1, 0, 1]},
        {"source": [0, 0, 3, 2, 2]},
        {"row": [0, 0, 1, 0, 1]},
        {"row": [0.0, 4.0, 1.0, 0.0, 1.0]},
        {"source": None},
    ],
)
def test_each_row_names_one_embedding_in_the_order_given(changes: dict[str, object]) -> None:
    """`source` and `row` are given for every row, and no two rows name the same embedding or go back."""
    with pytest.raises(ValidationError):
        _groups(**changes)


@pytest.mark.logic
@pytest.mark.parametrize(
    "changes",
    [
        {"absent_source": None},
        {"absent_source": [1]},
        {"absent_source": [1], "absent_cause": ("",)},
        {"absent_source": [4, 1], "absent_cause": ("unreadable", "unreadable")},
        {"absent_source": [1, 1], "absent_cause": ("unreadable", "unreadable")},
        {"absent_source": [2], "absent_cause": ("unreadable",)},
    ],
)
def test_an_absent_value_is_named_once_with_its_cause_and_holds_no_row(changes: dict[str, object]) -> None:
    """Its place is given in order, once, and is the `source` of no row."""
    with pytest.raises(ValidationError):
        _groups(**changes)


@pytest.mark.logic
def test_the_text_counts_the_absent_values_by_cause_and_says_where_they_were() -> None:
    """The line stands apart from the embeddings left out, and is there only when a value was absent."""
    text = str(_groups(absent_source=[1, 4], absent_cause=("unreadable", "too-long")))
    assert "2 of the values given were absent (unreadable 1, too-long 1): places 1, 4, counting from 0" in text
    assert "1 left out (small-group 1)" in text
    assert "absent" not in str(_groups())
    many = str(_groups(absent_source=range(10, 40), absent_cause=("unreadable",) * 30))
    assert "places 10, 11, 12, 13, 14, 15, 16, 17, 18, 19 and 20 more, counting from 0" in many


@pytest.mark.logic
def test_counts_are_read_from_the_rows() -> None:
    """The size of each group and the number of rows for each reason are derived, not stored."""
    held = _groups()
    assert dict(held.sizes) == {"P0": 2, "P1": 1}
    assert dict(held.reasons("unsure")) == {"near-a-group": 1}
    assert dict(held.reasons("left_out")) == {"small-group": 1}
    assert not {"sizes", "reasons"} & set(wire_form(held))


@pytest.mark.logic
@pytest.mark.parametrize(
    "changes",
    [
        {"label": ("P0", "P1", "P0", "P0", None)},
        {"label": ("P0", None, None, "P0", None)},
        {"reason": (None, None, None, None, "small-group")},
        {"reason": ("near-a-group", None, "near-a-group", None, "small-group")},
        {"label": ("P1", "P0", None, "P1", None)},
        {"label": ("P0", "P2", None, "P0", None)},
        {"label": ("P0", "P1", None, "P0")},
        {"similarity": [0.8]},
        {"nearest": (None, None, "P1", "P0", "P0")},
        {"nearest": ("P0", "P1", "P1", "P0", "P0")},
        {"nearest": ("P0", None, "P7", "P0", "P0")},
        {"nearest": ("P1", None, "P1", "P0", "P0")},
        {"similarity": [1.8, NAN, 0.35, 0.8, 0.1]},
        {"nearest": (None, None, "P1", "P0", "P0"), "similarity": [NAN, NAN, 0.35, 0.8, 0.1]},
        {"nearest": ("P0", None, None, "P0", "P0"), "similarity": [0.8, NAN, NAN, 0.8, 0.1]},
        {"second_similarity": [0.31, 0.31, 0.36, 0.31, 0.0]},
        {"second_nearest": ("P1", "P1", "P0", "P1", "P1")},
        {"second_nearest": ("P1", "P0", "P1", "P1", "P1")},
        {"different_below": 0.5},
        {"may_be_one": (GroupPair(first="P1", second="P0", similarity=0.3),)},
        {"may_be_one": (GroupPair(first="P0", second="P0", similarity=0.3),)},
        {"may_be_one": (GroupPair(first="P0", second="P7", similarity=0.3),)},
        {"may_be_one": (PAIR, PAIR), "may_be_one_count": 2},
        {"nearest": ("P0", "P1", "P1", "P0", "P0"), "similarity": [0.8, 0.9, 0.35, 0.8, 0.1]},
        {"may_be_one": (GroupPair(first="P0", second="P1", similarity=0.29),)},
        {"similarity": [0.39, NAN, 0.35, 0.8, 0.1]},
        {"second_similarity": [0.4, 0.31, 0.2, 0.31, 0.0]},
        {"second_similarity": [0.31, 0.4, 0.2, 0.31, 0.0]},
        {"second_nearest": (None, "P0", "P0", "P1", "P1"), "second_similarity": [NAN, 0.31, 0.2, 0.31, 0.0]},
        {"second_nearest": ("P1", "P0", None, "P1", "P1"), "second_similarity": [0.31, 0.31, NAN, 0.31, 0.0]},
        {"may_be_one_count": 0},
        {"may_be_one_count": 2},
        {"clustered": 6},
        {"clustered": 0},
        {"lowest_similarity": [0.8]},
        {"lowest_similarity": [0.8, 0.9]},
        {"lowest_similarity": [NAN, NAN]},
    ],
    ids=[
        "label on unsure",
        "grouped without label",
        "unsure without reason",
        "reason on grouped",
        "order of labels",
        "gap in labels",
        "short column",
        "short similarity",
        "similarity to no group",
        "group without a similarity",
        "nearest to an unknown label",
        "in one group and nearest to another",
        "not a cosine",
        "no similarity to a group with others",
        "a second group without a first",
        "second more similar",
        "alone and second in its own group",
        "both groups the same",
        "band turned over",
        "pair turned over",
        "pair of one",
        "pair of an unknown label",
        "pair twice",
        "alone and nearest to its own group",
        "pair less alike than the band",
        "in a group and less like it than the band",
        "in a group and as like a second",
        "alone and as like a second",
        "in a group without the second there is",
        "unsure without the second there is",
        "fewer pairs than held",
        "more pairs than there can be",
        "more clustered than there are",
        "none clustered",
        "a group without its lowest similarity",
        "a lowest similarity of one member",
        "no lowest similarity of two members",
    ],
)
def test_rows_that_contradict_each_other_are_refused(changes: dict[str, object]) -> None:
    """A label is on grouped rows alone, a reason on the others, and labels are numbered by first appearance."""
    with pytest.raises(ValidationError):
        _groups(**changes)


@pytest.mark.logic
def test_a_similarity_at_a_value_of_the_band_is_accepted() -> None:
    """A member as like its group as `same_from`, and two groups as alike as `different_below`."""
    held = _groups(similarity=[0.4, NAN, 0.35, 0.4, 0.1], may_be_one=(PAIR.model_copy(update={"similarity": 0.3}),))
    assert held.similarity[0] == held.same_from and held.may_be_one[0].similarity == held.different_below


@pytest.mark.logic
def test_groups_compare_by_their_rows() -> None:
    """Another label, reason or band disagrees; a similarity within the threshold does not."""
    thresholds = RunConfigFile.load().thresholds

    def agree(other: EmbeddingGroups) -> bool:
        return compare({"g": wire_form(_groups())}, {"g": wire_form(other)}, thresholds).agree

    assert agree(_groups())
    assert agree(_groups(similarity=[0.8 + 1e-9, NAN, 0.35, 0.8, 0.1]))
    assert not agree(_groups(similarity=[0.7, NAN, 0.35, 0.8, 0.1]))
    assert not agree(_groups(reason=(None, None, "between-groups", None, "small-group")))
    assert not agree(_groups(nearest=("P0", None, "P0", "P0", "P0"), second_nearest=("P1", "P0", "P1", "P1", "P1")))
    assert not agree(_groups(same_from=0.41))
    assert not agree(_groups(may_be_one=()))
    assert not agree(_groups(clustered=4))
    assert not agree(_groups(lowest_similarity=[0.7, NAN]))


@pytest.mark.logic
def test_the_text_has_a_line_per_group_and_says_labels_are_local() -> None:
    """The first line says how far a label holds; a pair is one group where the space's purpose is not known."""
    assert str(_groups()).splitlines() == [
        "2 groups of 5 embeddings. Labels are local to this list. A group can hold more than one person.",
        "P0: 2 embeddings; lowest similarity between two members 0.80",
        "P1: 1 embedding; the closest named group of 1 unsure",
        "P0 and P1 may be one group (similarity 0.31)",
        "1 unsure (near-a-group 1)",
        "1 left out (small-group 1)",
    ]
    alone = EmbeddingGroups.model_validate(
        {
            **{name: getattr(_groups(), name) for name in ("space", "same_from", "different_below")},
            **{name: (None,) for name in ("reason", "nearest", "second_nearest")},
            **{name: [NAN] for name in ("similarity", "second_similarity", "lowest_similarity")},
            "source": [0],
            "row": [0],
            **NONE_ABSENT,
            "label": ("P0",),
            "status": ("grouped",),
            "clustered": 1,
        }
    )
    assert str(alone).splitlines() == [
        "1 group of 1 embedding. Labels are local to this list. A group can hold more than one person.",
        "P0: 1 embedding",
    ]


@pytest.mark.logic
def test_the_text_says_what_was_not_compared_and_what_is_less_alike_than_the_band() -> None:
    """A sample, two unlike members and pairs that are not held are each said, with their numbers."""
    three = {
        "label": ("P0", "P1", "P2", "P0", None),
        "status": ("grouped", "grouped", "grouped", "grouped", "left_out"),
        "reason": (None, None, None, None, "small-group"),
        "nearest": ("P0", None, None, "P0", "P0"),
        "similarity": [0.8, NAN, NAN, 0.8, 0.1],
        "lowest_similarity": [0.29, NAN, NAN],
    }
    lines = str(_groups(**three, clustered=3, may_be_one_count=3)).splitlines()
    assert lines[1] == "3 of the 5 were clustered; the others joined the group they were most like, if any."
    assert lines[2] == "P0: 2 embeddings; two members are less alike (0.29) than the first number of `band`"
    assert lines[5:7] == ["P0 and P1 may be one group (similarity 0.31)", "2 more pairs may be one, none more alike"]
    assert "two members are less alike" not in str(_groups(lowest_similarity=[0.3, NAN]))


@pytest.mark.logic
def test_the_text_names_two_groups_for_a_row_only_when_it_is_like_both() -> None:
    """The second group is not named for a row that is less alike to it than `same_from`, nor for one left out."""
    like_both = _groups(similarity=[0.8, NAN, 0.7, 0.8, 0.5], second_similarity=[0.2, 0.2, 0.6, 0.2, 0.5])
    assert "1 unsure (near-a-group 1): 1 like both P1 and P0" in str(like_both).splitlines()


@pytest.mark.logic
def test_the_text_of_many_groups_is_short() -> None:
    """The largest groups and the closest pairs have a line; the others are counted."""
    count = LINES + 5
    labels = [f"P{i}" for i in range(count)]
    pairs = [{"first": "P0", "second": label, "similarity": 0.35} for label in labels[1:]]
    of_two = [*labels, labels[-1]]
    held = EmbeddingGroups.model_validate(
        {
            "space": "s",
            "same_from": 0.4,
            "different_below": 0.3,
            "source": range(count + 1),
            "row": [0] * (count + 1),
            **NONE_ABSENT,
            "label": of_two,
            "status": ["grouped"] * (count + 1),
            "reason": [None] * (count + 1),
            "nearest": [None] * (count - 1) + [labels[-1]] * 2,
            "similarity": [NAN] * (count - 1) + [0.9] * 2,
            "second_nearest": ["P1"] + ["P0"] * count,
            "second_similarity": [0.35] * (count + 1),
            "clustered": count + 1,
            "lowest_similarity": [NAN] * (count - 1) + [0.9],
            "may_be_one": pairs,
            "may_be_one_count": len(pairs),
        }
    )
    lines = str(held).splitlines()
    assert lines[LINES] == f"{labels[-1]}: 2 embeddings; lowest similarity between two members 0.90"
    assert lines[LINES + 1] == "5 more groups, of at most 1 embedding each"
    assert lines[-1] == f"{len(pairs) - LINES} more pairs may be one, none more alike" and len(lines) == 2 * LINES + 3


@pytest.mark.logic
@pytest.mark.parametrize(
    ("purpose", "word", "warned"),
    [("tells-people-apart", "person", True), ("other", "group", False), ("not-known", "group", True)],
)
def test_the_words_for_people_follow_the_purpose_of_the_space(
    purpose: EmbeddingPurpose, word: str, warned: bool
) -> None:
    """A pair is of persons where the space tells them apart; the warning is left out only where it is not for that."""
    taken = REGISTRY.snapshot()
    try:
        REGISTRY.add_task(
            TaskSpec(
                name="t.embed",
                version="1",
                kind="transform",
                inputs={"audio": "Audio"},
                outputs={"embedding": "Embedding"},
                params=TaskParams,
            )
        )
        REGISTRY.add_backend(
            BackendSpec(
                task="t.embed",
                name="voice",
                version="1",
                stack="fake",
                env=Env.host(),
                devices=("cpu",),
                batch_invariant=True,
                worker="senselab_worker.fake",
                load_stub={},
                models=(VOICE,),
                precision={"cpu": "float32"},
                embedding_purpose=purpose,
            )
        )
        text = str(_groups())
        assert f"P0 and P1 may be one {word} (similarity 0.31)" in text
        assert text.splitlines()[0].endswith("A group can hold more than one person.") is warned
    finally:
        REGISTRY.restore(taken)
