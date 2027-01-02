"""`text.syntax` measures over parsed tokens, with no parser."""

import math

import pytest
from senselab.text.tasks.syntax.measures import ParsedToken, measure


def _token(text: str, upos: str, deprel: str = "dep", sentence: int = 0, has_subject: bool = False) -> ParsedToken:
    return ParsedToken(text, upos, deprel, sentence, has_subject)


@pytest.mark.logic
def test_counts_words_sentences_and_parts_of_speech() -> None:
    """Punctuation is not a word, and every universal part of speech has a count, zero when absent."""
    tokens = [
        _token("The", "DET", "det"),
        _token("dogs", "NOUN", "nsubj"),
        _token("bark", "VERB", "root"),
        _token(".", "PUNCT", "punct"),
        _token("Loudly", "ADV", "advmod", 1),
        _token("!", "PUNCT", "punct", 1),
    ]
    found = measure(tokens, window=2)
    assert found["words"] == 4 and found["sentences"] == 2 and found["mean_words_per_sentence"] == 2.0
    assert (found["pos_det"], found["pos_noun"], found["pos_verb"], found["pos_adv"]) == (1, 1, 1, 1)
    assert found["pos_adj"] == 0 and found["pos_punct"] == 2


@pytest.mark.logic
def test_a_contraction_counts_as_the_parts_the_parser_gives() -> None:
    """`don't` parsed as `do` and `n't` is two words, a verb and a particle."""
    found = measure([_token("do", "VERB", "root"), _token("n't", "PART", "aux")], window=2)
    assert found["words"] == 2 and found["pos_verb"] == 1 and found["pos_part"] == 1


@pytest.mark.logic
def test_clauses_are_the_sentence_roots_plus_the_clause_labels() -> None:
    """One clause per sentence, plus one for each token with a `clause_deps` label, and no other."""
    tokens = [
        _token("I", "PRON", "nsubj"),
        _token("saw", "VERB", "root"),
        _token("a", "DET", "det"),
        _token("dog", "NOUN", "obj"),
        _token("that", "PRON", "mark"),
        _token("ran", "VERB", "acl"),
        _token("fast", "ADV", "advmod"),
    ]
    assert measure(tokens, window=2)["clauses"] == 2
    assert measure(tokens, window=2, clause_deps=("ccomp",))["clauses"] == 1
    assert measure(tokens, window=2, clause_deps=())["clauses_per_sentence"] == 1.0


@pytest.mark.logic
@pytest.mark.parametrize(
    ("upos", "deprel", "has_subject", "counted"),
    [
        ("NOUN", "conj", False, False),  # cats and dogs
        ("VERB", "conj", False, True),  # sang and danced
        ("ADJ", "conj", True, True),  # ... and she is tall
        ("VERB", "acl:relcl", False, True),
        ("VERB", "csubj:pass", False, True),
        ("VERB", "xcomp", False, False),
    ],
)
def test_a_clause_label_counts_with_its_subtypes_and_conj_only_when_clausal(
    upos: str, deprel: str, has_subject: bool, counted: bool
) -> None:
    """One sentence gives one clause, and the token adds one when its relation heads a clause."""
    tokens = [_token("ran", "VERB", "root"), _token("it", upos, deprel, has_subject=has_subject)]
    assert measure(tokens, window=2)["clauses"] == 1 + counted


@pytest.mark.logic
def test_mattr_averages_type_token_ratio_over_full_windows_only() -> None:
    """Each full window contributes its distinct forms over the window; a short text gives NaN, with its reason."""
    words = [_token(w, "NOUN") for w in "a b a c b a".split()]
    # Windows of 3: a b a -> 2/3, b a c -> 1, a c b -> 1, c b a -> 1; mean 11/12.
    assert measure(words, window=3)["mattr"] == pytest.approx(11 / 12)
    short = measure(words, window=10)
    assert math.isnan(short["mattr"]) and short["mattr_too_short"] == 1.0
    assert measure(words, window=3)["mattr_too_short"] == 0.0


@pytest.mark.logic
def test_an_empty_text_has_counts_of_zero_and_no_means() -> None:
    """No words gives no sentence mean, no clause mean and no `mattr`, never a value from nothing."""
    found = measure([], window=3)
    assert found["words"] == 0 and found["sentences"] == 0 and found["clauses"] == 0
    assert math.isnan(found["mean_words_per_sentence"]) and math.isnan(found["clauses_per_sentence"])
    assert math.isnan(found["mattr"]) and found["mattr_too_short"] == 1.0


@pytest.mark.logic
def test_a_window_under_two_is_refused() -> None:
    """A window of one would always give 1, so it is not a measure of variety."""
    with pytest.raises(ValueError, match="at least 2"):
        measure([], window=1)
