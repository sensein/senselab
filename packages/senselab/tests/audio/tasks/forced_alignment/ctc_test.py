"""CTC forced alignment and greedy decoding: targets, trellis, path, words and symbols."""

import numpy
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from senselab.audio.tasks.forced_alignment import ctc
from senselab.audio.tasks.forced_alignment.common import Word

DICTIONARY = {"<pad>": 0, "|": 1, "a": 2, "b": 3, "c": 4, "'": 5}
UPPER = {"<pad>": 0, "|": 1, "A": 2, "B": 3, "C": 4}


def _peaked(path: list[int], symbols: int) -> numpy.ndarray:
    """Return log-probabilities `(len(path), symbols)` that put almost all mass on `path[t]` at frame `t`."""
    logits = numpy.full((len(path), symbols), -10.0, dtype=numpy.float32)
    logits[numpy.arange(len(path)), path] = 10.0
    return ctc.log_softmax(logits)


@pytest.mark.logic
def test_targets_case_each_character_to_the_dictionary_and_join_words_with_the_delimiter() -> None:
    """A lower-case dictionary lowers the text, an upper-case one raises it; words are joined by the delimiter."""
    words, ranges, target = ctc.targets("Ab cA", DICTIONARY)
    assert words == ["Ab", "cA"] and ranges == [(0, 2), (3, 5)] and target == [2, 3, 1, 4, 2]
    _, _, upper = ctc.targets("ab c", UPPER)
    assert upper == [2, 3, 1, 4]


@pytest.mark.logic
def test_a_dictionary_with_both_cases_is_lower_case() -> None:
    """Only a dictionary with upper case letters and no lower case letters raises the text."""
    both = {"<pad>": 0, "a": 1, "A": 2}
    assert ctc.targets("Aa", both)[2] == [1, 1]


@pytest.mark.logic
def test_a_character_the_dictionary_lacks_is_dropped_and_a_word_with_none_is_unplaced() -> None:
    """`b!` keeps `b`; `42` keeps nothing, has no range and adds no delimiter."""
    words, ranges, target = ctc.targets("a 42 b!", DICTIONARY)
    assert words == ["a", "42", "b!"] and ranges == [(0, 1), None, (2, 3)] and target == [2, 1, 3]


@pytest.mark.logic
def test_no_delimiter_in_the_dictionary_means_none_between_words() -> None:
    """A dictionary with no word delimiter joins the words' characters directly."""
    plain = {"<pad>": 0, "a": 1, "b": 2}
    assert ctc.targets("a b", plain)[2] == [1, 2]


@pytest.mark.logic
def test_text_of_only_whitespace_has_no_target() -> None:
    """Whitespace only gives no word and no target."""
    assert ctc.targets("  \t ", DICTIONARY) == ([], [], [])


@pytest.mark.logic
def test_alignment_places_each_token_from_the_frame_the_emission_holds_it() -> None:
    """The emission `a a _ b | _ c c` aligns `ab c`: each token starts at its frame and ends where the next starts."""
    emission = _peaked([2, 2, 0, 3, 1, 0, 4, 4], 6)
    words, ranges, target = ctc.targets("ab c", {"<pad>": 0, "|": 1, "a": 2, "b": 3, "c": 4})
    path = ctc.backtrack(ctc.trellis(emission, target, 0), emission, target, 0)
    assert path is not None
    placed = ctc.merged(path)
    assert [(t[0], t[1], t[2]) for t in placed] == [(0, 0, 3), (1, 3, 4), (2, 4, 6), (3, 6, 7)]
    result = ctc.aligned_words(words, ranges, placed, 320)
    assert [(w.text, w.start, w.end) for w in result] == [("ab", 0, 4 * 320), ("c", 6 * 320, 7 * 320)]
    assert all(w.confidence is not None and 0 < w.confidence <= 1 for w in result)


@pytest.mark.logic
def test_there_is_no_path_when_the_target_needs_more_frames_than_there_are() -> None:
    """Three tokens in two frames cannot be aligned: `backtrack` returns None."""
    emission = _peaked([2, 3], len(DICTIONARY))
    target = [2, 3, 4]
    assert ctc.backtrack(ctc.trellis(emission, target, 0), emission, target, 0) is None


@pytest.mark.logic
def test_a_repeated_character_needs_a_blank_frame_between_its_tokens() -> None:
    """Two `a` tokens are two segments, never merged: the path holds both in the frames the emission gives them."""
    emission = _peaked([2, 0, 2], len(DICTIONARY))
    target = [2, 2]
    path = ctc.backtrack(ctc.trellis(emission, target, 0), emission, target, 0)
    assert path is not None and [t[0] for t in ctc.merged(path)] == [0, 1]
    assert [(t[1], t[2]) for t in ctc.merged(path)] == [(0, 2), (2, 3)]


@pytest.mark.logic
def test_a_word_with_no_range_stays_unplaced() -> None:
    """`aligned_words` returns a word without a range as unplaced, in order."""
    result = ctc.aligned_words(["x", "y"], [None, (0, 1)], [(2, 3, 4, 0.5)], 10)
    assert result == [Word("x", None, None), Word("y", 30, 40, 0.5)]


@pytest.mark.logic
def test_decode_groups_symbols_into_words_and_spans_their_frames() -> None:
    """`a a _ a | b b c` decodes to words `aa` (two symbols, the blank between them) and `bc`, with frame spans."""
    symbols = ("<blank>", "|", "a", "b", "c")
    frames = [2, 2, 0, 2, 1, 3, 3, 4]
    words = ctc.decode(_peaked(frames, 5) * 1.0, 0, symbols)
    assert [w.text for w in words] == ["aa", "bc"]
    first, second = words
    assert (first.start, first.end) == (0, 4) and (second.start, second.end) == (5, 8)
    assert [(c.text, c.start, c.end) for c in first.children] == [("a", 0, 2), ("a", 3, 4)]
    assert [(c.text, c.start, c.end) for c in second.children] == [("b", 5, 7), ("c", 7, 8)]
    assert all(c.confidence is not None and c.confidence > 0.99 for c in first.children)


@pytest.mark.logic
def test_decode_of_all_blanks_or_a_lone_delimiter_is_no_word() -> None:
    """Blanks and delimiters alone hold no symbol, so no word."""
    symbols = ("<blank>", "|", "a")
    assert ctc.decode(_peaked([0, 0, 1, 1, 0], 3), 0, symbols) == []
    assert ctc.decode(numpy.zeros((0, 3), dtype=numpy.float32), 0, symbols) == []


@pytest.mark.logic
@settings(max_examples=60, deadline=None)
@given(
    st.lists(st.lists(st.integers(2, 4), min_size=1, max_size=4), min_size=1, max_size=4),
    st.lists(st.integers(1, 3), min_size=30, max_size=30),
)
def test_decode_recovers_the_words_that_were_encoded(plan: list[list[int]], runs: list[int]) -> None:
    """Words encoded as runs with a blank between equal neighbours and a delimiter between words decode back."""
    symbols = ("<blank>", "|", "a", "b", "c")
    frames: list[int] = []
    run = iter(runs)
    for index, word in enumerate(plan):
        if index:
            frames += [1] * next(run)
        for position, symbol in enumerate(word):
            if position and word[position - 1] == symbol:
                frames += [0] * next(run)
            frames += [symbol] * next(run)
    decoded = ctc.decode(_peaked(frames, 5), 0, symbols)
    assert ["".join(symbols[s] for s in word) for word in plan] == [w.text for w in decoded]
    assert all(w.start is not None and w.end is not None and w.start < w.end for w in decoded) and [
        w.start for w in decoded
    ] == sorted(w.start for w in decoded if w.start is not None)


@pytest.mark.logic
@settings(max_examples=60, deadline=None)
@given(st.lists(st.integers(2, 4), min_size=1, max_size=6), st.lists(st.integers(0, 3), min_size=14, max_size=14))
def test_alignment_recovers_the_frames_a_peaked_emission_holds(tokens: list[int], gaps: list[int]) -> None:
    """Each token held for one frame after `gaps` blanks is placed at exactly that frame, in order."""
    frames: list[int] = []
    want: list[int] = []
    for position, token in enumerate(tokens):
        padding = gaps[position] + (1 if position and tokens[position - 1] == token else 0)
        frames += [0] * padding
        want.append(len(frames))
        frames.append(token)
    frames += [0] * gaps[-1]
    emission = _peaked(frames, 6)
    path = ctc.backtrack(ctc.trellis(emission, tokens, 0), emission, tokens, 0)
    assert path is not None
    assert [t[1] for t in ctc.merged(path)] == want
    assert [t[0] for t in ctc.merged(path)] == list(range(len(tokens)))
