"""CTC forced alignment and greedy decoding: targets, path, words and symbols."""

import itertools
from collections.abc import Sequence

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
def test_a_token_is_placed_in_the_frames_the_emission_holds_it() -> None:
    """The emission `a a _ b | _ c c` aligns `ab c`: a token holds its own frames, and a blank belongs to none."""
    emission = _peaked([2, 2, 0, 3, 1, 0, 4, 4], 6)
    words, ranges, target = ctc.targets("ab c", {"<pad>": 0, "|": 1, "a": 2, "b": 3, "c": 4})
    placed = ctc.align(emission, target, 0)
    assert placed is not None
    assert [t[:3] for t in placed] == [(0, 0, 2), (1, 3, 4), (2, 4, 5), (3, 6, 8)]
    result = ctc.aligned_words(words, ranges, placed, 320)
    assert [(w.text, w.start, w.end) for w in result] == [("ab", 0, 4 * 320), ("c", 6 * 320, 8 * 320)]
    assert all(w.confidence is not None and w.confidence > 0.99 for w in result)


@pytest.mark.logic
@pytest.mark.parametrize("silence", [0, 1], ids=["blank", "delimiter"])
def test_a_pause_keeps_its_length_whichever_symbol_the_model_holds_in_it(silence: int) -> None:
    """Words around a pause of 50 frames, and silence at both ends: the words after it start after it."""
    frames = [silence] * 20 + [2, 3, 1] + [silence] * 50 + [4] + [silence] * 20
    words, ranges, target = ctc.targets("ab c", DICTIONARY)
    placed = ctc.align(_peaked(frames, len(DICTIONARY)), target, 0, DICTIONARY["|"])
    assert placed is not None
    assert [(w.start, w.end) for w in ctc.aligned_words(words, ranges, placed, 1)] == [(20, 22), (73, 74)]


@pytest.mark.logic
@pytest.mark.parametrize("silence", [0, 1], ids=["blank", "delimiter"])
def test_a_segment_of_one_word_is_placed_between_the_silence_at_its_ends(silence: int) -> None:
    """`abb`, its two `b` a blank apart, holds its own frames, with no other word to hold the silence."""
    words, ranges, target = ctc.targets("abb", DICTIONARY)
    frames = [silence] * 20 + [2, 3, 0, 3] + [silence] * 30
    placed = ctc.align(_peaked(frames, len(DICTIONARY)), target, 0, DICTIONARY["|"])
    assert placed is not None
    assert [(w.start, w.end) for w in ctc.aligned_words(words, ranges, placed, 1)] == [(20, 24)]


@pytest.mark.logic
def test_text_that_is_not_in_the_sound_has_a_confidence_near_zero() -> None:
    """`b` is placed somewhere between the words around it, and its confidence says it was not heard."""
    words, ranges, target = ctc.targets("a b c", DICTIONARY)
    placed = ctc.align(_peaked([2, 1, 0, 0, 0, 1, 4], len(DICTIONARY)), target, 0, DICTIONARY["|"])
    assert placed is not None
    a, b, c = (w.confidence for w in ctc.aligned_words(words, ranges, placed, 1))
    assert a is not None and b is not None and c is not None
    assert a > 0.99 and c > 0.99 and b < 0.01


@pytest.mark.logic
def test_there_is_no_path_when_the_target_needs_more_frames_than_there_are() -> None:
    """Three tokens in two frames cannot be aligned, nor two equal ones, which need a blank between them."""
    emission = _peaked([2, 3], len(DICTIONARY))
    assert ctc.align(emission, [2, 3, 4], 0) is None and ctc.align(emission, [2, 2], 0) is None
    assert ctc.align(emission, [2, 3], 0, DICTIONARY["|"]) is not None


@pytest.mark.logic
def test_a_repeated_character_needs_a_blank_frame_between_its_tokens() -> None:
    """Two `a` tokens are two segments, never merged: the path holds both in the frames the emission gives them."""
    placed = ctc.align(_peaked([2, 0, 2], len(DICTIONARY)), [2, 2], 0)
    assert placed is not None and [t[:3] for t in placed] == [(0, 0, 1), (1, 2, 3)]


def _collapsed(path: Sequence[int]) -> list[int]:
    return [s for i, s in enumerate(path) if s and (i == 0 or path[i - 1] != s)]


@pytest.mark.logic
@settings(max_examples=60, deadline=None)
@given(
    st.integers(0, 2**32 - 1),
    st.integers(1, 6),
    st.lists(st.integers(2, 3), min_size=1, max_size=3),
    st.sampled_from([None, 1]),
)
def test_the_path_is_the_likeliest_of_all_that_spell_the_target(
    seed: int, count: int, tokens: list[int], edge: int | None
) -> None:
    """Every sequence of symbols is tried: the best that spells the target scores what the best through ours does."""
    emission = ctc.log_softmax(numpy.random.default_rng(seed).normal(size=(count, 4)) * 3)
    around: list[list[int]] = [[]] if edge is None else [[], [edge]]
    targets = [[*before, *tokens, *after] for before in around for after in around]
    scores = {
        path: float(sum(emission[t, s] for t, s in enumerate(path)))
        for path in itertools.product(range(4), repeat=count)
        if _collapsed(path) in targets
    }
    placed = ctc.align(emission, tokens, 0, edge)
    assert (placed is None) == (not scores)
    if placed is not None:
        held = {t: tokens[k] for k, start, end, _ in placed for t in range(start, end)}
        through = [score for path, score in scores.items() if all(path[t] == s for t, s in held.items())]
        assert max(through) == pytest.approx(max(scores.values()), abs=1e-4)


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
    placed = ctc.align(emission, tokens, 0)
    assert placed is not None
    assert [t[:3] for t in placed] == [(k, frame, frame + 1) for k, frame in enumerate(want)]
