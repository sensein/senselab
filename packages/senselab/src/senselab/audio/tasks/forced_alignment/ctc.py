"""CTC forced alignment of words on a frame grid, and greedy CTC decoding into symbols and words; numpy only."""

import string
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy

from senselab.audio.tasks.forced_alignment.common import Word

WORD_DELIMITER = "|"


@dataclass(frozen=True)
class Point:
    """Frame `time` at which token `token` of the target was emitted, with the model's probability `score` there."""

    token: int
    time: int
    score: float


def log_softmax(logits: numpy.ndarray) -> numpy.ndarray:
    """Return the log-softmax of `logits` `(frames, symbols)` over the symbols, float32."""
    shifted = logits.astype(numpy.float32) - logits.max(axis=-1, keepdims=True).astype(numpy.float32)
    return (shifted - numpy.log(numpy.exp(shifted).sum(axis=-1, keepdims=True))).astype(numpy.float32)


def targets(
    text: str, dictionary: Mapping[str, int], delimiter: str = WORD_DELIMITER
) -> tuple[list[str], list[tuple[int, int] | None], list[int]]:
    """Return the words of `text`, each word's `[first, last)` range in the target, and the target.

    Words are the whitespace-separated pieces. The dictionary is lower case or upper case, and each character is cased
    to it; a character it lacks is dropped, so a word may keep none and has no range. The target is the kept characters
    of the words, a `delimiter` between the words that keep any when the dictionary has one.
    """
    keys = set(dictionary)
    upper = any(c in keys for c in string.ascii_uppercase) and not any(c in keys for c in string.ascii_lowercase)
    words = text.split()
    ranges: list[tuple[int, int] | None] = []
    sequence: list[int] = []
    for word in words:
        ids = [dictionary[c] for c in (word.upper() if upper else word.lower()) if c in keys]
        if not ids:
            ranges.append(None)
            continue
        if sequence and delimiter in dictionary:
            sequence.append(dictionary[delimiter])
        ranges.append((len(sequence), len(sequence) + len(ids)))
        sequence.extend(ids)
    return words, ranges, sequence


def trellis(emission: numpy.ndarray, tokens: Sequence[int], blank: int) -> numpy.ndarray:
    """Return the CTC trellis `(frames + 1, tokens + 1)` of the log `emission` `(frames, symbols)` for `tokens`."""
    frames, count = emission.shape[0], len(tokens)
    grid = numpy.empty((frames + 1, count + 1), dtype=numpy.float32)
    grid[0, 0] = 0
    grid[1:, 0] = numpy.cumsum(emission[:, blank], dtype=numpy.float32)
    grid[0, -count:] = -numpy.inf
    grid[-count:, 0] = numpy.inf
    for t in range(frames):
        grid[t + 1, 1:] = numpy.maximum(grid[t, 1:] + emission[t, blank], grid[t, :-1] + emission[t, tokens])
    return grid


def backtrack(grid: numpy.ndarray, emission: numpy.ndarray, tokens: Sequence[int], blank: int) -> list[Point] | None:
    """Return the best path through `grid`, one `Point` per frame it spends on a token, or None when there is none."""
    j = grid.shape[1] - 1
    start = int(numpy.argmax(grid[:, j]))
    path: list[Point] = []
    for t in range(start, 0, -1):
        stayed = grid[t - 1, j] + emission[t - 1, blank]
        changed = grid[t - 1, j - 1] + emission[t - 1, tokens[j - 1]]
        moved = changed > stayed
        path.append(Point(j - 1, t - 1, float(numpy.exp(emission[t - 1, tokens[j - 1] if moved else blank]))))
        if moved:
            j -= 1
            if j == 0:
                return path[::-1]
    return None


def merged(path: Sequence[Point]) -> list[tuple[int, int, int, float]]:
    """Return `(target index, start frame, end frame, mean score)` per target token, `end` exclusive."""
    found = []
    i = 0
    while i < len(path):
        k = i
        while k < len(path) and path[k].token == path[i].token:
            k += 1
        found.append((path[i].token, path[i].time, path[k - 1].time + 1, sum(p.score for p in path[i:k]) / (k - i)))
        i = k
    return found


def aligned_words(
    words: Sequence[str],
    ranges: Sequence[tuple[int, int] | None],
    placed: Sequence[tuple[int, int, int, float]],
    step: int,
) -> list[Word]:
    """Return a `Word` per word of `words`, from its range's first token's start to its last token's end, in samples.

    `placed` are the merged tokens of the target and `step` the samples of one frame; a word with no range is unplaced.
    """
    result: list[Word] = []
    for text, found in zip(words, ranges, strict=True):
        if found is None:
            result.append(Word(text, None, None))
            continue
        own = placed[found[0] : found[1]]
        confidence = sum(c[3] for c in own) / len(own)
        result.append(Word(text, own[0][1] * step, own[-1][2] * step, min(1.0, confidence)))
    return result


def decode(logits: numpy.ndarray, blank: int, symbols: Sequence[str], delimiter: str = WORD_DELIMITER) -> list[Word]:
    """Return the greedy CTC decoding of `logits` `(frames, symbols)` as words of symbols, on the frame grid.

    A run of one symbol is one symbol, its span the frames it holds; the `delimiter` ends a word and a blank ends a
    run. A word is placed from its first symbol's first frame to its last symbol's last frame, its children the
    symbols, each with the mean probability of its frames; spans are in frames.
    """
    ids = logits.argmax(axis=-1)
    probs = numpy.exp(log_softmax(logits))
    words: list[Word] = []
    symbols_of_word: list[Word] = []

    def close() -> None:
        if symbols_of_word:
            first, last = symbols_of_word[0], symbols_of_word[-1]
            words.append(
                Word("".join(s.text for s in symbols_of_word), first.start, last.end, None, tuple(symbols_of_word))
            )
            symbols_of_word.clear()

    t = 0
    while t < len(ids):
        k = t
        while k < len(ids) and ids[k] == ids[t]:
            k += 1
        label = int(ids[t])
        if label == blank:
            pass
        elif symbols[label] == delimiter:
            close()
        else:
            symbols_of_word.append(Word(symbols[label], t, k, float(probs[t:k, label].mean())))
        t = k
    close()
    return words


# The trellis, backtrack and merge above follow the CTC forced alignment of 1.x, which derives from WhisperX
# (https://github.com/m-bain/whisperX); its notice:
#
# Copyright (c) 2022, Max Bain
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without modification, are permitted provided that the
# following conditions are met:
# 1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following
#    disclaimer.
# 2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following
#    disclaimer in the documentation and/or other materials provided with the distribution.
# 3. All advertising materials mentioning features or use of this software must display the following acknowledgement:
#    This product includes software developed by Max Bain.
# 4. Neither the name of Max Bain nor the names of its contributors may be used to endorse or promote products derived
#    from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDER ''AS IS'' AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT
# SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA,
# OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
# LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF
# ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
