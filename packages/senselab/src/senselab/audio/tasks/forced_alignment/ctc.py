"""CTC forced alignment of words on a frame grid, and greedy CTC decoding into symbols and words; numpy only."""

import string
from collections.abc import Mapping, Sequence

import numpy

from senselab.audio.tasks.forced_alignment.common import Word

WORD_DELIMITER = "|"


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


def align(
    emission: numpy.ndarray, tokens: Sequence[int], blank: int, edge: int | None = None
) -> list[tuple[int, int, int, float]] | None:
    """Return `(target index, start frame, end frame, mean probability)` per token of `tokens`, `end` exclusive.

    It is the likeliest CTC path through the log `emission` `(frames, symbols)`: each token holds one frame or more,
    with any number of `blank` frames before and after it, and at least one between two equal tokens. The path may
    also hold the symbol `edge` before the first token and after the last. A token's frames are those the path emits
    it in, so blanks belong to none. None when `emission` has fewer frames than the target needs.
    """
    around = [] if edge is None else [edge]
    labels = numpy.full(2 * (len(tokens) + 2 * len(around)) + 1, blank)
    labels[1::2] = [*around, *tokens, *around]
    outer = 2 * len(around) + 2
    skips = 3 + 2 * numpy.flatnonzero(labels[3::2] != labels[1:-2:2])
    score = numpy.full(labels.size, -numpy.inf)
    score[:outer] = 0.0
    steps = numpy.zeros((emission.shape[0], labels.size), dtype=numpy.int8)
    for t, frame in enumerate(emission):
        if t:
            before = score.copy()
            numpy.greater(before[:-1], score[1:], out=steps[t, 1:], casting="unsafe")
            numpy.maximum(before[:-1], score[1:], out=score[1:])
            skipped = before[skips - 2] > score[skips]
            steps[t, skips[skipped]] = 2
            score[skips[skipped]] = before[skips[skipped] - 2]
        score += frame[labels]
    state = labels.size - outer + int(numpy.argmax(score[-outer:]))
    if not numpy.isfinite(score[state]):
        return None
    frames: list[list[int]] = [[] for _ in range(labels.size)]
    for t in range(emission.shape[0] - 1, -1, -1):
        frames[state].append(t)
        state -= int(steps[t, state])
    first = 2 * len(around) + 1
    return [
        (k, held[-1], held[0] + 1, float(numpy.exp(emission[held, token]).mean()))
        for k, (token, held) in enumerate(zip(tokens, frames[first::2], strict=False))
    ]


def aligned_words(
    words: Sequence[str],
    ranges: Sequence[tuple[int, int] | None],
    placed: Sequence[tuple[int, int, int, float]],
    step: int,
) -> list[Word]:
    """Return a `Word` per word of `words`, from its range's first token's start to its last token's end, in samples.

    `placed` are the target's tokens as `align` returns them and `step` the samples of one frame; a word with no range
    is unplaced.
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


# The forced alignment above began as that of 1.x, which derives from WhisperX (https://github.com/m-bain/whisperX);
# its notice:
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
