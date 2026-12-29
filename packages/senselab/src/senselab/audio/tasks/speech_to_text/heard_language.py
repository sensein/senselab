"""The language of a recording from what a Whisper model detects in each of its windows.

It imports the standard library and the worker.

`detections` records what `detect_language` of a transformers Whisper model finds; `heard` makes one language of it.
"""

import contextlib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

from senselab_worker.notes import language as language_note

from senselab.languages import DETECTED, UNDETERMINED

Window = tuple[str, float]
"""The language detected in a window and its probability among all languages."""


def whisper_code(language: str | None) -> str | None:
    """Return the code Whisper has for `language`: the ISO 639 one, but for Javanese."""
    return "jw" if language == "jv" else language


@dataclass(frozen=True)
class Heard:
    """What was detected in a recording: its `language`, or `und`, and what it rests on.

    `found` holds the languages detected, the likeliest first, each with its greatest probability in a window: the one
    of the label, or all of them when it is `und`.
    """

    language: str
    found: tuple[Window, ...]

    @property
    def likeliest(self) -> str:
        """The language with the greatest sum of squared probabilities."""
        return self.found[0][0]

    def note(self, backend: str) -> dict[str, Any]:
        """Return the note that `backend` detected the languages `found`."""
        return language_note(backend, DETECTED, [code for code, _ in self.found], [p for _, p in self.found])


def window_starts(total: int, window: int) -> range:
    """Return where the windows of `window` samples start in `total` samples, as the transformers pipeline cuts them.

    Each has a sixth of its length in common with the one before it, on each side: a step is two thirds of a window.
    """
    step = window * 2 // 3
    return range(0, max(total - window, 0) + step, step)


def heard(windows: Sequence[Window], least: float) -> Heard | None:
    """Return the language of a recording from its `windows`, None when it has none.

    The likeliest language is the one with the greatest sum of squared probabilities, so that one sure window outweighs
    several unsure ones. The recording is said to be in it when
    some window has it at the probability `least` or more and no window has another one at that: one with little or no
    speech gives a language at random, at a low probability. Otherwise the language could not be told (`und`).
    """
    if not windows:
        return None
    sums: dict[str, float] = {}
    greatest: dict[str, float] = {}
    for code, probability in windows:
        sums[code] = sums.get(code, 0.0) + probability**2
        greatest[code] = max(greatest.get(code, 0.0), probability)
    found = tuple((code, greatest[code]) for code in sorted(sums, key=lambda code: -sums[code]))
    if [code for code, probability in found if probability >= least] == [found[0][0]]:
        return Heard(found[0][0], found[:1])
    return Heard(UNDETERMINED, found)


@contextlib.contextmanager
def detections(model: Any) -> Iterator[list[Window]]:  # noqa: ANN401 - a transformers model
    """Record, for the block, each window whose language `model.detect_language` detects, in order.

    What the method returns does not change. A model without it records nothing.
    """
    found: list[Window] = []
    original = getattr(model, "detect_language", None)
    if original is None:
        yield found
        return

    def recording(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - passthrough
        scores: list[Any] = []

        def keep(module: Any, given: Any, output: Any) -> None:  # noqa: ANN401, ARG001 - a torch forward hook
            scores.append(output.logits[:, -1].detach().float().clone())

        hook = model.register_forward_hook(keep)
        try:
            ids = original(*args, **kwargs)
        finally:
            hook.remove()
        by_id = {i: token.strip("<|>") for token, i in model.generation_config.lang_to_id.items()}
        order = sorted(by_id)
        shares = scores[-1][:, order].softmax(-1)
        for row, chosen in enumerate(ids.tolist()):
            found.append((by_id[chosen], float(shares[row, order.index(chosen)])))
        return ids

    model.detect_language = recording
    try:
        yield found
    finally:
        del model.detect_language
