"""The language of a recording from what a Whisper model detects in each of its windows; imports the standard library.

`detections` records what `detect_language` of a transformers Whisper model finds; `heard` makes one language of it.
"""

import contextlib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

from senselab.languages import UNDETERMINED

SURE = 0.8
"""The probability from which the language of a window counts; its measurement is in config-derivations.md (#919)."""

Window = tuple[str, float]
"""The language detected in a window and its probability among all languages."""


@dataclass(frozen=True)
class Heard:
    """What was detected in a recording: its `language`, or `und`, the `languages` found, and the `likeliest` one."""

    language: str
    languages: tuple[str, ...]
    likeliest: str


def window_starts(total: int, window: int) -> range:
    """Return where the windows of `window` samples start in `total` samples of audio, cut as the pipeline does.

    Each has a sixth of its length in common with the one before it, on each side: a step is two thirds of a window.
    """
    step = window * 2 // 3
    return range(0, max(total - window, 0) + step, step)


def heard(windows: Sequence[Window]) -> Heard | None:
    """Return the language of a recording from its `windows`, None when it has none.

    A window counts when its language is `SURE`: one with little or no speech gives a language at random, mostly
    English. When those that count differ, the recording is in more than one language (`und`). When none counts, its
    language is the one with the greatest sum of probabilities.
    """
    if not windows:
        return None
    sums: dict[str, float] = {}
    for code, probability in windows:
        sums[code] = sums.get(code, 0.0) + probability
    likeliest = max(sums, key=lambda code: sums[code])
    sure = tuple(dict.fromkeys(code for code, probability in windows if probability >= SURE))
    if len(sure) > 1:
        return Heard(UNDETERMINED, sure, likeliest)
    [language] = sure or (likeliest,)
    return Heard(language, (language,), language)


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
