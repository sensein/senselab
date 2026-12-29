"""The scores of a model that hears 10 s at a time, for a recording of any length: both `audio.speaker_roles` backends.

Both models take 16 kHz audio in windows of `WINDOW_SAMPLES` and score frames of `FRAME_SAMPLES`.
"""

from collections.abc import Callable
from typing import Annotated, Any, Final

import numpy
from pydantic import AfterValidator, Field
from senselab_worker.fake import injected
from senselab_worker.units import NS_PER_S

from senselab.audio.tasks.item_audio import mono_item_samples

EXPECTED_RATE = 16_000
FRAME_SAMPLES: Final = 320  # invariant: the strides of both encoders, 160 * 2 of Whisper and 5 * 2**6 of HuBERT
WINDOW_FRAMES: Final = 500  # invariant: the 10 s that both models were trained on
WINDOW_SAMPLES = WINDOW_FRAMES * FRAME_SAMPLES
STEP_NS = FRAME_SAMPLES * NS_PER_S // EXPECTED_RATE
WINDOW_S = WINDOW_SAMPLES / EXPECTED_RATE


def step_frames(seconds: float) -> int:
    """Return the frames in `seconds` between the starts of two windows.

    Raises:
        ValueError: `seconds` is not from one frame to a whole window, or no whole number of frames.
    """
    frames = seconds * NS_PER_S / STEP_NS
    if not 1 <= round(frames) <= WINDOW_FRAMES or abs(frames - round(frames)) * STEP_NS >= 1:
        raise ValueError(f"window_step_s is a multiple of {STEP_NS / NS_PER_S:g} up to {WINDOW_S:g}, got {seconds:g}")
    return round(frames)


def _whole_frames(seconds: float) -> float:
    step_frames(seconds)
    return seconds


WindowStep = Annotated[
    float,
    AfterValidator(_whole_frames),
    Field(
        description="Seconds from the start of one 10 s window to the next, a multiple of 0.02 up to 10. Scores of "
        "windows that overlap are averaged; a longer step is faster."
    ),
]
"""The backend param `window_step_s` of both backends."""


def averaged(
    score: Callable[[numpy.ndarray], numpy.ndarray], samples: numpy.ndarray, step: int, at_once: int
) -> numpy.ndarray:
    """Return `(frames, labels)` scores of 1-D `samples`: the mean over the windows, `step` frames apart, of a frame.

    `score` takes `(windows, WINDOW_SAMPLES)` and gives `(windows, frames, labels)`; it gets at most `at_once` windows.
    A window starts at every step within the recording, and is filled with zeros where it reaches beyond the end. A
    frame that no window scores is 0.
    """
    hop = step * FRAME_SAMPLES
    count = max(1, -(-samples.size // hop))
    total: numpy.ndarray | None = None
    for first in range(0, count, at_once):
        found = [samples[k * hop : k * hop + WINDOW_SAMPLES] for k in range(first, min(count, first + at_once))]
        batch = numpy.stack([numpy.pad(w, (0, WINDOW_SAMPLES - w.size)) for w in found])
        scores = score(batch)
        if total is None:
            total = numpy.zeros(((count - 1) * step + WINDOW_FRAMES, scores.shape[2]))
            seen = numpy.zeros((total.shape[0], 1))
        for k, window in enumerate(scores, start=first):
            total[k * step : k * step + len(window)] += window
            seen[k * step : k * step + len(window)] += 1
    assert total is not None  # noqa: S101 - there is always a first window
    return (total / numpy.maximum(seen, 1))[: -(-samples.size // FRAME_SAMPLES)]


def without_sound(samples: numpy.ndarray, step: int) -> list[tuple[int, int]]:
    """Return the `[start, end)` spans, in ns, of the windows of `averaged` whose samples of 1-D `samples` are all 0."""
    hop = step * FRAME_SAMPLES
    spans: list[tuple[int, int]] = []
    for start in range(0, samples.size, hop):
        window = samples[start : start + WINDOW_SAMPLES]
        if not window.any():
            joined = spans.pop()[0] if spans and spans[-1][1] >= start else start
            spans.append((joined, start + window.size))
    return [(a * NS_PER_S // EXPECTED_RATE, b * NS_PER_S // EXPECTED_RATE) for a, b in spans]


def answers(
    items: list[dict[str, Any]],
    params: dict[str, Any],
    who: str,
    outputs: Callable[[numpy.ndarray, str, int], dict[str, Any]],
    notes: Callable[[numpy.ndarray], list[dict[str, Any]]] = lambda _: [],
) -> list[dict[str, Any]]:
    """Return one `{"outputs": outputs(samples, clock_id, duration_ns)}` per item, or its typed fault.

    A result has the `notes` of its samples too, when there are any.
    """
    faults = injected(params)
    results: list[dict[str, Any]] = []
    for item in items:
        try:
            samples, clock_id = mono_item_samples(item, faults, EXPECTED_RATE, who, STEP_NS)
            result = {"outputs": outputs(samples, clock_id, samples.size * NS_PER_S // EXPECTED_RATE)}
            said = notes(samples)
            results.append({**result, "notes": said} if said else result)
        except Exception as exc:  # noqa: BLE001 - every per-item failure is reported as that item's typed fault
            results.append({"error": exc})
    return results
