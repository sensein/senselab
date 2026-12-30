"""From a score of each voice type in each frame to spans: what the `audio.speaker_roles` backends share."""

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy

SCORE = "score"
"""The value column of a span: the mean, over its frames, of the score its label has there."""
CHILD = "child"
ADULT = "adult"
ROLES = (CHILD, ADULT)
"""The labels of `roles`, which every backend's own labels map to."""


def runs(active: numpy.ndarray) -> list[tuple[int, int]]:
    """Return the runs `[first, stop)` of true frames in the 1-D `active`, in order."""
    edges = numpy.flatnonzero(numpy.diff(numpy.concatenate(([False], active, [False])).astype(numpy.int8)))
    return [(int(a), int(b)) for a, b in edges.reshape(-1, 2)]


def tidy(active: numpy.ndarray, step_ns: int, min_gap_ns: int, min_span_ns: int) -> numpy.ndarray:
    """Return `active` with gaps shorter than `min_gap_ns` filled, then runs shorter than `min_span_ns` dropped."""
    out = active.copy()
    found = runs(out)
    for (_, stop), (first, _) in zip(found, found[1:]):
        if (first - stop) * step_ns < min_gap_ns:
            out[stop:first] = True
    for first, stop in runs(out):
        if (stop - first) * step_ns < min_span_ns:
            out[first:stop] = False
    return out


def spans_wire(
    active: Mapping[str, numpy.ndarray],
    scores: Mapping[str, numpy.ndarray],
    clock_id: str,
    step_ns: int,
    duration_ns: int,
) -> dict[str, Any]:
    """Return the `intervals@3.0` wire form of each label's runs of `active` frames, by start, with their `SCORE`.

    Frame `k` is `[k * step_ns, (k + 1) * step_ns)`, clamped to `duration_ns`.
    """
    rows = sorted(
        (first, stop, label, float(scores[label][first:stop].mean()))
        for label, frames in active.items()
        for first, stop in runs(frames)
    )
    return {
        "format": "intervals@3.0",
        "start_ns": numpy.array([a * step_ns for a, _, _, _ in rows], dtype=numpy.int64),
        "end_ns": numpy.array([min(b * step_ns, duration_ns) for _, b, _, _ in rows], dtype=numpy.int64),
        "label": numpy.array([label for _, _, label, _ in rows], dtype=str),
        "clock_id": clock_id,
        "time_step_ns": step_ns,
        "value_names": [SCORE],
        "value_units": ["1"],
        "values": numpy.array([s for _, _, _, s in rows], dtype=numpy.float64).reshape(len(rows), 1),
    }


def outputs(  # noqa: PLR0913 - the frames, how they become roles, and where they are in time
    active: Mapping[str, numpy.ndarray],
    scores: Mapping[str, numpy.ndarray],
    members: Mapping[str, Sequence[str]],
    combine: Callable[[numpy.ndarray], numpy.ndarray],
    clock_id: str,
    step_ns: int,
    duration_ns: int,
) -> dict[str, Any]:
    """Return the task's `spans`, one label of the model each, and its `roles`.

    A role is active where any of its `members`, labels of the model, is. Its score in a frame is `combine` of theirs,
    given as `(members, frames)`.
    """
    heard = {role: numpy.any([active[m] for m in members[role]], axis=0) for role in ROLES}
    score = {role: combine(numpy.stack([scores[m] for m in members[role]])) for role in ROLES}
    return {
        "spans": spans_wire(active, scores, clock_id, step_ns, duration_ns),
        "roles": spans_wire(heard, score, clock_id, step_ns, duration_ns),
    }
