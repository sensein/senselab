"""Tiles from dark gutters: the rectangles of one frame, the layout most frames share, and its extents.

Frames are `(height, width)` uint8 gray. `settings` is the wire form of `TilesSettings`. Imports are numpy alone.
"""

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import numpy

Rect = tuple[int, int, int, int]
"""A rectangle `(x, y, width, height)` in pixels."""
Settings = Mapping[str, Any]
FULL_SCALE = 255  # invariant: the white of a uint8 pixel


def runs(mask: numpy.ndarray, shortest: int) -> list[tuple[int, int]]:
    """Return each run `[start, end)` of True in `mask` at least `shortest` long."""
    edges = numpy.flatnonzero(numpy.diff(numpy.concatenate(([False], mask, [False])).astype(numpy.int8)))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2], strict=True) if b - a >= shortest]


def cut(dark: numpy.ndarray, region: Rect, gutter_fraction: float, smallest: tuple[int, int]) -> list[Rect]:
    """Return the rectangles `region` splits into along rows, then columns, of which `gutter_fraction` is `dark`.

    A run of lit lines shorter than `smallest` (width, height) is dropped; the rectangles are trimmed of dark margins.
    """
    x, y, w, h = region
    inside = dark[y : y + h, x : x + w]
    rows = runs(inside.mean(axis=1) < gutter_fraction, smallest[1])
    columns = runs(inside.mean(axis=0) < gutter_fraction, smallest[0])
    if not rows or not columns:
        return []
    if len(rows) > 1:
        parts = [(x, y + a, w, b - a) for a, b in rows]
    elif len(columns) > 1:
        parts = [(x + a, y, b - a, h) for a, b in columns]
    else:
        [(top, bottom)], [(left, right)] = rows, columns
        return [(x + left, y + top, right - left, bottom - top)]
    return [r for part in parts for r in cut(dark, part, gutter_fraction, smallest)]


def reading_order(rects: Sequence[Rect]) -> list[Rect]:
    """Return `rects` row by row from the top, each row from the left; a row is a band one median height tall."""
    if not rects:
        return []
    band = max(float(numpy.median([r[3] for r in rects])), 1.0)
    return sorted(rects, key=lambda r: (round((r[1] + r[3] / 2) / band), r[0]))


def frame_layout(gray: numpy.ndarray, settings: Settings) -> list[Rect]:
    """Return the tiles of one frame, in its pixels and in reading order."""
    height, width = gray.shape
    least = float(settings["min_tile_fraction"])
    smallest = (max(2, int(least * width)), max(2, int(least * height)))
    dark = gray < settings["dark_level"] * FULL_SCALE
    return reading_order(cut(dark, (0, 0, width, height), settings["gutter_fraction"], smallest))


def iou(a: Rect, b: Rect) -> float:
    """Return the intersection over union of two rectangles, 0 when both are empty."""
    width = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    height = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    shared = width * height
    union = a[2] * a[3] + b[2] * b[3] - shared
    return shared / union if union else 0.0


def same_layout(a: Sequence[Rect], b: Sequence[Rect], match_iou: float) -> bool:
    """Return whether two layouts have as many tiles, each at least `match_iou` its counterpart."""
    return len(a) == len(b) and all(iou(p, q) >= match_iou for p, q in zip(a, b, strict=True))


def kind_of(rects: Sequence[Rect], reference: Sequence[Rect], match_iou: float) -> str:
    """Return `reference`, `subset` (fewer tiles, each of the reference) or `different`."""
    if same_layout(rects, reference, match_iou):
        return "reference"
    known = all(any(iou(r, q) >= match_iou for q in reference) for r in rects)
    return "subset" if len(rects) < len(reference) and known else "different"


def modal_layout(layouts: Sequence[Sequence[Rect]], size: tuple[int, int], settings: Settings) -> list[Rect]:
    """Return the layout most frames of `size` (width, height) have, each tile the median over them; or none."""
    grid = numpy.tile(size, 2) * settings["signature_fraction"]
    found = [r for r in layouts if r]
    if not found:
        return []
    signatures = [tuple(numpy.round(numpy.asarray(r) / grid).astype(int).ravel().tolist()) for r in found]
    exemplar = found[signatures.index(Counter(signatures).most_common(1)[0][0])]
    members = [r for r in found if same_layout(r, exemplar, settings["match_iou"])]
    return [_rect(numpy.median([m[i] for m in members], axis=0)) for i in range(len(exemplar))]


def _rect(sides: Sequence[float] | numpy.ndarray) -> Rect:
    x, y, w, h = (round(float(v)) for v in sides)
    return x, y, w, h


def refined(frames: Sequence[numpy.ndarray], coarse: Sequence[Rect], settings: Settings) -> list[Rect]:
    """Return `coarse` with extents read on the per-pixel maximum of `frames`, all of that layout, and equalized.

    A tile whose own content is dark at an edge in one frame is lit there in another, so only canvas stays dark.
    """
    if not coarse:
        return []
    found = frame_layout(numpy.max(numpy.stack(frames), axis=0), settings)
    best = [max(found, key=lambda r, box=box: iou(r, box), default=box) for box in coarse]  # type: ignore[misc]
    kept = [b if iou(b, box) >= settings["refine_iou"] else box for b, box in zip(best, coarse, strict=True)]
    height, width = frames[0].shape
    return equalized(kept, (width, height), settings["equalize_tolerance"])


def equalized(rects: Sequence[Rect], size: tuple[int, int], tolerance: float) -> list[Rect]:
    """Return `rects` with each at most `tolerance` smaller than the largest grown to its size about its center.

    One that would pass an edge of its frame of `size` (width, height) is moved to it.
    """
    width, height = max(r[2] for r in rects), max(r[3] for r in rects)

    def grown(rect: Rect) -> Rect:
        x, y, w, h = rect
        if w < (1 - tolerance) * width or h < (1 - tolerance) * height:
            return rect
        left, top = x + w / 2 - width / 2, y + h / 2 - height / 2
        return _rect((min(max(left, 0), size[0] - width), min(max(top, 0), size[1] - height), width, height))

    return [grown(r) for r in rects]


def rescaled(rect: Rect, source: tuple[int, int], target: tuple[int, int]) -> Rect:
    """Return `rect` of a frame of size `source` (width, height) in the pixels of one of size `target`, inside it."""
    across, down = target[0] / source[0], target[1] / source[1]
    x, y, w, h = _rect((rect[0] * across, rect[1] * down, rect[2] * across, rect[3] * down))
    return x, y, min(w, target[0] - x), min(h, target[1] - y)


def inside_border(rect: Rect, settings: Settings) -> tuple[Rect, Rect]:
    """Return the box of a tile inside its border and, within that box, the box of its name label."""
    x, y, w, h = rect
    inset = math.ceil(settings["border_inset_fraction"] * min(w, h))
    w, h = w - 2 * inset, h - 2 * inset
    label = _rect((0, 0, settings["label_width_fraction"] * w, settings["label_height_fraction"] * h))
    return (x + inset, y + inset, w, h), (0, h - label[3], label[2], label[3])
