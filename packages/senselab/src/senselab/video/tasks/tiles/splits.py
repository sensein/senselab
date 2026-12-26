"""Splitting a rectangle that holds several tiles: at the seams of an equal grid, or by where the faces are.

Frames are `(height, width)` uint8 gray, all of one size. `settings` is the wire form of `TilesSettings`. Imports are
numpy and `gutters`.
"""

from collections.abc import Callable, Sequence
from typing import NamedTuple

import numpy

from senselab.video.tasks.tiles.gutters import FULL_SCALE, Rect, Settings

MAD_TO_SIGMA = 1.4826  # invariant: the standard deviation of a normal distribution over its median absolute deviation
FLAT = 1e-6  # invariant: added to a spread of zero, so a flat profile scores zero
Frames = Sequence[numpy.ndarray]
Faces = Sequence[Sequence[Rect]]
"""The face boxes of each frame, in its pixels."""
FaceFinder = Callable[[Frames, Rect], Faces]
"""Finds the faces inside a rectangle of each frame."""


class Tile(NamedTuple):
    """A tile's outer rectangle, the rule that found it, and its confidence (None: the share of frames showing it)."""

    rect: Rect
    rule: str
    confidence: float | None


class Seam(NamedTuple):
    """A boundary between two tiles: where the first ends, where the next starts, and the share of frames showing it."""

    left: int
    right: int
    confidence: float


def split(frames: Frames, rect: Rect, settings: Settings, faces_in: FaceFinder) -> list[Tile]:
    """Return the tiles `rect` holds: itself, as `gutter`, when no split is accepted.

    Equal grids whose cells have a tile's aspect are tried largest first: at seams on every line (`gutter`), then with
    a face in every cell (`aspect_split`); last, groups of faces that stay apart are parted (`face_split`).
    """
    grids = _grids(rect, settings["split"])
    for grid in grids:
        if cells := _seam_cells(frames, rect, grid, settings):
            return cells
    faces = faces_in(frames, rect)
    for grid in grids:
        if cells := _face_cells(faces, rect, grid, settings["split"]):
            return cells
    return _face_groups(frames, faces, rect, settings) or [Tile(rect, "gutter", None)]


def _grids(rect: Rect, settings: Settings) -> list[tuple[int, int]]:
    """Return the `(columns, rows)` whose equal cells have one of the aspects, most cells first, then the closest."""
    sides = range(1, int(settings["max_grid"]) + 1)
    errors = {
        (c, r): min(abs((rect[2] / c) / (rect[3] / r) / a - 1) for a in settings["aspects"])
        for c in sides
        for r in sides
        if c * r > 1
    }
    fitting = [g for g, error in errors.items() if error <= settings["aspect_tolerance"]]
    return sorted(fitting, key=lambda g: (-g[0] * g[1], errors[g]))


def _z(values: numpy.ndarray) -> numpy.ndarray:
    """Return `values` in robust standard units about their median."""
    centre = numpy.median(values)
    return numpy.asarray((values - centre) / (MAD_TO_SIGMA * numpy.median(numpy.abs(values - centre)) + FLAT))


def seam_scores(region: numpy.ndarray, lags: Sequence[int]) -> numpy.ndarray:
    """Return how sharp the image's break is at each column boundary of `region`: `width + 1` scores, 0 at the ends.

    The score is the largest of the mean absolute difference across the boundary and, for each of `lags`, the step of
    the column means over that many columns on either side, each in robust standard units over the region.
    """
    gray = region.astype(numpy.float32)
    width = gray.shape[1]
    out = numpy.zeros(width + 1, dtype=numpy.float32)
    if width <= 2:  # noqa: PLR2004 - one inner boundary has no others to be compared with
        return out
    total = numpy.concatenate(([0.0], numpy.cumsum(gray.mean(axis=0))))
    at = numpy.arange(1, width)
    cues = [_z(numpy.abs(numpy.diff(gray, axis=1)).mean(axis=0))]
    for lag in lags:
        low, high = numpy.maximum(at - lag, 0), numpy.minimum(at + lag, width)
        cues.append(_z(numpy.abs((total[high] - total[at]) / (high - at) - (total[at] - total[low]) / (at - low))))
    out[1:width] = numpy.max(cues, axis=0)
    return out


def find_seam(frames: Frames, region: Rect, window: tuple[int, int], settings: Settings) -> Seam | None:
    """Return the vertical seam of `region` between the columns `window` (both included), or None.

    The score of a boundary is its median over `frames`, so an edge that moves is not a seam. It must reach the least
    score, and the set multiple of the set percentile of the scores outside the window. Canvas-dark columns beside the
    seam belong to neither side.
    """
    x, y, w, h = region
    rules = settings["split"]
    crops = numpy.stack([f[y : y + h, x : x + w] for f in frames])
    low, high = max(1, window[0] - x), min(w - 1, window[1] - x)
    outside = numpy.ones(w + 1, dtype=bool)
    outside[max(low, 0) : high + 1] = False
    outside[[0, -1]] = False
    if high <= low or not outside.any():
        return None
    scores = numpy.stack([seam_scores(c, rules["seam_lags"]) for c in crops])
    usual = numpy.percentile(scores[:, outside], rules["seam_percentile"], axis=1)
    floors = numpy.maximum(rules["seam_min_z"], rules["seam_dominance"] * usual)
    median = numpy.median(scores, axis=0)
    at = low + int(numpy.argmax(median[low : high + 1]))
    if median[at] < numpy.median(floors):
        return None
    near = scores[:, max(1, at - 1) : at + 2].max(axis=1)
    still = numpy.median(crops, axis=0) < settings["dark_level"] * FULL_SCALE
    dark = still.mean(axis=0) >= settings["gutter_fraction"]
    left, right = _trimmed(dark, at, int(rules["seam_max_gutter_px"]))
    return Seam(x + left, x + right, float(numpy.mean(near >= floors)))


def _trimmed(dark: numpy.ndarray, at: int, widest: int) -> tuple[int, int]:
    """Return the ends of the run of `dark` columns that touches boundary `at`, at most `widest` on each side."""
    left = right = at
    while left > 1 and at - left < widest and dark[left - 1]:
        left -= 1
    while right < dark.size - 1 and right - at < widest and dark[right]:
        right += 1
    return left, right


def _turned(frames: Frames, rect: Rect) -> tuple[Frames, Rect]:
    """Return frames and a rectangle with rows and columns exchanged."""
    return [f.T for f in frames], (rect[1], rect[0], rect[3], rect[2])


def _spans(start: int, length: int, cuts: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Return the `(start, end)` left of, between and right of `cuts`, each a (left end, right start)."""
    bounds = [start, *(v for c in cuts for v in c), start + length]
    return list(zip(bounds[::2], bounds[1::2], strict=True))


def _seam_columns(
    frames: Frames, rect: Rect, grid: tuple[int, int], settings: Settings
) -> tuple[list[tuple[int, int]], float] | None:
    """Return the column spans of a `grid` (columns, rows) of `rect` at its seams and their least confidence, or None.

    A line is a seam when one is found on it in the band of every row.
    """
    x, y, w, h = rect
    columns, rows = grid
    rules = settings["split"]
    reach = max(2, round(rules["seam_search_fraction"] * w))
    pad = round(rules["seam_band_inset"] * h / rows)
    cuts, confidence = [], 1.0
    for line in range(1, columns):
        expected = round(x + line * w / columns)
        found = []
        for row in range(rows):
            top, bottom = y + round(row * h / rows) + pad, y + round((row + 1) * h / rows) - pad
            seam = find_seam(frames, (x, top, w, bottom - top), (expected - reach, expected + reach), settings)
            if seam is None:
                return None
            found.append(seam)
        cuts.append((int(numpy.median([s.left for s in found])), int(numpy.median([s.right for s in found]))))
        confidence = min(confidence, *(s.confidence for s in found))
    return _spans(x, w, cuts), confidence


def _seam_cells(frames: Frames, rect: Rect, grid: tuple[int, int], settings: Settings) -> list[Tile] | None:
    """Return the cells of `grid` bounded by seams, or None when a line is none."""
    across = _seam_columns(frames, rect, grid, settings)
    down = None if across is None else _seam_columns(*_turned(frames, rect), grid[::-1], settings)
    if across is None or down is None:
        return None
    confidence = min(across[1], down[1])
    return [Tile((a, c, b - a, d - c), "gutter", confidence) for c, d in down[0] for a, b in across[0]]


def _centres(faces: Faces, rect: Rect) -> numpy.ndarray:
    """Return a row `(centre x, centre y, half width, half height, frame)` per face whose centre is in `rect`."""
    x, y, w, h = rect
    rows = [(fx + fw / 2, fy + fh / 2, fw / 2, fh / 2, i) for i, f in enumerate(faces) for fx, fy, fw, fh in f]
    found = numpy.asarray(rows, dtype=numpy.float64).reshape(-1, 5)
    inside = (found[:, 0] >= x) & (found[:, 0] < x + w) & (found[:, 1] >= y) & (found[:, 1] < y + h)
    return found[inside]


def _crossing(centres: numpy.ndarray, halves: numpy.ndarray, lines: Sequence[float]) -> numpy.ndarray:
    """Return whether each face, `halves` either side of its centre, has one of `lines` through it."""
    at = numpy.asarray(lines, dtype=numpy.float64)[None, :]
    return numpy.asarray((numpy.abs(centres[:, None] - at) < halves[:, None]).any(axis=1))


def _face_cells(faces: Faces, rect: Rect, grid: tuple[int, int], settings: Settings) -> list[Tile] | None:
    """Return the equal cells of `grid` when each holds a face in enough frames and few faces cross a line, or None."""
    x, y, w, h = rect
    columns, rows = grid
    found = _centres(faces, rect)
    if not found.size:
        return None
    xs = [x + round(i * w / columns) for i in range(columns + 1)]
    ys = [y + round(i * h / rows) for i in range(rows + 1)]
    cx, cy, half_w, half_h, frame = found.T
    straddle = float((_crossing(cx, half_w, xs[1:-1]) | _crossing(cy, half_h, ys[1:-1])).mean())
    seen = numpy.zeros((len(faces), rows, columns), dtype=bool)
    seen[frame.astype(int), ((cy - y) * rows / h).astype(int), ((cx - x) * columns / w).astype(int)] = True
    occupied = float(seen.mean(axis=0).min())
    if occupied < settings["face_min_fraction"] or straddle > settings["face_max_straddle"]:
        return None
    return [
        Tile((a, c, b - a, d - c), "aspect_split", occupied * (1 - straddle))
        for c, d in zip(ys[:-1], ys[1:], strict=True)
        for a, b in zip(xs[:-1], xs[1:], strict=True)
    ]


def _face_groups(frames: Frames, faces: Faces, rect: Rect, settings: Settings) -> list[Tile] | None:
    """Return `rect` cut between groups of faces that stay apart from left to right, else from top to bottom."""
    if cells := _face_columns(frames, _centres(faces, rect), rect, settings, turned=False):
        return cells
    turned, across = _turned(frames, rect)
    found = _centres(faces, rect)[:, [1, 0, 3, 2, 4]]
    return _face_columns(turned, found, across, settings, turned=True)


def _face_columns(
    frames: Frames, found: numpy.ndarray, rect: Rect, settings: Settings, *, turned: bool
) -> list[Tile] | None:
    """Return `rect` cut into columns between the groups of the faces `found`, or None.

    Faces part where consecutive centres are further apart than the set number of face widths; a group counts when it
    has a face in enough frames. The cut is at a seam in the gap when there is one, else midway between the groups'
    median centres.
    """
    rules = settings["split"]
    if not found.size:
        return None
    x, y, w, h = rect
    found = found[numpy.argsort(found[:, 0], kind="stable")]
    centres, halves = found[:, 0], found[:, 2]
    widest = rules["face_gap_widths"] * 2 * float(numpy.median(halves))
    groups = numpy.split(found, numpy.flatnonzero(numpy.diff(centres) > widest) + 1)
    support = [numpy.unique(g[:, 4]).size / len(frames) for g in groups]
    kept = [(g, s) for g, s in zip(groups, support, strict=True) if s >= rules["face_min_fraction"]]
    if len(kept) <= 1:
        return None
    cuts = [_between(frames, rect, a, b, settings) for (a, _), (b, _) in zip(kept[:-1], kept[1:], strict=True)]
    spans = _spans(x, w, cuts)
    low, high = rules["face_cell_aspects"]
    shapes = [(h, b - a) if turned else (b - a, h) for a, b in spans]
    straddle = float(_crossing(centres, halves, [(a + b) / 2 for a, b in cuts]).mean())
    if straddle > rules["face_max_straddle"] or not all(low <= cw / max(ch, 1) <= high for cw, ch in shapes):
        return None
    confidence = min(s for _, s in kept) * (1 - straddle)
    cells = [(y, a, h, b - a) if turned else (a, y, b - a, h) for a, b in spans]
    return [Tile(cell, "face_split", confidence) for cell in cells]


def _between(
    frames: Frames, rect: Rect, left: numpy.ndarray, right: numpy.ndarray, settings: Settings
) -> tuple[int, int]:
    """Return where the tile of the faces `left` ends and that of `right` starts: a seam in the gap, else midway."""
    low = int(numpy.ceil((left[:, 0] + left[:, 2]).max()))
    high = int(numpy.floor((right[:, 0] - right[:, 2]).min()))
    seam = find_seam(frames, rect, (low, high), settings) if high - low > 1 else None
    if seam is not None:
        return seam.left, seam.right
    middle = round(float(numpy.median(left[:, 0]) + numpy.median(right[:, 0])) / 2)
    return middle, middle
