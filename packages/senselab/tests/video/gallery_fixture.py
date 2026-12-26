"""Synthetic gallery-view frames of the `video.tiles` tests, shared with the script that records what 1.x finds."""

from pathlib import Path
from typing import Any, NamedTuple

import numpy
import pytest

CANVAS = 26
BLACK = 0
FRAMES = 6
WIDTH, HEIGHT = 1920, 1080
Rect = tuple[int, int, int, int]


class Case(NamedTuple):
    """A synthetic call: its tiles, their mean gray levels, the rows between the bars, and the faces of each frame."""

    rects: list[Rect]
    means: tuple[int, ...]
    bars: tuple[int, int] = (0, HEIGHT)
    faces: tuple[Rect, ...] = ()


def _row(  # noqa: PLR0913 - where the tiles of one row are
    gutter: int, count: int, width: int, top: int, height: int, left: int = 0
) -> list[Rect]:
    return [(left + i * (width + gutter), top, width, height) for i in range(count)]


GRID = [(x, y, 958, 538) for y in (0, 539) for x in (0, 959)]
CASES: dict[str, Case] = {
    "gallery-pair": Case([(12, 277, 940, 526), (968, 277, 940, 526)], (90, 150)),
    "pair-1px": Case(_row(1, 2, 953, 277, 526, 7), (90, 150), (277, 803)),
    "pair-4px-same-mean": Case(_row(4, 2, 953, 277, 526, 7), (120, 120), (277, 803)),
    "pair-no-seam": Case(_row(0, 2, 953, 277, 526, 7), (120, 120), (277, 803)),
    "pair-no-seam-faces": Case(
        _row(0, 2, 953, 277, 526, 7), (120, 120), (277, 803), ((380, 420, 150, 150), (1360, 430, 140, 140))
    ),
    "two-by-two": Case(GRID, (80, 140, 110, 170)),
    "row-of-three": Case(_row(2, 3, 638, 360, 360), (80, 140, 110), (360, 720)),
    "three-two-over-one": Case([(12, 12, 936, 516), (972, 12, 936, 516), (492, 552, 936, 516)], (90, 120, 150)),
    "one-speaker": Case([(0, 140, 1440, 810)], (120,), (140, 950), ((880, 400, 160, 160),)),
    "face-groups": Case([(0, 100, 1600, 520)], (120,), (100, 620), ((300, 300, 100, 100), (1100, 300, 100, 100))),
}
"""The synthetic calls, by name."""


def frame(case: Case, seed: int) -> numpy.ndarray:
    """Return one gray frame of `case`: black bars, the canvas, noisy tiles, and a blur like a codec's."""
    rng = numpy.random.default_rng(seed)
    out = numpy.full((HEIGHT, WIDTH), CANVAS, dtype=numpy.uint8)
    out[: case.bars[0]] = BLACK
    out[case.bars[1] :] = BLACK
    for (x, y, w, h), mean in zip(case.rects, case.means, strict=True):
        out[y : y + h, x : x + w] = numpy.clip(rng.normal(mean, 30, (h, w)), 0, 255).astype(numpy.uint8)
    blurred = out.astype(numpy.float32)
    for axis in (0, 1):
        blurred = 0.25 * numpy.roll(blurred, 1, axis) + 0.5 * blurred + 0.25 * numpy.roll(blurred, -1, axis)
    return blurred.round().astype(numpy.uint8)


def frames(name: str) -> tuple[list[numpy.ndarray], list[numpy.ndarray]]:
    """Return the frames of case `name` at half and at full resolution."""
    full = [frame(CASES[name], seed) for seed in range(FRAMES)]
    return [f.reshape(HEIGHT // 2, 2, WIDTH // 2, 2).mean(axis=(1, 3)).astype(numpy.uint8) for f in full], full


def finder(name: str) -> Any:  # noqa: ANN401 - a face finder of either version
    """Return the face finder that gives the faces of case `name` in every frame."""
    return lambda held, _: [list(CASES[name].faces) for _ in held]


def write_video(path: Path, images: list[numpy.ndarray], fps: int) -> Path:
    """Encode gray frames as MPEG-4 with PyAV, and return `path`."""
    av = pytest.importorskip("av")

    with av.open(str(path), mode="w") as container:
        stream: Any = container.add_stream("mpeg4", rate=fps)
        context = stream.codec_context
        context.height, context.width = images[0].shape
        context.pix_fmt, context.bit_rate = "yuv420p", 8_000_000
        for image in images:
            rgb = numpy.repeat(image[..., None], 3, axis=2)
            container.mux(stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")))
        container.mux(stream.encode())
    return path
