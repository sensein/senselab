"""Worker of backend `pyav` of `video.frame_metrics`: the measures of a `video@3.0` item's frames, or its fault.

`load` takes `{"stub": True}` for the stub frame reader or `{}` for PyAV. Frames are measured one at a time as the
video is decoded. Imports are stdlib, numpy, `senselab_worker` and the frame reader; `av` loads when a container is
first read.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

import numpy
from senselab_worker.fake import injected
from senselab_worker.faults import ContentFault

from senselab.item_faults import NOT_REQUESTED, per_item
from senselab.multimodal.frame_notes import all_frames, noted, read_note
from senselab.multimodal.frames import PyAvFrames, StubFrames, at_rate, load, rgb
from senselab.video.tasks.rows import rows_wire

__all__ = ["WORKER_MODULE", "handle", "load"]
WORKER_MODULE = "senselab.video.tasks.frame_metrics.pyav"
BACKEND = "pyav"
FULL_SCALE = 255.0  # invariant: the largest value of an 8-bit channel
LUMA = numpy.array([0.299, 0.587, 0.114], dtype=numpy.float32)
"""The BT.601 weights of red, green and blue."""
MEAN_WEIGHT = 0.3  # invariant: the weight of the mean chroma in Hasler and Suesstrunk's colourfulness
COLUMNS = tuple(
    (name, "1")
    for name in (
        "brightness",
        "contrast",
        "laplacian_variance",
        "colourfulness",
        "near_black_fraction",
        "bar_fraction",
        "near_black_fraction_inside_bars",
    )
)
TILE_COLUMNS = (("near_black_fraction", "1"), ("camera_off", "1"))

Box = tuple[int, int, int, int]
"""`(x, y, width, height)` in pixels."""


def luma_of(image: numpy.ndarray) -> numpy.ndarray:
    """Return the float32 luma, 0 to 255, of an RGB `uint8` image."""
    r, g, b = (image[..., i].astype(numpy.float32) * LUMA[i] for i in range(3))
    return numpy.asarray(r + g + b)


def laplacian_variance(luma: numpy.ndarray) -> float:
    """Return the variance of the 4-neighbour Laplacian of `luma` rounded to 8 bits, its edges mirrored."""
    x = numpy.pad(numpy.clip(numpy.rint(luma), 0, FULL_SCALE), 1, mode="reflect").astype(numpy.float64)
    centre = x[1:-1, 1:-1]
    return float((x[:-2, 1:-1] + x[2:, 1:-1] + x[1:-1, :-2] + x[1:-1, 2:] - 4 * centre).var())


def colourfulness(image: numpy.ndarray) -> float:
    """Return Hasler and Suesstrunk's (2003) colourfulness of an RGB `uint8` image, 0 for a grey one."""
    r, g, b = (image[..., i].astype(numpy.float64) for i in range(3))
    rg, yb = r - g, (r + g) / 2 - b
    spread = numpy.hypot(rg.std(), yb.std())
    return float(spread + MEAN_WEIGHT * numpy.hypot(rg.mean(), yb.mean()))


def near_black_fraction(luma: numpy.ndarray, rule: Mapping[str, Any]) -> float:
    """Return the fraction of `luma`'s whole blocks that are dark and flat by `rule`, NaN when it holds no block."""
    block = int(rule["block"])
    rows, columns = luma.shape[0] // block, luma.shape[1] // block
    if not rows or not columns:
        return float("nan")
    blocks = luma[: rows * block, : columns * block].reshape(rows, block, columns, block)
    dark = (blocks.mean(axis=(1, 3)) <= rule["max_mean"]) & (blocks.std(axis=(1, 3)) <= rule["max_std"])
    return float(dark.mean())


def _dark_run(lines: numpy.ndarray, rule: Mapping[str, Any]) -> tuple[int, int]:
    """Return how many rows of `lines` from the first, and from the last, are bars by `rule`: a centred pair or none."""
    bright = numpy.flatnonzero((lines.mean(axis=1) > rule["max_mean"]) | (lines.std(axis=1) > rule["max_std"]))
    if not bright.size:
        return 0, 0
    length = lines.shape[0]
    first, last = int(bright[0]), length - 1 - int(bright[-1])
    centred = min(first, last) > 0 and abs(first - last) <= rule["symmetry_tolerance"] * length
    return (first, last) if centred and first + last <= rule["max_fraction"] * length else (0, 0)


def inside_bars(luma: numpy.ndarray, rule: Mapping[str, Any]) -> numpy.ndarray:
    """Return the part of `luma` inside its bars: full-width rows, then full-height columns of the rows left.

    Bars are removed only as a centred pair, so a dark tile at one edge, or a dark frame, keeps its area.
    """
    top, bottom = _dark_run(luma, rule)
    inner = luma[top : luma.shape[0] - bottom]
    left, right = _dark_run(inner.T, rule)
    return inner[:, left : luma.shape[1] - right]


def measures(image: numpy.ndarray, params: Mapping[str, Any]) -> list[float]:
    """Return the values of `COLUMNS` for one RGB image."""
    luma = luma_of(image)
    content = inside_bars(luma, params["bars"])
    return [
        float(luma.mean()) / FULL_SCALE,
        float(luma.std()) / FULL_SCALE,
        laplacian_variance(luma),
        colourfulness(image),
        near_black_fraction(luma, params["near_black"]),
        1.0 - content.size / luma.size,
        near_black_fraction(content, params["near_black"]),
    ]


def scaled(box: Sequence[int], source: tuple[int, int], shape: tuple[int, ...]) -> Box:
    """Return `box`, in pixels of a `source` (width, height), in pixels of an image of `shape`.

    Raises:
        ContentFault: if the box leaves the frame.
    """
    x, y, width, height = box
    if x + width > source[0] or y + height > source[1]:
        raise ContentFault(f"tile {list(box)} leaves the {source[0]}x{source[1]} px frame")
    sx, sy = shape[1] / source[0], shape[0] / source[1]
    return round(x * sx), round(y * sy), round(width * sx), round(height * sy)


def tile_measures(luma: numpy.ndarray, box: Box, params: Mapping[str, Any]) -> list[float]:
    """Return the values of `TILE_COLUMNS` for the part of `luma` in `box`."""
    x, y, width, height = box
    dark = near_black_fraction(luma[y : y + height, x : x + width], params["near_black"])
    if numpy.isnan(dark):
        return [dark, dark]
    return [dark, float(dark >= params["camera_off"]["tile_min_near_black"])]


@dataclass
class Measurer:
    """Measures the frames of `wanted` (None: all) shown to `see`: `frames` their indices, `rows` and `tiles` values."""

    params: Mapping[str, Any]
    wanted: frozenset[int] | None
    frames: list[int] = field(default_factory=list)
    rows: list[list[float]] = field(default_factory=list)
    tiles: list[list[float]] = field(default_factory=list)

    def see(self, index: int, t_ns: int, frame: Any, early_ns: Fraction) -> bool:  # noqa: ANN401, ARG002 - a frame reader's `See`
        """Measure the frame when it is one of the taken."""
        if self.wanted is None or index in self.wanted:
            image = rgb(frame, self.params["long_side_px"])
            self.frames.append(index)
            self.rows.append(measures(image, self.params))
            if self.params["tiles"]:
                luma, source = luma_of(image), (frame.width, frame.height)
                for box in self.params["tiles"]:
                    self.tiles.append(tile_measures(luma, scaled(box, source, image.shape), self.params))
        return True


def handle(state: StubFrames | PyAvFrames, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"measures": <intervals@3.0>, "tiles": <intervals@3.0 or absent@1.0>}}` per item.

    `params` holds the task's params; the backend takes no param. An item that fails is its typed fault.
    An item's note counts the instants without a frame of their own (`frames.counted`) and the time covered.

    Raises:
        ValueError: on a backend param.
    """
    if params.get("backend_params"):
        raise ValueError(f"pyav takes no backend params, got {sorted(params['backend_params'])}")
    n_tiles = len(params["tiles"])
    notes: dict[str, dict[str, Any]] = {}

    def measure(item: dict[str, Any]) -> dict[str, Any]:
        video = item["inputs"]["video"]
        fps = None if params["fps"] is None else Fraction(params["fps"])
        read = None if fps is None else state.timeline(video)
        chosen = None if read is None or fps is None else at_rate(read, fps)
        found = Measurer(params, None if chosen is None else frozenset(chosen.frames.tolist()))
        line = state.visit(video, found.see, read)
        notes[item["id"]] = read_note(BACKEND, line, chosen or all_frames(line), fps)
        ends = numpy.append(line.times_ns[1:], line.end_ns)
        taken = numpy.array(found.frames, dtype=numpy.int64)
        starts, stops = line.times_ns[taken], ends[taken]
        clock, step = video["anchor"]["clock_id"], line.step_ns
        tiles = NOT_REQUESTED
        if n_tiles:
            tiles = rows_wire(
                numpy.repeat(starts, n_tiles).tolist(),
                numpy.repeat(stops, n_tiles).tolist(),
                numpy.tile(numpy.arange(n_tiles, dtype=numpy.int64), taken.size),
                clock,
                step,
                TILE_COLUMNS,
                found.tiles,
            )
        order = numpy.arange(taken.size, dtype=numpy.int64)
        wire = rows_wire(starts.tolist(), stops.tolist(), order, clock, step, COLUMNS, found.rows)
        return {"measures": wire, "tiles": tiles}

    return noted(items, per_item(items, injected(params), measure, ("measures", "tiles")), notes)
