"""Worker of backend `opencv` of `video.tiles`: a `tiles` and a `layout` `intervals@3.0` wire form per `video@3.0`.

`handle` takes the settings in `params["backend_params"]["settings"]`. `cv2` loads with the face detector, `av` when a
container is first read. Under `"stub": True` the frame reader is the stub and no face is found.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy
from senselab_worker.fake import injected

from senselab.item_faults import per_item
from senselab.multimodal import frames as reader
from senselab.multimodal.frames import PyAvFrames, StubFrames, Timeline
from senselab.video.tasks.tiles import gutters
from senselab.video.tasks.tiles.gutters import Rect, Settings
from senselab.video.tasks.tiles.splits import FaceFinder, Faces, Frames, Tile, split
from senselab.video.tile_rows import BOX, LABEL_BOX, rows_wire

WORKER_MODULE = "senselab.video.tasks.tiles.opencv"
RULES = ("gutter", "aspect_split", "face_split", "whole_frame")
TILE_COLUMNS = {**dict.fromkeys((*BOX, *LABEL_BOX), "px"), "confidence": "1", **dict.fromkeys(RULES, "1")}
"""The columns of `tiles` and their units."""
LAYOUT_COLUMNS = {"n_tiles": "1", "samples": "1"}
CASCADE = "haarcascade_frontalface_default.xml"


def no_faces(frames: Frames, rect: Rect) -> Faces:  # noqa: ARG001 - a FaceFinder
    """Return no face in any frame: the stub's detector."""
    return [[] for _ in frames]


class HaarFaces:
    """OpenCV's frontal-face Haar cascade, from the files of its wheel."""

    def __init__(self) -> None:
        """Load the cascade.

        Raises:
            FileNotFoundError: the wheel holds no such cascade.
        """
        import cv2  # noqa: PLC0415 - loads with the detector

        path = Path(cv2.data.haarcascades) / CASCADE
        self._cascade = cv2.CascadeClassifier(str(path))
        if self._cascade.empty():
            raise FileNotFoundError(f"OpenCV {cv2.__version__} reads no cascade at {path}")

    def finder(self, settings: Settings) -> FaceFinder:
        """Return the finder that reads each rectangle scaled down to `face_width` pixels across."""
        import cv2  # noqa: PLC0415 - as above

        def find(frames: Frames, rect: Rect) -> Faces:
            x, y, w, h = rect
            scale = min(1.0, settings["face_width"] / w)
            size = (max(1, int(w * scale)), max(1, int(h * scale)))
            found = []
            for frame in frames:
                region = numpy.ascontiguousarray(frame[y : y + h, x : x + w])
                small = region if scale == 1 else cv2.resize(region, size, interpolation=cv2.INTER_AREA)
                boxes = self._cascade.detectMultiScale(
                    small, scaleFactor=settings["face_scale_step"], minNeighbors=settings["face_neighbours"]
                )
                found.append(
                    [(x + int(a / scale), y + int(b / scale), int(c / scale), int(d / scale)) for a, b, c, d in boxes]
                )
            return found

        return find


@dataclass(frozen=True)
class State:
    """A loaded backend: the frame reader and the face detector, None for the stub."""

    frames: StubFrames | PyAvFrames
    faces: HaarFaces | None


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`, which holds `device` or `"stub": True`, and may hold `array_dir`.

    Raises:
        ValueError: on an unknown key or a model.
    """
    return State(reader.load(init), None if init.get("stub") else HaarFaces())


def sampled(line: Timeline, count: int, margin: float) -> numpy.ndarray:
    """Return the distinct frames at or after `count` instants spread evenly, `margin` left out at each end."""
    instants = numpy.linspace(margin, 1 - margin, count) * line.end_ns
    found = numpy.searchsorted(line.times_ns, instants, side="left")
    return numpy.unique(numpy.minimum(found, line.times_ns.size - 1))


def _read(state: State, video: Mapping[str, Any], line: Timeline, indices: numpy.ndarray, width: int) -> Frames:
    """Return the gray frames at `indices`, scaled down to `width` pixels across."""
    held: list[numpy.ndarray] = []
    scale = min(1.0, width / state.frames.size(video)[0])
    state.frames.scan(
        video, line, indices, lambda _, pixels: held.append(pixels), layout="gray", scale=scale, sparse=True
    )
    return held


def tiles_of(
    samples: Frames, detailed: Frames, size: tuple[int, int], settings: Settings, faces_in: FaceFinder
) -> tuple[list[Tile], list[list[Rect]]]:
    """Return the tiles most of `samples` show, and the rectangles seen in each, in pixels of a frame of `size`.

    `samples` find the gutters and `detailed`, frames of a higher resolution, the tiles a gutter was missed between.
    With no tile found, the one tile is the whole frame.
    """
    small = samples[0].shape[::-1]
    large = detailed[0].shape[::-1]
    match = settings["match_iou"]
    found = [gutters.frame_layout(s, settings) for s in samples]
    coarse = gutters.modal_layout(found, small, settings)
    if not coarse:
        return [Tile((0, 0, *size), "whole_frame", 0.0)], [[] for _ in samples]
    members = [s for s, r in zip(samples, found, strict=True) if gutters.same_layout(r, coarse, match)]
    parents = [gutters.rescaled(r, small, size) for r in gutters.refined(members, coarse, settings)]
    children = [
        [t._replace(rect=gutters.rescaled(t.rect, large, size)) for t in split(detailed, inner, settings, faces_in)]
        for inner in (gutters.rescaled(p, size, large) for p in parents)
    ]
    seen = [
        _with_children([gutters.rescaled(r, small, size) for r in rects], parents, children, match) for rects in found
    ]
    tiles = {t.rect: t for held in children for t in held}
    return [_scored(tiles[r], seen, match) for r in gutters.reading_order(list(tiles))], seen


def _scored(tile: Tile, seen: Sequence[Sequence[Rect]], match: float) -> Tile:
    """Return `tile` with, for a confidence it has none of, the share of the layouts `seen` that hold it."""
    if tile.confidence is not None:
        return tile
    shown = [any(gutters.iou(r, tile.rect) >= match for r in rects) for rects in seen]
    return tile._replace(confidence=sum(shown) / len(shown))


def _with_children(
    rects: Sequence[Rect], parents: Sequence[Rect], children: Sequence[Sequence[Tile]], match: float
) -> list[Rect]:
    """Return `rects` with each that is a split parent replaced by its tiles, in reading order."""
    out: list[Rect] = []
    for rect in rects:
        of = (c for p, c in zip(parents, children, strict=True) if len(c) > 1 and gutters.iou(rect, p) >= match)
        held = next(of, None)
        out += [rect] if held is None else [t.rect for t in held]
    return gutters.reading_order(out)


def tile_values(tiles: Sequence[Tile], settings: Settings) -> list[list[float]]:
    """Return the row of `TILE_COLUMNS` of each tile."""
    rows = []
    for tile in tiles:
        box, label = (tile.rect, (0, 0, 0, 0))
        if tile.rule != "whole_frame":
            box, label = gutters.inside_border(tile.rect, settings)
        rows.append([*box, *label, tile.confidence or 0.0, *(float(tile.rule == r) for r in RULES)])
    return rows


def layout_rows(
    seen: Sequence[Sequence[Rect]], reference: Sequence[Rect], times_ns: Sequence[int], end_ns: int, match: float
) -> tuple[list[str], list[tuple[int, int]], list[list[float]]]:
    """Return the label, span and `LAYOUT_COLUMNS` of each run of samples `seen` at `times_ns` with one arrangement."""
    kinds = [gutters.kind_of(rects, reference, match) for rects in seen]
    heads = [0]
    for i in range(1, len(seen)):
        if kinds[i] != kinds[heads[-1]] or not gutters.same_layout(seen[i], seen[heads[-1]], match):
            heads.append(i)
    stops = [*heads[1:], len(seen)]
    bounds = [0, *(int(times_ns[i]) for i in heads[1:]), end_ns]
    return (
        [kinds[i] for i in heads],
        list(zip(bounds[:-1], bounds[1:], strict=True)),
        [[len(seen[a]), b - a] for a, b in zip(heads, stops, strict=True)],
    )


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"tiles": ..., "layout": ...}}` of wire forms per item, or its typed fault."""
    settings = params["backend_params"]["settings"]
    faces_in = no_faces if state.faces is None else state.faces.finder(settings["split"])

    def find(item: dict[str, Any]) -> dict[str, Any]:
        video = item["inputs"]["video"]
        line, size = state.frames.timeline(video), state.frames.size(video)
        at = sampled(line, settings["sample_frames"], settings["sample_margin"])
        few = at[numpy.unique(numpy.linspace(0, at.size - 1, settings["split"]["sample_frames"]).round().astype(int))]
        samples = _read(state, video, line, at, settings["analysis_width"])
        detailed = _read(state, video, line, few, settings["split"]["width"])
        tiles, seen = tiles_of(samples, detailed, size, settings, faces_in)
        clock, times = video["anchor"]["clock_id"], line.times_ns[at].tolist()
        labels, spans, runs = layout_rows(seen, [t.rect for t in tiles], times, line.end_ns, settings["match_iou"])
        spacing = max(1, round((times[-1] - times[0]) / (len(times) - 1))) if len(times) > 1 else line.end_ns
        whole = [(0, line.end_ns)] * len(tiles)
        names = [f"T{i}" for i in range(len(tiles))]
        return {
            "tiles": rows_wire(names, whole, TILE_COLUMNS, tile_values(tiles, settings), clock, line.step_ns),
            "layout": rows_wire(labels, spans, LAYOUT_COLUMNS, runs, clock, spacing),
        }

    return per_item(items, injected(params), find)
