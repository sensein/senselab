"""Worker of backend `lr-asd` of `video.active_speaker`: LR-ASD on tracked face boxes and the sound.

`load` takes the pinned file at a URL in `init["model"]`, or `"stub": True` for a network with fresh weights and
the stub frame reader; `handle` takes `box` and `longest_gap_s` in `params`. `torch`, `huggingface_hub` and `av`
load with the model. The resize is torch's bilinear interpolation without antialiasing, which the env already has;
the original uses `cv2.resize` bilinear, and the two agree up to rounding.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

import numpy
from senselab_worker.fake import injected
from senselab_worker.faults import ContentFault, UnsupportedInput
from senselab_worker.notes import validation
from senselab_worker.precision import check_module
from senselab_worker.units import NS_PER_S, frame_at

from senselab.item_faults import mono_check, per_item, wire_audio
from senselab.multimodal.frame_notes import noted
from senselab.multimodal.frames import PyAvFrames, StubFrames, fitted, rgb
from senselab.url_files import staged
from senselab.url_weights import url_weights
from senselab.video.tasks.active_speaker.features import crop_face, interpolate_boxes, mfcc, smoothed_track
from senselab.video.tasks.active_speaker.network import ActiveSpeakerNetwork, fill_from_state_dict, score_track
from senselab.video.tasks.active_speaker.settings import ActiveSpeakerSettings, packaged_settings
from senselab.video.tile_rows import box_columns, nearest, with_box

WORKER_MODULE = "senselab.video.tasks.active_speaker.lr_asd"
BACKEND = "lr-asd"
COLUMNS = {"speaking_score": "1"}
"""The column added to the rows and its unit."""
SHORT_PIECES = "rows_in_short_pieces"
"""The note's count of rows in pieces of fewer than 7 frames at 25 frames a second."""
SHORT_AUDIO = "rows_without_enough_audio"
"""The note's count of rows with no sound at their middle."""
MIN_INSTANTS = 7
"""The least number of 1/25 s instants of a piece the median filter over 13 frames leaves a box of size 0 under."""
RATE_HZ = 16_000
"""The sampling rate of the audio the model takes."""
_INIT_KEYS = frozenset({"stub", "model", "device", "dtype", "array_dir"})

Score = Callable[[numpy.ndarray, numpy.ndarray], numpy.ndarray]
"""Return one score per video frame of one piece, from its MFCC features and its crops."""


def resize(cut: numpy.ndarray, size: tuple[int, int]) -> numpy.ndarray:
    """Return `cut` resized to `(width, height)` of `size`, as `cv2.resize` bilinear would, up to rounding.

    Torch's bilinear interpolation without antialiasing is used, and the result is rounded to bytes.
    """
    import torch  # noqa: PLC0415 - loads with the model
    from torch.nn import functional  # noqa: PLC0415 - as above

    tensor = torch.from_numpy(numpy.ascontiguousarray(cut, dtype=numpy.float32))[None, None]
    resized = functional.interpolate(
        tensor, size=(size[1], size[0]), mode="bilinear", align_corners=False, antialias=False
    )
    held: numpy.ndarray = numpy.rint(numpy.clip(resized[0, 0].numpy(), 0, 255))
    return held.astype(numpy.uint8)


class _NetworkScorer:
    """The active-speaker network, scoring one piece from its MFCC features and its crops."""

    def __init__(self, model: Any, settings: ActiveSpeakerSettings) -> None:  # noqa: ANN401 - a torch module
        """Run `model` under `settings`."""
        self._model, self._settings = model, settings

    def __call__(self, audio_features: numpy.ndarray, crops: numpy.ndarray) -> numpy.ndarray:
        """Return `score_track` of `audio_features` and `crops`."""
        return score_track(self._model, audio_features, crops, settings=self._settings)


@dataclass(frozen=True)
class State:
    """A loaded backend: the scorer, and the frame reader."""

    score: Score
    frames: StubFrames | PyAvFrames


def _pinned(model: Mapping[str, Any], device: str, dtype: str) -> Score:
    """Return the scorer of the pinned file at a URL (`id`, `identity` its sha256), on `device` in `dtype`."""
    import torch  # noqa: PLC0415 - loads with the model

    path = staged(str(model["id"]), str(model["identity"]))
    held = torch.load(path, map_location="cpu", weights_only=True)
    built = fill_from_state_dict(ActiveSpeakerNetwork(), held)
    check_module(built, dtype, str(model["id"]))
    return _NetworkScorer(built.to(device).eval(), packaged_settings())


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`.

    `init` holds `model`, a file at a URL pinned by its sha256, `device` and `dtype`, or `"stub": True` for a
    network with fresh weights.

    Raises:
        ValueError: on an unknown key, a model that is not a URL pinned by its sha256, one without its `dtype`, or
            both `stub` and `model`.
        PrecisionMismatch: as `check_module`.
    """
    if unknown := sorted(init.keys() - _INIT_KEYS):
        raise ValueError(f"{BACKEND} init takes only {sorted(_INIT_KEYS)}, got {unknown}")
    if init.get("stub") and init.get("model") is None:
        import torch  # noqa: PLC0415 - loads with the model

        torch.manual_seed(0)
        return State(_NetworkScorer(ActiveSpeakerNetwork(), packaged_settings()), StubFrames())
    return State(_pinned(url_weights(init, BACKEND), str(init["device"]), str(init["dtype"])), PyAvFrames())


@dataclass
class _Piece:
    """One track between two gaps, to be scored as one: its rows, and its 1/25 s instants."""

    rows: list[int]
    """The rows of the piece, in time order, as positions in the input."""
    instants_ns: numpy.ndarray
    """The 1/25 s instant of each frame of the piece, in ns."""
    centers: tuple[numpy.ndarray, numpy.ndarray]
    """The median-filtered x and y of the box at each instant."""
    half: numpy.ndarray
    """The median-filtered half size of the box at each instant."""
    crops: list[numpy.ndarray | None] = field(default_factory=list)
    """The crop of each instant once the video has been read, in instant order."""


@dataclass(frozen=True)
class _FaceRows:
    """The times and boxes of every row, by position in the input."""

    starts: numpy.ndarray
    ends: numpy.ndarray
    boxes: numpy.ndarray


def _pieces(
    rows: list[int], held: _FaceRows, longest_gap_ns: int, period_ns: int, settings: ActiveSpeakerSettings
) -> list[_Piece]:
    """Return the pieces of one track's `rows`, in time order, split where a gap between rows exceeds the limit.

    A piece holds the 1/25 s instants from the first row's start to the last row's start, boxes filled in between
    the rows as `interpolate_boxes` does, with the size and center median filtered as `crop_track` does.
    """
    found: list[_Piece] = []
    start = 0
    for at in range(1, len(rows) + 1):
        if at == len(rows) or int(held.starts[rows[at]]) - int(held.ends[rows[at - 1]]) > longest_gap_ns:
            found.append(_piece(rows[start:at], held, period_ns, settings))
            start = at
    return found


def _piece(rows: list[int], held: _FaceRows, period_ns: int, settings: ActiveSpeakerSettings) -> _Piece:
    """Return the piece of `rows`, in time order, from its first row's start to its last row's start."""
    first = int(held.starts[rows[0]])
    detected: dict[int, numpy.ndarray] = {}
    for row in rows:
        index = round((int(held.starts[row]) - first) / period_ns)
        detected.setdefault(
            index,
            numpy.array(
                [
                    held.boxes[row, 0],
                    held.boxes[row, 1],
                    held.boxes[row, 0] + held.boxes[row, 2],
                    held.boxes[row, 1] + held.boxes[row, 3],
                ],
            ),
        )
    indices = sorted(detected)
    _, filled = interpolate_boxes(indices, numpy.array([detected[i] for i in indices]))
    x, y, half = smoothed_track(filled, median_kernel=settings.median_kernel)
    instants = first + numpy.arange(len(filled), dtype=numpy.int64) * period_ns
    return _Piece(rows, instants, (x, y), half, crops=[None] * len(filled))


def _read_crops(frames: StubFrames | PyAvFrames, video: Mapping[str, Any], pieces: list[_Piece]) -> None:
    """Fill `crops` of each piece in one pass over `video`, taking the frame nearest to each instant.

    Raises:
        ContentFault: a needed frame is not read.
    """
    line = frames.timeline(video)
    wanted: dict[int, list[tuple[_Piece, int]]] = {}
    for piece in pieces:
        for at, instant in enumerate(piece.instants_ns.tolist()):
            wanted.setdefault(int(nearest(numpy.array([instant]), line.times_ns)[0]), []).append((piece, at))
    size, last = frames.size(video), max(wanted)

    def see(index: int, _: int, frame: Any, __: Fraction) -> bool:  # noqa: ANN401 - a frame reader's `See`
        if index in wanted:
            pixels = rgb(fitted(frame, size))
            for piece, at in wanted[index]:
                piece.crops[at] = crop_face(
                    pixels,
                    (float(piece.centers[0][at]), float(piece.centers[1][at])),
                    float(piece.half[at]),
                    settings=packaged_settings(),
                    resize=resize,
                )
        return index < last

    frames.visit(video, see, line)
    if any(crop is None for piece in pieces for crop in piece.crops):
        raise ContentFault("the video ends before a frame a piece needs")


def _audio_of(samples: numpy.ndarray, piece: _Piece, period_ns: int) -> numpy.ndarray:
    """Return the sound from the piece's first instant to one period past its last, as far as there is sound."""
    start, end = frame_at(int(piece.instants_ns[0]), RATE_HZ), frame_at(int(piece.instants_ns[-1]) + period_ns, RATE_HZ)
    return samples[start:end]


def _score_piece(state: State, piece: _Piece, samples: numpy.ndarray, period_ns: int) -> numpy.ndarray:
    """Return a score for each instant of `piece` that the sound covers: none when it is too short for one."""
    audio = _audio_of(samples, piece, period_ns)
    features_of = mfcc(audio, settings=packaged_settings())
    return state.score(features_of, numpy.stack([crop for crop in piece.crops if crop is not None]))


def _parse_faces(faces: Mapping[str, Any], box: str | None) -> tuple[list[str], numpy.ndarray, _FaceRows]:
    """Return the names, values and times and boxes of `faces`, checking the box and the `track` column.

    Raises:
        UnsupportedInput: the rows have no box in pixels, no `track`, or a `speaking_score` already.
    """
    names, units = list(faces["value_names"]), list(faces["value_units"])
    _, at = box_columns(names, units, box)
    if units[at[0]] != "px":
        raise UnsupportedInput(f"the box is in {units[at[0]]!r}, and a speaking score is read in pixels, 'px'")
    if "speaking_score" in names:
        raise UnsupportedInput("the rows have the column 'speaking_score' already: give the rows of a finder")
    if "track" not in names:
        raise UnsupportedInput("the rows have no column 'track': give the rows of `video.track`")
    values = numpy.asarray(faces["values"], dtype=numpy.float64).reshape(-1, len(names))
    held = _FaceRows(numpy.asarray(faces["start_ns"]), numpy.asarray(faces["end_ns"]), values[:, at])
    return names, values, held


@dataclass
class _Job:
    """What scoring a set of pieces needs, beside the pieces and their rows."""

    state: State
    video: Mapping[str, Any]
    samples: numpy.ndarray
    period_ns: int
    scores: numpy.ndarray


def _score_pieces(job: _Job, pieces: list[_Piece], held: _FaceRows) -> dict[str, int]:
    """Fill `job.scores` for the rows of `pieces`, reading the video once, and return what was counted.

    Rows of pieces of fewer than `MIN_INSTANTS` instants, and rows with no sound at their middle, stay NaN and are
    counted; each other row takes the score of the instant nearest to its middle.
    """
    counts = {SHORT_PIECES: 0, SHORT_AUDIO: 0}
    sound_ends_ns = job.samples.size * NS_PER_S // RATE_HZ
    scoreable = []
    for piece in pieces:
        if len(piece.instants_ns) < MIN_INSTANTS:
            counts[SHORT_PIECES] += len(piece.rows)
        elif not _audio_of(job.samples, piece, job.period_ns).size:
            counts[SHORT_AUDIO] += len(piece.rows)
        else:
            scoreable.append(piece)
    if scoreable:
        _read_crops(job.state.frames, job.video, scoreable)
        for piece in scoreable:
            found = _score_piece(job.state, piece, job.samples, job.period_ns)
            rows = numpy.array(piece.rows)
            middles = held.starts[rows] + (held.ends[rows] - held.starts[rows]) // 2
            heard = middles < sound_ends_ns if len(found) else numpy.zeros(len(rows), dtype=bool)
            counts[SHORT_AUDIO] += int((~heard).sum())
            if heard.any():
                job.scores[rows[heard]] = found[nearest(middles[heard], piece.instants_ns[: len(found)])]
    return counts


def _speaking(state: State, item: dict[str, Any], params: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, int]]:
    """Return the wire form of `item`'s faces with `speaking_score` added, and what was counted.

    Raises:
        ContentFault: the audio is not mono at 16 kHz, or the video ends before a frame a piece needs.
        UnsupportedInput: as `_parse_faces`.
    """
    samples, _ = mono_check(*wire_audio(item["inputs"]["audio"]), RATE_HZ, BACKEND)
    faces = item["inputs"]["faces"]
    names, values, held = _parse_faces(faces, params.get("box"))
    scores = numpy.full(len(values), numpy.nan)
    counts = {SHORT_PIECES: 0, SHORT_AUDIO: 0}
    if not len(values):
        return _added(faces, values, scores), counts
    settings, period_ns = packaged_settings(), round(NS_PER_S / packaged_settings().video_fps)
    groups: dict[float, list[int]] = {}
    for row in numpy.flatnonzero(numpy.isfinite(values[:, names.index("track")]) & with_box(held.boxes)).tolist():
        groups.setdefault(float(values[row, names.index("track")]), []).append(row)
    pieces = [
        piece
        for rows in groups.values()
        for piece in _pieces(
            sorted(rows, key=lambda r: (int(held.starts[r]), r)),
            held,
            round(float(params["longest_gap_s"]) * NS_PER_S),
            period_ns,
            settings,
        )
    ]
    job = _Job(state, item["inputs"]["video"], samples, period_ns, scores)
    counts = _score_pieces(job, pieces, held)
    return _added(faces, values, scores), counts


def _added(faces: Mapping[str, Any], values: numpy.ndarray, scores: numpy.ndarray) -> dict[str, Any]:
    """Return `faces` with `speaking_score` added, in its columns' order."""
    return {
        **faces,
        "value_names": [*faces["value_names"], "speaking_score"],
        "value_units": [*faces["value_units"], "1"],
        "values": numpy.column_stack([values, scores]),
    }


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"speaking": <intervals@3.0 wire form>}}` per item with its note, or its typed fault."""
    notes: dict[str, dict[str, Any]] = {}

    def measure(item: dict[str, Any]) -> dict[str, Any]:
        wire, counts = _speaking(state, item, params)
        notes[item["id"]] = validation(BACKEND, counts)
        return {"speaking": wire}

    return noted(items, per_item(items, injected(params), measure, ("speaking",)), notes)
