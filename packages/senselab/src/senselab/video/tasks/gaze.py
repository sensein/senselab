"""`video.gaze`: where each face of `video.face_landmarks` looks, from its head pose and the place of the iris.

The backend `numpy` and its worker (`load`, `handle`) are this module. It runs no model, so changing a param never
reruns the landmarks.
"""

from collections.abc import Mapping
from importlib import resources
from typing import Any

import numpy
from pydantic import Field
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.results import Intervals
from senselab_core.runtime.config import load_yaml
from senselab_worker.faults import ContentFault
from senselab_worker.notes import validation

from senselab.signal.tasks import series

WORKER_MODULE = "senselab.video.tasks.gaze"
READS = ("head_pitch", "head_yaw", "head_roll", "eye_horizontal", "eye_vertical")
"""The columns of `faces` the gaze is made from."""
READ_UNITS = ("deg", "deg", "deg", "1", "1")
"""The unit of each of `READS`."""
KEPT = ("n_faces", "face_x", "face_y", "face_width", "face_height")
"""The columns of `faces` that say which face a row is, kept in the gaze when they are there."""
BLINKS = ("eyeBlinkLeft", "eyeBlinkRight")
"""The blink scores of `faces`, kept too: the gaze of a closed eye means nothing."""
BEYOND = "faces_beyond_range"
"""The note's count: the faces given no gaze for a head turned too far, or eyes read as looking 90 degrees or more."""
_SETTINGS_FILE = "video/data/gaze.yaml"
SETTINGS: dict[str, Any] = load_yaml(resources.files("senselab").joinpath(_SETTINGS_FILE), "gaze.yaml")


class GazeParams(TaskParams):
    """Params of `video.gaze`, each the packaged value when None."""

    eye_gain_deg: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="Degrees the eye turns per eye width that the iris moves; None: the packaged value.",
        examples=[141.6],
    )
    eye_vertical_neutral: float | None = Field(
        default=None,
        allow_inf_nan=False,
        description="`eye_vertical` of a level gaze, in eye widths; None: the packaged value.",
        examples=[-0.107],
    )
    head_gain: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="The share of the head's forward direction in the gaze; None: the packaged value.",
        examples=[0.662],
    )
    max_head_turn_deg: float | None = Field(
        default=None,
        gt=0,
        le=90,  # invariant: a head turned further shows no eye
        allow_inf_nan=False,
        description="Degrees from the line to the camera, yaw and pitch together, past which a head has no gaze "
        "(NaN); None: the packaged value.",
        examples=[45],
    )


@task(
    name="video.gaze",
    version="6",
    kind="transform",
    data_sources=(_SETTINGS_FILE,),
    input_forms={"faces": "senselab.video.tasks.forms:posed"},
    other_counts={BEYOND: "faces given no gaze, their head turned too far or their eyes read as past sideways"},
)
class Gaze:
    """Estimate where each face looks, from head pose and iris offset, against the line from the face to the camera.

    `faces` is the output of `video.face_landmarks`. `gaze` has the same rows, with `gaze_pitch` (up), `gaze_yaw` (to
    the person's right) and `gaze_off_camera`, the angle between the gaze and the camera, all in degrees. A look at
    the camera is 0, wherever in the picture the face is. A row with no face, or with no head pose, has no gaze (NaN).
    `n_faces` and the face's box are kept from `faces`, when it has them, to tell rows of one tile apart.

    The gaze's parts to the picture's right and up are the iris's offset, `eye_horizontal` along and `eye_vertical`
    less `eye_vertical_neutral` across the head's line of the eye corners, times `eye_gain_deg` in radians, plus
    `head_gain` times those parts of the head's forward direction. A head turned more than `max_head_turn_deg` from
    the camera, or an offset that reads as a gaze past sideways, gives no gaze (NaN), and the result's record counts
    it (`faces_beyond_range`); a share of time over the other rows leaves such faces out. The blink scores are kept.
    The three constants are made of published measures of the eye and eyelids, not fitted or set to a person.
    `benchmarks/fit_gaze_constants.py` of the repository fits them to pictures of your own with known directions.

    A limit in degrees is a pipeline's, such as `gaze_off_camera < 10`. For one person in one place, the distance from
    that person's own median `gaze_pitch` and `gaze_yaw` over known looks removes much of the error.

    Limit: the accuracy and the limits are on the task's page (`video.gaze`).

    Each tile is one camera's picture, and each person looks at a screen of their own: do not conclude from the angles
    that two people look at each other. With a camera above the screen, looking at the screen reads as looking down.
    A tile can show several faces: keep the rows of one person by the face's box. It runs no model.
    """

    inputs = {"faces": Intervals}
    outputs = {"gaze": Intervals}
    Params = GazeParams


@series.host_backend(
    "video.gaze", WORKER_MODULE, version="6", requirements=("numpy", "pyyaml"), data_sources=(_SETTINGS_FILE,)
)
class Numpy:
    """The gaze of head pose and iris offset in numpy."""


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def terms(
    head_pitch: numpy.ndarray,
    head_yaw: numpy.ndarray,
    head_roll: numpy.ndarray,
    along: numpy.ndarray,
    across: numpy.ndarray,
) -> numpy.ndarray:
    """Return `(n, 2, 3)`: what multiplies `k`, `k * neutral` and `head_gain` in the gaze's parts right and up.

    The gaze is a unit vector with x to the picture's right, y up and z toward the camera, and `k` is `eye_gain_deg`
    in radians. The parts are those of the head's line of the eye corners, its up and its forward direction.
    """
    p, y, r = numpy.radians((head_pitch, head_yaw, head_roll))
    corners = numpy.stack(
        [numpy.cos(y) * numpy.cos(r) + numpy.sin(y) * numpy.sin(p) * numpy.sin(r), numpy.cos(p) * numpy.sin(r)], -1
    )
    up = numpy.stack(
        [numpy.sin(y) * numpy.sin(p) * numpy.cos(r) - numpy.cos(y) * numpy.sin(r), numpy.cos(p) * numpy.cos(r)], -1
    )
    front = numpy.stack([-numpy.sin(y) * numpy.cos(p), numpy.sin(p)], -1)
    perp = numpy.stack([corners[..., 1], -corners[..., 0]], -1)
    iris = along[..., None] * corners + across[..., None] * perp
    return numpy.stack([iris, up, front], -1)


def within(head_pitch: numpy.ndarray, head_yaw: numpy.ndarray, max_deg: float) -> numpy.ndarray:
    """Return which rows' head is turned no further than `max_deg` from the camera."""
    cosine = numpy.cos(numpy.radians(head_pitch)) * numpy.cos(numpy.radians(head_yaw))
    return numpy.asarray(cosine >= numpy.cos(numpy.radians(max_deg)), dtype=bool)


def _looks(faces: Intervals, params: GazeParams) -> tuple[numpy.ndarray, numpy.ndarray, int]:
    """Return the pitch and yaw of each row of `faces`, and how many measured faces were given none."""
    missing = [n for n in READS if n not in faces.value_names]
    if missing or faces.values is None:
        raise ContentFault(f"the faces lack {', '.join(missing or READS)}; they come from video.face_landmarks")
    gain, neutral, head, limit = (
        SETTINGS[name] if getattr(params, name) is None else getattr(params, name)
        for name in ("eye_gain_deg", "eye_vertical_neutral", "head_gain", "max_head_turn_deg")
    )
    measured = [faces.values[:, faces.value_names.index(n)] for n in READS]
    k = numpy.radians(gain)
    right, up = (terms(*measured) @ (k, k * neutral, head)).T
    ahead = 1 - right**2 - up**2
    seen = numpy.isfinite(ahead)
    given = within(measured[0], measured[1], limit) & (ahead > 0)
    right, up, ahead = (numpy.where(given, v, numpy.nan) for v in (right, up, ahead))
    pitch = numpy.degrees(numpy.arcsin(up))
    yaw = numpy.degrees(numpy.arctan2(-right, numpy.sqrt(ahead)))
    return pitch, yaw, int((seen & ~given).sum())


def _gazed(faces: Intervals, params: GazeParams) -> tuple[Intervals, int]:
    """Return the gaze of each row of `faces`, and how many measured faces were given none."""
    pitch, yaw, beyond = _looks(faces, params)
    cosine = numpy.cos(numpy.radians(pitch)) * numpy.cos(numpy.radians(yaw))
    off = numpy.degrees(numpy.arccos(numpy.clip(cosine, -1, 1)))
    assert faces.values is not None  # `_looks` refused faces with no values
    kept = [faces.value_names.index(n) for n in (*KEPT, *BLINKS) if n in faces.value_names]
    gaze = Intervals(
        start_ns=faces.start_ns,
        end_ns=faces.end_ns,
        label=faces.label,
        clock_id=faces.clock_id,
        time_step_ns=faces.time_step_ns,
        value_names=("gaze_pitch", "gaze_yaw", "gaze_off_camera", *(faces.value_names[i] for i in kept)),
        value_units=("deg", "deg", "deg", *(faces.value_units[i] for i in kept)),
        values=numpy.column_stack([pitch, yaw, off, faces.values[:, kept]]),
    )
    return gaze, beyond


def gaze_of(faces: Intervals, params: GazeParams) -> Intervals:
    """Return the gaze of each row of `faces`.

    Raises:
        ContentFault: `faces` lacks a column of `READS`.
    """
    return _gazed(faces, params)[0]


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"gaze": <wire form>}}` per item, or its error."""
    made: list[Intervals] = []

    def notes(inputs: Mapping[str, Any], given: GazeParams) -> list[dict[str, Any]]:
        gaze, beyond = _gazed(series.series_of(inputs["faces"]), given)
        made[:] = [gaze]
        return [validation("numpy", {BEYOND: beyond})] if beyond else []

    return series.run_items(items, params, GazeParams, lambda _inputs, _given: {"gaze": made.pop()}, notes)
