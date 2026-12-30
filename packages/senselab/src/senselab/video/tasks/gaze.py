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

from senselab.signal.tasks import series

WORKER_MODULE = "senselab.video.tasks.gaze"
READS = ("head_pitch", "head_yaw", "eye_horizontal", "eye_vertical")
"""The columns of `faces` the gaze is made from."""
READ_UNITS = ("deg", "deg", "1", "1")
"""The unit of each of `READS`."""
KEPT = ("n_faces", "face_x", "face_y", "face_width", "face_height")
"""The columns of `faces` that say which face a row is, kept in the gaze when they are there."""
_SETTINGS_FILE = "video/data/gaze.yaml"
_SETTINGS: dict[str, Any] = load_yaml(resources.files("senselab").joinpath(_SETTINGS_FILE), "gaze.yaml")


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
        description="The share of the head's angle that adds to the eye's in the gaze; None: the packaged value.",
        examples=[0.662],
    )


@task(
    name="video.gaze",
    version="4",
    kind="transform",
    data_sources=(_SETTINGS_FILE,),
    input_forms={"faces": "senselab.video.tasks.forms:posed"},
)
class Gaze:
    """Estimate where each face looks, from head pose and iris offset, against the line from the face to the camera.

    `faces` is the output of `video.face_landmarks`. `gaze` has the same rows, with `gaze_pitch` (up), `gaze_yaw` (to
    the person's right) and `gaze_off_camera`, the angle between the gaze and the camera, all in degrees. A look at
    the camera is 0, wherever in the picture the face is. A row with no face, or with no head pose, has no gaze (NaN).
    `n_faces` and the face's box are kept from `faces`, when it has them, to tell rows of one tile apart.

    `gaze_pitch` is `head_gain` times `head_pitch`, less `eye_gain_deg` times `eye_vertical` above
    `eye_vertical_neutral`; `gaze_yaw` is `head_gain` times `head_yaw`, less `eye_gain_deg` times `eye_horizontal`.
    The three constants are made of published measures of the eye and eyelids, not fitted or set to a person.
    `benchmarks/fit_gaze_constants.py` of the repository fits them to pictures of your own with known directions.

    A limit in degrees is a pipeline's, such as `gaze_off_camera < 10`. For one person in one place, the distance from
    that person's own median `gaze_pitch` and `gaze_yaw` over known looks removes much of the error.

    On 1,792 pictures of 15 adults at their laptops (MPIIFaceGaze), whose gaze was known, the angle between this
    estimate and the true gaze was 6.8 degrees in the median and 12.6 at the 90th percentile. To answer that everyone
    looks at the camera was off by 14.8 and 23.1.

    Limit: gaze up and down is weak: it changed by about a quarter of the true change on those pictures, and gaze to
    the sides by about two thirds. On rendered faces of 3 to 75 years the error was 11.9 and 22.9 degrees, the gaze
    read too low by 8. No pictures of real children with known gazes were available.

    Each tile is one camera's picture, and each person looks at a screen of their own: do not conclude from the angles
    that two people look at each other. With a camera above the screen, looking at the screen reads as looking down.
    A tile can show several faces: keep the rows of one person by the face's box. It runs no model.
    """

    inputs = {"faces": Intervals}
    outputs = {"gaze": Intervals}
    Params = GazeParams


@series.host_backend(
    "video.gaze", WORKER_MODULE, version="4", requirements=("numpy", "pyyaml"), data_sources=(_SETTINGS_FILE,)
)
class Numpy:
    """The sum of head and eye angles in numpy."""


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def gaze_of(faces: Intervals, params: GazeParams) -> Intervals:
    """Return the gaze of each row of `faces`.

    Raises:
        ContentFault: `faces` lacks a column of `READS`.
    """
    missing = [n for n in READS if n not in faces.value_names]
    if missing or faces.values is None:
        raise ContentFault(f"the faces lack {', '.join(missing or READS)}; they come from video.face_landmarks")
    gain, neutral, head = (
        _SETTINGS[name] if getattr(params, name) is None else getattr(params, name)
        for name in ("eye_gain_deg", "eye_vertical_neutral", "head_gain")
    )
    head_pitch, head_yaw, across, down = (faces.values[:, faces.value_names.index(n)] for n in READS)
    pitch = head * head_pitch - gain * (down - neutral)
    yaw = head * head_yaw - gain * across
    cosine = numpy.cos(numpy.radians(pitch)) * numpy.cos(numpy.radians(yaw))
    off = numpy.degrees(numpy.arccos(numpy.clip(cosine, -1, 1)))
    kept = [faces.value_names.index(n) for n in KEPT if n in faces.value_names]
    return Intervals(
        start_ns=faces.start_ns,
        end_ns=faces.end_ns,
        label=faces.label,
        clock_id=faces.clock_id,
        time_step_ns=faces.time_step_ns,
        value_names=("gaze_pitch", "gaze_yaw", "gaze_off_camera", *(faces.value_names[i] for i in kept)),
        value_units=("deg", "deg", "deg", *(faces.value_units[i] for i in kept)),
        values=numpy.column_stack([pitch, yaw, off, faces.values[:, kept]]),
    )


def _work(inputs: Mapping[str, Any], params: GazeParams) -> dict[str, Any]:
    return {"gaze": gaze_of(series.series_of(inputs["faces"]), params)}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"gaze": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, GazeParams, _work)
