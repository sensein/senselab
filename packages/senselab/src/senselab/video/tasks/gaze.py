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
_SETTINGS_FILE = "video/data/gaze.yaml"
_SETTINGS: dict[str, Any] = load_yaml(resources.files("senselab").joinpath(_SETTINGS_FILE), "gaze.yaml")


class GazeParams(TaskParams):
    """Params of `video.gaze`, each the packaged value when None."""

    eye_gain_deg: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="Degrees the eye turns per eye width that the iris moves; None: the packaged value.",
        examples=[60.0],
    )
    eye_vertical_neutral: float | None = Field(
        default=None,
        allow_inf_nan=False,
        description="`eye_vertical` of a level gaze, in eye widths; None: the packaged value.",
        examples=[-0.1],
    )
    sigma_deg: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="The width in degrees of the score `toward_camera`; None: the packaged value.",
        examples=[10.0],
    )


@task(
    name="video.gaze",
    version="1",
    kind="transform",
    data_sources=(_SETTINGS_FILE,),
    input_forms={"faces": "senselab.video.tasks.forms:posed"},
)
class Gaze:
    """Estimate where each face looks, from head pose and iris offset, and score how near that is to the camera.

    `faces` is the output of `video.face_landmarks`. `gaze` has the same rows, with `gaze_pitch` (up) and `gaze_yaw`
    (to the person's right) in degrees, and `toward_camera`, `exp(-(pitch^2 + yaw^2) / (2 sigma_deg^2))`: 1 when the
    gaze is at the camera. A row with no face has no gaze (NaN). The estimate is not calibrated to the person or the
    camera: with a camera above the screen, looking at the screen reads as looking slightly down.
    """

    inputs = {"faces": Intervals}
    outputs = {"gaze": Intervals}
    Params = GazeParams


@series.host_backend("video.gaze", WORKER_MODULE, requirements=("numpy", "pyyaml"), data_sources=(_SETTINGS_FILE,))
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
        raise ContentFault(f"the faces have no column {missing}; they come from video.face_landmarks")
    gain, neutral, sigma = (
        _SETTINGS[name] if getattr(params, name) is None else getattr(params, name)
        for name in ("eye_gain_deg", "eye_vertical_neutral", "sigma_deg")
    )
    head_pitch, head_yaw, across, down = (faces.values[:, faces.value_names.index(n)] for n in READS)
    pitch = head_pitch - gain * (down - neutral)
    yaw = head_yaw - gain * across
    return Intervals(
        start_ns=faces.start_ns,
        end_ns=faces.end_ns,
        label=faces.label,
        clock_id=faces.clock_id,
        time_step_ns=faces.time_step_ns,
        value_names=("gaze_pitch", "gaze_yaw", "toward_camera"),
        value_units=("deg", "deg", "1"),
        values=numpy.stack([pitch, yaw, numpy.exp(-(pitch**2 + yaw**2) / (2 * sigma**2))], axis=1),
    )


def _work(inputs: Mapping[str, Any], params: GazeParams) -> dict[str, Any]:
    return {"gaze": gaze_of(series.series_of(inputs["faces"]), params)}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"gaze": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, GazeParams, _work)
