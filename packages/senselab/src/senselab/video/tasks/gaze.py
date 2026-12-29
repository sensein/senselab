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
from senselab_worker.faults import ContentFault, UnsupportedInput
from senselab_worker.notes import validation

from senselab.signal.tasks import series

WORKER_MODULE = "senselab.video.tasks.gaze"
READS = ("head_pitch", "head_yaw", "eye_horizontal", "eye_vertical")
"""The columns of `faces` the gaze is made from."""
READ_UNITS = ("deg", "deg", "1", "1")
"""The unit of each of `READS`."""
KEPT = ("n_faces", "face_x", "face_y", "face_width", "face_height")
"""The columns of `faces` that say which face a row is, kept in the gaze when they are there."""
TILES = "tiles_with_a_face"
"""The count in the result's note: more than one is more than one camera."""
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
        examples=[-0.056],
    )
    sigma_deg: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="The width in degrees of the score `toward_camera`; None: the packaged value.",
        examples=[10.0],
    )
    target_pitch_deg: float | None = Field(
        default=None,
        allow_inf_nan=False,
        description="The `gaze_pitch` of a look at the camera, in degrees up; None: the packaged value. "
        "It depends on where the person sits: take the median over a stretch of known looks at the camera from that "
        "place, and again when the person moves.",
        examples=[10.0],
    )
    target_yaw_deg: float | None = Field(
        default=None,
        allow_inf_nan=False,
        description="The `gaze_yaw` of a look at the camera, in degrees to the person's right; None: the "
        "packaged value. It depends on where the person sits: take the median over a stretch of known looks at the "
        "camera from that place, and again when the person moves.",
        examples=[-5.0],
    )


@task(
    name="video.gaze",
    version="3",
    kind="transform",
    data_sources=(_SETTINGS_FILE,),
    input_forms={"faces": "senselab.video.tasks.forms:posed"},
    other_counts={"tiles_with_a_face": "tiles that had a face: more than one is more than one camera"},
)
class Gaze:
    """Estimate where each face looks, from head pose and iris offset, and score how near that is to the camera.

    The estimate is not calibrated, to a person or a camera, and none of its constants is fitted or from a paper.
    `eye_gain_deg` 60 is 1.x's reasoning that the iris moves a quarter of an eye width over 15 degrees, for which it
    gives no source. `eye_vertical_neutral` -0.056 is converted from 1.x's -0.10, which its author read off one video;
    it was not measured again. 1.x gives no reason for `sigma_deg` 10. So read `toward_camera` as a ranking within one
    tile, and set the constants when a known gaze was recorded.

    Each tile is one camera's picture, and each person looks at a screen of their own: do not compare the angles or the
    score between tiles, and do not conclude that two people look at each other. A target is a direction from one
    camera, so with `target_pitch_deg` or `target_yaw_deg` the rows with a face have to be of one tile, which
    `signal.select_rows` picks. The result's record says how many tiles had a face (`tiles_with_a_face`, under
    `senselab:validation`). The constants and the target apply to every row, so run this task once per person, and keep
    the rows of that person's face: those of the tile and, as a tile can show several faces, of one place in it, chosen
    by the face's box. It runs no model. The tiles share the recording's clock, but each picture came with a delay of
    its own, which is not known.

    Limit: `toward_camera` depends on where the person sits. The head's angles hold about half of the direction from the
    camera to the face, so someone 20 degrees off the middle of the picture who looks at the camera scores about 0.6 at
    best. Do not compare people in different places by it.

    To correct for one place, set `target_pitch_deg` and `target_yaw_deg` to the medians of `gaze_pitch` and `gaze_yaw`
    over a stretch in which the person is known to look at the camera, of the rows of that person's face alone: medians
    over the rows of two faces are the direction of neither. The score is then near 1 for such looks from that place.
    The angles do not change, and a person who moves to another place needs new values.

    `faces` is the output of `video.face_landmarks`. `gaze` has the same rows, with `gaze_pitch` (up) and `gaze_yaw` (to
    the person's right) in degrees, and `toward_camera`, `exp(-d^2 / (2 sigma_deg^2))` for a gaze `d` degrees from
    `target_pitch_deg` and `target_yaw_deg`: 1 at the target, which is 0, 0 unless given. `toward_camera` depends on
    where the person sits: with the target at 0, 0, a look at the camera from 20 degrees off the middle scores about 0.6
    at best. With a camera above the screen, looking at the screen reads as looking down, and a target of that angle
    scores looks at the screen. A row with no face has no gaze (NaN). `n_faces` and the face's box are kept from
    `faces`, when it has them, to tell rows of one tile apart.
    """

    inputs = {"faces": Intervals}
    outputs = {"gaze": Intervals}
    Params = GazeParams


@series.host_backend(
    "video.gaze", WORKER_MODULE, version="3", requirements=("numpy", "pyyaml"), data_sources=(_SETTINGS_FILE,)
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
        UnsupportedInput: a target is given, and a face was measured in more than one tile.
    """
    missing = [n for n in READS if n not in faces.value_names]
    if missing or faces.values is None:
        raise ContentFault(f"the faces lack {', '.join(missing or READS)}; they come from video.face_landmarks")
    tiles = tiles_of(faces)
    if len(tiles) > 1 and (params.target_pitch_deg is not None or params.target_yaw_deg is not None):
        raise UnsupportedInput(
            f"a target is a direction from one camera, and the faces are of the tiles {', '.join(tiles)}: keep the "
            "rows of one with signal.select_rows and its `labels`, and run video.gaze for each"
        )
    gain, neutral, sigma, up, right = (
        _SETTINGS[name] if getattr(params, name) is None else getattr(params, name)
        for name in ("eye_gain_deg", "eye_vertical_neutral", "sigma_deg", "target_pitch_deg", "target_yaw_deg")
    )
    head_pitch, head_yaw, across, down = (faces.values[:, faces.value_names.index(n)] for n in READS)
    pitch = head_pitch - gain * (down - neutral)
    yaw = head_yaw - gain * across
    toward = numpy.exp(-((pitch - up) ** 2 + (yaw - right) ** 2) / (2 * sigma**2))
    kept = [faces.value_names.index(n) for n in KEPT if n in faces.value_names]
    return Intervals(
        start_ns=faces.start_ns,
        end_ns=faces.end_ns,
        label=faces.label,
        clock_id=faces.clock_id,
        time_step_ns=faces.time_step_ns,
        value_names=("gaze_pitch", "gaze_yaw", "toward_camera", *(faces.value_names[i] for i in kept)),
        value_units=("deg", "deg", "1", *(faces.value_units[i] for i in kept)),
        values=numpy.column_stack([pitch, yaw, toward, faces.values[:, kept]]),
    )


def tiles_of(faces: Intervals) -> list[str]:
    """Return the tiles of `faces` in which a face was measured, in the order of their first one."""
    if faces.values is None or not set(READS) <= set(faces.value_names):
        return []
    read = faces.values[:, [faces.value_names.index(n) for n in READS]]
    return list(dict.fromkeys(faces.label[numpy.isfinite(read).all(axis=1)].astype(str).tolist()))


def _work(inputs: Mapping[str, Any], params: GazeParams) -> dict[str, Any]:
    return {"gaze": gaze_of(series.series_of(inputs["faces"]), params)}


def _notes(inputs: Mapping[str, Any], params: GazeParams) -> list[dict[str, Any]]:  # noqa: ARG001 - a `Notes`
    return [validation("video.gaze", {TILES: len(tiles_of(series.series_of(inputs["faces"])))})]


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"gaze": <wire form>}}` per item with its note, or its error."""
    return series.run_items(items, params, GazeParams, _work, _notes)
