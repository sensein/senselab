"""Fit the eye constants of `video.gaze` to your own pictures with known gazes.

    python benchmarks/fit_gaze_constants.py TABLE.csv

`TABLE.csv` has the columns `file`, `gaze_pitch`, and `gaze_yaw`: a picture or short clip of one face, and where it
looks, in degrees up and to the person's right of the line from the face to the camera. It prints the params of
`video.gaze` and the angles between the estimates and the known gazes, with the packaged and the fitted constants. The
fitted ones are of these pictures: judge them on others.
"""

import argparse
import csv
from pathlib import Path

import numpy

import senselab as sl
from senselab.video.tasks import gaze

MEASURED = gaze.READS
"""The columns of `video.face_landmarks` that the gaze is made of."""


def fitted(measured: numpy.ndarray, known: numpy.ndarray) -> dict[str, float]:
    """Return the constants that bring the gaze of `measured`, `(n, 4)` as `MEASURED`, nearest to `known`, `(n, 2)`.

    `known` is pitch and yaw in degrees. Rows with a missing value are left out; least squares over both angles.

    Raises:
        ValueError: fewer than two faces were measured.
    """
    held = numpy.isfinite(measured).all(axis=1) & numpy.isfinite(known).all(axis=1)
    if held.sum() * 2 < len(("head_gain", "eye_gain_deg", "eye_vertical_neutral")):
        raise ValueError(f"a face was measured in {held.sum()} rows: give pictures of at least two")
    head_pitch, head_yaw, across, down = measured[held].T
    one, none = numpy.ones(held.sum()), numpy.zeros(held.sum())
    # pitch = head * head_pitch - gain * down + gain * neutral, and yaw = head * head_yaw - gain * across
    matrix = numpy.concatenate(
        [numpy.column_stack([head_pitch, -down, one]), numpy.column_stack([head_yaw, -across, none])]
    )
    head, gain, shift = numpy.linalg.lstsq(matrix, known[held].T.ravel(), rcond=None)[0]
    return {"eye_gain_deg": float(gain), "eye_vertical_neutral": float(shift / gain), "head_gain": float(head)}


def _angles(pitch: numpy.ndarray, yaw: numpy.ndarray) -> numpy.ndarray:
    p, y = numpy.radians(pitch), numpy.radians(yaw)
    return numpy.column_stack([numpy.cos(p) * numpy.sin(y), numpy.sin(p), numpy.cos(p) * numpy.cos(y)])


def _gaze(measured: numpy.ndarray, params: gaze.GazeParams) -> numpy.ndarray:
    """Return the pitch and yaw that `video.gaze` gives the rows of `measured`."""
    from senselab_core.kernel.results import Intervals  # noqa: PLC0415 - as `sl`, only for a run

    at = numpy.arange(len(measured), dtype=numpy.int64)
    faces = Intervals(
        start_ns=at,
        end_ns=at + 1,
        label=numpy.array(["T0"] * len(measured), dtype=str),
        clock_id="table",
        time_step_ns=1,
        value_names=MEASURED,
        value_units=gaze.READ_UNITS,
        values=measured,
    )
    return gaze.gaze_of(faces, params).values[:, :2]


def _faces(path: str) -> numpy.ndarray:
    """Return the medians of `MEASURED` over the frames of `path` with a face."""
    from senselab_core.kernel.results import Intervals  # noqa: PLC0415 - as `sl`, only for a run
    from senselab_core.runtime.video_io import open_video  # noqa: PLC0415 - as above

    video = open_video(path)
    whole = Intervals(
        start_ns=[0], end_ns=[24 * 3600 * 10**9], label=["T0"], clock_id=video.anchor.clock_id, time_step_ns=1
    )
    faces = sl.video.face_landmarks(video, whole).outputs["faces"]
    rows = faces.values[:, [faces.value_names.index(n) for n in MEASURED]]
    rows = rows[numpy.isfinite(rows).all(axis=1)]
    if len(rows) > len(numpy.unique(faces.start_ns)):
        raise ValueError(f"{path} shows more than one face: cut it to one person")
    return numpy.median(rows, axis=0) if len(rows) else numpy.full(len(MEASURED), numpy.nan)


def main() -> None:
    """Measure the faces of the table, fit, and print the constants and errors."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("table", type=Path, help="the CSV of files and known gazes")
    table = parser.parse_args().table
    with table.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    known = numpy.array([[float(r["gaze_pitch"]), float(r["gaze_yaw"])] for r in rows])
    measured = numpy.array([_faces(str(table.parent / r["file"])) for r in rows])
    found = fitted(measured, known)
    print(", ".join(f"{name}={value:.4g}" for name, value in found.items()))
    for label, given in (("packaged", {}), ("fitted", found)):
        estimate = _angles(*_gaze(measured, gaze.GazeParams(**given)).T)
        off = numpy.degrees(numpy.arccos(numpy.clip((estimate * _angles(*known.T)).sum(axis=1), -1, 1)))
        off = off[numpy.isfinite(off)]
        print(
            f"{label}: {numpy.median(off):.1f} degrees in the median, {numpy.percentile(off, 90):.1f} at the 90th "
            f"percentile, on {off.size} of {len(rows)} pictures"
        )


if __name__ == "__main__":
    main()
