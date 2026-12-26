"""The task `video.face_landmarks`."""

from senselab_core.kernel.declare import InputsAgree, task
from senselab_core.kernel.media import Video
from senselab_core.kernel.results import Intervals

from senselab.video.params import TileParams


@task(
    name="video.face_landmarks",
    version="1",
    kind="transform",
    constraints=(InputsAgree(ports=("video", "tiles"), property="clock_id"),),
)
class FaceLandmarks:
    """Measure the face in each tile of a video: head pose, eyes, mouth and expression, frame by frame.

    `tiles` says where to look and when: the output of `video.tiles`, or any `Intervals` on the video's clock, a row
    without a box being the whole frame. `faces` has a row per tile and analysed frame, labelled by the tile, from the
    frame's time to the next one's. A tile with no face found is a row with `face_present` 0 and its measures missing
    (NaN); a frame that was not analysed has no row.

    The columns are `face_present`, `n_faces`, `motion_energy` (the tile's mean change in brightness since its frame
    before, 0 to 1), the head's `head_pitch` (up), `head_yaw` (to the person's right) and `head_roll` (to their right)
    in degrees and position `head_x`, `head_y`, `head_z` in cm, the face's box as shares of the tile's sides, the iris
    offset in eye widths (`eye_horizontal` to the image's right, `eye_vertical` down), `mouth_aspect` (opening over
    width), and the model's 52 blendshapes, 0 to 1, by their own names.

    Limit: `mediapipe` has no build for Linux on ARM (aarch64) or for Macs with an Intel processor. A plan for such a
    host is accepted all the same. It fails when the env is built or its worker starts, before any video is read.

    Limit: nothing fetches the env and the weights ahead of a run, and a plan declared offline is accepted without them.

    Limit: memory grows slowly with the length of the video and the size of its file. Two tiles at 10 frames a second
    took 180 MB for 3 minutes and 372 MB for an hour.
    """

    inputs = {"video": Video, "tiles": Intervals}
    outputs = {"faces": Intervals}
    Params = TileParams
