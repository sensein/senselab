"""The task `video.face_landmarks`."""

from senselab_core.kernel.declare import InputsAgree, task
from senselab_core.kernel.media import Video
from senselab_core.kernel.results import Intervals

from senselab.video.params import READ_COUNTS, TileParams


@task(
    name="video.face_landmarks",
    version="4",
    kind="transform",
    constraints=(InputsAgree(ports=("video", "tiles"), property="clock_id"),),
    input_forms={"tiles": "senselab.video.tasks.forms:timed"},
    other_counts={**READ_COUNTS, "frames_over_num_faces": "frames in which a tile had more faces than `num_faces`"},
)
class FaceLandmarks:
    """Measure each face in each tile of a video: head pose, eyes, mouth and expression, frame by frame.

    `tiles` says where to look and when: the output of `video.tiles`, or any `Intervals` on the video's clock, a row
    without columns being the whole frame. Without `tiles`, it is one tile, `T0`, for the whole video, which is
    right for a video of one camera. Give it for a recorded call, whose picture shows several cameras. Rows with
    columns, but not `x`, `y`, `width` and `height`, are refused. `faces` has a row per face, tile, and analyzed frame,
    labeled by the tile, from the frame's time to the next one's. A tile with no face measured is one row with
    `face_present` 0 and its measures missing (NaN); a frame that was not analyzed has no row. The frames looked at are
    the first at or after each instant of the rate `fps`, 8 frames a second when none is given, or every frame of a
    slower video.

    Nothing says who a face is: the rows of a tile are in the model's order, which can change from frame to frame, and
    rows of one tile overlap in time when it has several faces. To take one of them, choose by its box. Joining these
    rows with those of `video.facial_affect` by tile and time alone can mix two people: each task has the boxes of its
    own model, and this one misses small faces that the other finds, as said below.

    Every face the model finds is measured, and nothing is smoothed over time. The backend's `num_faces` sets a limit.
    The model then follows the faces it found first and looks for no other while it has that many, even beside larger
    ones; it takes others afterwards without a sign but their boxes, and a frame in which it loses them can have no face
    measured although `n_faces` counts some. With 1 it also smooths the measures over time, which assumes that a tile
    has one person. When a tile had more faces than the limit, the result's record says in how many frames
    (`frames_over_num_faces`, under `senselab:validation`).

    The columns are `face_present`; `n_faces`, the number of faces the model could find in the tile, measured or not, so
    that 1 does not mean that one person is in view, and a row with `face_present` 0 can have some; `motion_energy` (the
    tile's mean change in brightness since its frame before, 0 to 1; missing where it has none before), the head's
    `head_pitch` (up), `head_yaw` (to the person's right) and `head_roll` (to their right) in degrees and position
    `head_x` (to the image's right), `head_y` (up), `head_z` (negative in front) in cm from the camera, the face's box
    in pixels of the video at the size of its first frame, as the boxes in `tiles`, the iris offset in eye widths
    (`eye_horizontal` to the image's right, `eye_vertical` down), `mouth_aspect` (opening over width), and the model's
    52 blendshapes, 0 to 1, by their own names.

    The result's record, under `senselab:validation`, says how much time of the tiles was covered
    (`covered_ns`), and how many instants of the rate have no frame of their own (`held_frames`), one that may be too
    late (`late_frames`) or one after a frame that reads just too early (`passed_over`), and where.

    A rotation that the file states, as many phone videos do, is applied: frames are upright, and the boxes in `tiles`
    are read in its pixels. A file that states a mirroring, an angle that is no multiple of 90 degrees or a rotation
    that changes is refused. Frames of another size are measured at the first frame's; another shape is refused, and so
    is a box that is not inside the frame.

    Each tile is one camera's picture, from its own place and with its own lens. Do not compare positions or sizes
    between tiles, and do not conclude that two people look at each other. The tiles share the recording's clock, but
    each picture came with a delay of its own, which is not known. A tile is not a person: several can be in it.

    For a call, take the tiles from `video.tiles`, and look at them before you use them.

    Limit: the model neither counts nor measures a small face, so a person at the back can be missed without a sign. One
    photograph, at five places in tiles of 640 and 320 pixels, was always found when the face was 12 % of the tile's
    longer side wide (37 of 320 pixels; 62 of 640 was enough), and never below 8 %.

    Limit: the head's position and angles are estimates for a face of standard size and an assumed camera, whose picture
    is the whole tile and spans 63 degrees from top to bottom. The angles hold about half of the direction from that
    camera to the face. A head that keeps facing the camera reads as turned 5 degrees to its right for each 10 degrees
    it is right of the middle of the picture, to its left on the left side, and 5 degrees down for each 10 above the
    middle. Compare them within one tile, for a face that stays about where it is. The head angles of
    `video.facial_affect` changed by less than 4 degrees in the same test, one photograph up to 35 degrees off the
    middle.

    Limit: tested on one photograph of one adult, not on children, dark scenes or side views.

    Limit: `mediapipe` has no build for Linux on ARM (aarch64) or for Macs with an Intel processor. A plan for such a
    host is accepted all the same. It fails when the env is built or its worker starts, before any video is read.

    Limit: memory grows slowly with the length of the video and the size of its file. Two tiles at 10 frames a second
    took 208 MB for 3 minutes and 386 MB for an hour.
    """

    inputs = {"video": Video, "tiles": Intervals | None}
    outputs = {"faces": Intervals}
    Params = TileParams
