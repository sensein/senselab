"""The task `video.face_landmarks`."""

from senselab_core.kernel.declare import InputsAgree, task
from senselab_core.kernel.media import Video
from senselab_core.kernel.results import Intervals

from senselab.video.params import LandmarksParams


@task(
    name="video.face_landmarks",
    version="2",
    kind="transform",
    constraints=(InputsAgree(ports=("video", "tiles"), property="clock_id"),),
    input_forms={"tiles": "senselab.video.tasks.forms:timed"},
)
class FaceLandmarks:
    """Measure the face in each tile of a video: head pose, eyes, mouth and expression, frame by frame.

    `tiles` says where to look and when: the output of `video.tiles`, or any `Intervals` on the video's clock, a row
    without columns being the whole frame. Rows with columns, but not `x`, `y`, `width` and `height`, are refused.
    `faces` has a row per tile and analyzed frame, labeled by the tile, from the frame's time to the next one's. A tile
    with no face measured is a row with `face_present` 0 and its measures missing (NaN); a frame that was not analyzed
    has no row. The frames looked at are the first at or after each instant of the rate `fps`, 8 frames a second when
    none is given, or every frame of a slower video.

    `face` says which face is measured. By default it is the one the model follows (`tracked`), smoothed over time: it
    stays on the face it found first while that one is seen, even beside a larger one, and then takes another without a
    sign but its box. So with a parent and a child in one tile it may measure either, and `video.facial_affect`, whose
    default is the largest face, may measure the other in the same frame. Whenever a result under the default has frames
    with more than one face in a tile, its record says in how many (`frames_with_several_faces`, under
    `senselab:validation`). In those frames the head pose here and the expression there can be of two people, so do not
    join the two results by tile and time alone. A result without that count can still have two people in view: a face
    the model could not find is not counted. With `largest` in both tasks they take the same face of a tile when both
    find it and one is clearly larger. Each task has the boxes of its own model, so of two nearly equal faces they can
    take different ones. And this model misses small faces that the other finds, as said below, and looks for at most
    `num_faces` (2).

    The columns are `face_present`; `n_faces`, the number of faces the model could find in the tile, measured or not, so
    that 1 does not mean that one person is in view, and a row with `face_present` 0 can have some; `face`, the rank of
    the measured one by the longer side of its box in pixels, 0 the largest, missing with `tracked`; `motion_energy`
    (the tile's mean change in brightness since its frame before, 0 to 1; missing where it has none before), the head's
    `head_pitch` (up), `head_yaw` (to the person's right) and `head_roll` (to their right) in degrees and position
    `head_x` (to the image's right), `head_y` (up), `head_z` (negative in front) in cm from the camera, the face's box
    in pixels of the video at the size of its first frame, as the boxes in `tiles`, the iris offset in eye widths
    (`eye_horizontal` to the image's right, `eye_vertical` down), `mouth_aspect` (opening over width), and the model's
    52 blendshapes, 0 to 1, by their own names. The rank is not a person: two people who change size change rank. With
    `all`, rows of a tile overlap in time, one for each face measured.

    A rotation that the file states, as many phone videos do, is applied: frames are upright, and the boxes in `tiles`
    are read in its pixels. A file that states a mirroring, an angle that is no multiple of 90 degrees or a rotation
    that changes is refused. Frames of another size are measured at the first frame's; another shape is refused, and so
    is a box that is not inside the frame.

    Each tile is one camera's picture, from its own place and with its own lens. Do not compare positions or sizes
    between tiles, and do not conclude that two people look at each other. The tiles share the recording's clock, but
    each picture came with a delay of its own, which is not known. A tile is not a person: several can be in it.

    A call that leaves out `tiles` is refused with an example: one row over the whole frame for a video of one camera,
    and `video.tiles` for a call. Look at the tiles before you use them.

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

    inputs = {"video": Video, "tiles": Intervals}
    outputs = {"faces": Intervals}
    Params = LandmarksParams
