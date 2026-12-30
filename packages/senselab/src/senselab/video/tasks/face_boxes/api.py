"""The task `video.face_boxes`."""

from senselab_core.kernel.declare import InputsAgree, task
from senselab_core.kernel.media import Video
from senselab_core.kernel.results import Intervals

from senselab.video.params import READ_COUNTS, TileParams


@task(
    name="video.face_boxes",
    version="2",
    kind="transform",
    constraints=(InputsAgree(ports=("video", "tiles"), property="clock_id"),),
    input_forms={"tiles": "senselab.video.tasks.forms:timed"},
    other_counts=READ_COUNTS,
)
class FaceBoxes:
    """Find every face in each tile of a video, frame by frame: how many there are, where, and the detector's score.

    `tiles` says where to look and when: the output of `video.tiles`, or any `Intervals` on the video's clock, a row
    without columns being the whole frame. Rows with columns, but not `x`, `y`, `width` and `height`, are refused.
    `faces` has a row per face, tile, and analyzed frame, labeled by the tile, from the frame's time to the next one's.
    A tile with no face found is one row with `face_present` and `n_faces` 0 and the rest missing (NaN); a frame that
    was not analyzed has no row. The frames looked at are the first at or after each instant of the rate `fps`, 2 frames
    a second when none is given, or every frame of a slower video.

    The columns: `face_present`; `n_faces`, the number of faces found in the tile; `face_score`, the detector's score;
    the face's box (`face_x`, `face_y`, `face_width`, `face_height`), in pixels of the video at the size of its first
    frame, as the boxes in `tiles`; and `face_height_read`, the height of the face in the picture it was found in, in
    pixels of that picture. Backend `metrika`, the default, gives no points. The others add those of the `right_eye`,
    `left_eye` and `nose`, right and left being the person's, and `retinaface` and `yunet` (whose rows are those of
    `video.face_embeddings`) `mouth_right` and `mouth_left`, `mediapipe` the middle of the `mouth`, the `right_ear` and
    the `left_ear`. A box can pass the edge of its tile.

    Nothing says who a face is: the rows of a tile are in the detector's order, which can change from frame to frame,
    and rows of one tile overlap in time when it has several faces.

    Limit: faces that overlap can be given as one. Two boxes that share more than the backend's `face_overlap` (0.3)
    of the area they cover together are taken for one face. `metrika`, `retinaface`, and `mediapipe` also take a box
    that lies in another by more than their `face_share` (0.6) for the same face. With `yunet`, of a face close to
    the camera, higher than its `close_height` (480), and one in front of it, a wrong box can stand in the place of
    the one in front, or that one is left out. `n_faces` shows none of this.

    The result's record, under `senselab:validation`, says how much time of the tiles was covered
    (`covered_ns`), and how many instants of the rate have no frame of their own (`held_frames`), one that may be too
    late (`late_frames`) or one after a frame that reads just too early (`passed_over`), and where.

    A rotation that the file states, as many phone videos do, is applied: frames are upright, and the boxes in `tiles`
    are read in its pixels. A file that states a mirroring, an angle that is no multiple of 90 degrees or a rotation
    that changes is refused. Frames of another size are measured at the first frame's; another shape is refused, and so
    is a box that is not inside the frame.

    A tile is not a person: several can be in it. A call that leaves out `tiles` is refused with an example: one row
    over the whole frame for a video of one camera, and `video.tiles` for a call.
    """

    inputs = {"video": Video, "tiles": Intervals}
    outputs = {"faces": Intervals}
    Params = TileParams
