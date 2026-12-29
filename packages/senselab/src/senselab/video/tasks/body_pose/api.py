"""The task `video.body_pose`."""

from senselab_core.kernel.declare import InputsAgree, task
from senselab_core.kernel.media import Video
from senselab_core.kernel.results import Intervals

from senselab.video.params import BoxParams


@task(
    name="video.body_pose",
    version="1",
    kind="transform",
    constraints=(InputsAgree(ports=("video", "boxes"), property="clock_id"),),
    input_forms={"boxes": "senselab.video.tasks.forms:boxed"},
    other_counts={
        "rows_of_several_frames": "rows that hold several frames, of which the first was measured",
        "frames_not_measured": "frames in those rows after the first",
        "rows_without_a_frame": "rows in which no frame starts, so they have no pose",
        "boxes_in_pixels_not_square": "boxes in a video whose pixels are not square, so people look squeezed or wide",
    },
)
class BodyPose:
    """Measure where the joints of the person in each box are: named points in pixels, each with a score.

    `boxes` says who and when: a row per person and frame, with the four columns of a box in pixels of the upright
    frame, from any tool that finds people, or from `video.track`. The task finds nobody itself. `poses` has the same
    rows in the same order with all their columns, so also `track`, and those of the pose added. With a track, the
    rows of one person are series over time: `signal.select_rows` with `column="track"` keeps them.

    Each point has its place (`left_wrist_x`, `left_wrist_y`) and the model's score (`left_wrist_score`). Which points
    there are depends on the backend, and one that a backend does not have is no column. Points of the same name are
    the same place in both. `mediapipe` gives 33 points of the body, also in meters from the middle of the hips
    (`left_wrist_world_x` to the image's right, `_world_y` down, `_world_z` away from the camera), whether the point is
    in the picture at all (`left_wrist_presence`), and how sure it is that a person is there (`pose_score`). `rtmw`
    gives 133: 17 of the body, the feet, 68 of the face (`face_0` to `face_67`), and 21 of each hand. The scores of
    the two are on different scales: `mediapipe`'s are from 0 to 1, `rtmw`'s are not and can be over 10.

    | Points, each after `left_` and `right_` unless noted | `mediapipe` | `rtmw` |
    | --- | --- | --- |
    | `nose` (no side), `eye`, `ear`, `shoulder`, `elbow`, `wrist` | yes | yes |
    | `hip`, `knee`, `ankle`, `heel` | yes | yes |
    | `eye_inner`, `eye_outer`, `thumb`, `index`, `pinky`, `foot_index` | yes | no |
    | `mouth_left`, `mouth_right` (whole names) | yes | no |
    | `big_toe`, `small_toe`, `hand_root`, and four of each finger, `thumb_4` the tip | no | yes |
    | `face_0` to `face_67` (no side) | no | yes |

    A row is measured once, in the first frame that starts in it. The result's record, under `senselab:validation`,
    counts the rows of several frames (`rows_of_several_frames`), the frames in them that were not measured
    (`frames_not_measured`), the rows in which no frame starts (`rows_without_a_frame`), and the boxes in a video whose
    pixels are not square (`boxes_in_pixels_not_square`), in which the model sees people squeezed or stretched. For a
    pose in every frame, give a row for every frame: set the finder's `fps`. A row without a box, or without a frame,
    has no pose (NaN).

    Every box gets a pose, whoever is in it, and also when nobody is. Nothing is chosen, left out, or smoothed over
    time. "Left" and "right" are the person's.

    A rotation that the file states is applied, and the boxes are read in upright pixels. A box may pass the edge of
    the frame, but not lie outside it.
    """

    inputs = {"video": Video, "boxes": Intervals}
    outputs = {"poses": Intervals}
    Params = BoxParams
