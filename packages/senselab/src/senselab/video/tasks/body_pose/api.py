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
    the same place in all. Without a `model`, `movenet` measures 17 points of the body, in 2D: no feet, hands, or face.
    `mediapipe` gives 33 points of the body, also in meters from the middle of the hips (`left_wrist_world_x` to the
    image's right, `_world_y` down, `_world_z` away from the camera), whether the point is in the picture at all
    (`left_wrist_presence`), and how sure it is that a person is there (`pose_score`). `rtmw` gives 133: 17 of the
    body, the feet, 68 of the face (`face_0` to `face_67`), and 21 of each hand.

    The scores of each backend are on a scale of its own, so a threshold for one is wrong for another. For upright
    people the middle one is 0.5 with `movenet`, 1.0 with `mediapipe`, and 4 with `rtmw`, which can pass 10.

    | Points, each after `left_` and `right_` unless noted | `movenet` | `mediapipe` | `rtmw` |
    | --- | --- | --- | --- |
    | `nose` (no side), `eye`, `ear`, `shoulder`, `elbow`, `wrist` | yes | yes | yes |
    | `hip`, `knee`, `ankle` | yes | yes | yes |
    | `heel` | no | yes | yes |
    | `eye_inner`, `eye_outer`, `thumb`, `index`, `pinky`, `foot_index` | no | yes | no |
    | `mouth_left`, `mouth_right` (whole names) | no | yes | no |
    | `big_toe`, `small_toe`, `hand_root`, and four of each finger, `thumb_4` the tip | no | no | yes |
    | `face_0` to `face_67` (no side) | no | no | yes |

    How close each came to points that people had marked, for the points of the body, on COCO's scale (OKS) from 0
    to 1. `movenet` and `rtmw` were trained on COCO, which favors them there. The rows of cyclists and art are the
    fairer ones for `movenet`; `rtmw` was trained on other art too.

    | People, in the boxes of the labels | `movenet` | `mediapipe` | `rtmw` |
    | --- | --- | --- | --- |
    | Everyday pictures, COCO val2017 (6,352) | 0.69 | 0.52 | 0.87 |
    | Those whose box shares over a fifth with another's (1,137) | 0.57 | 0.38 | 0.83 |
    | Those under 100 pixels high (1,641) | 0.59 | 0.38 | 0.83 |
    | Cyclists (480) | 0.91 | 0.80 | 0.97 |
    | People in works of art (3,821) | 0.63 | 0.59 | 0.89 |
    | Drawn infants on their backs, head up in the picture (600) | 0.94 | 0.94 | 0.96 |
    | 500 upright people of COCO | 0.81 | 0.70 | 0.92 |
    | The same, turned by 90, 180, and 270 degrees | 0.46, 0.28, 0.45 | 0.16, 0.11, 0.19 | 0.90, 0.77, 0.90 |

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
