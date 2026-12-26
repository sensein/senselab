"""The task `video.facial_affect`."""

from senselab_core.kernel.declare import InputsAgree, task
from senselab_core.kernel.media import Video
from senselab_core.kernel.results import Intervals

from senselab.video.params import TileParams


@task(
    name="video.facial_affect",
    version="1",
    kind="transform",
    constraints=(InputsAgree(ports=("video", "tiles"), property="clock_id"),),
)
class FacialAffect:
    """Score the expression of the largest face in each tile of a video: emotions, valence, arousal, action units.

    `tiles` says where to look and when: the output of `video.tiles`, or any `Intervals` on the video's clock, a row
    without a box being the whole frame. `affect` has a row per tile and analysed frame, labelled by the tile, from
    the frame's time to the next one's. A tile with no face found is a row with `face_present` 0 and its measures
    missing (NaN); a frame that was not analysed has no row.

    The columns are `face_present`, `n_faces`, `face_score` (the detector's, 0 to 1), the box of the square crop the
    face was read from as shares of the tile's sides, `head_pitch` (up), `head_yaw` (to the person's right),
    `head_roll` (to their right), `gaze_pitch` and `gaze_yaw` in degrees, the probabilities of seven emotions, which
    sum to 1, `valence` and `arousal` (-1 to 1), and 20 facial action units by their FACS number, 0 to 1. They score
    what a face shows, as raters labelled other faces; they do not measure what a person feels.

    Limit: on another device, or with other numeric settings, the same video can give an action unit a value a few
    hundredths away in rare frames. On one test video such a jump would be at most about 0.07. 1.x does the same.

    Limit: `pyfeat` runs a second model, RetinaFace, to find the faces. Its license is unclear: its card says MIT, and
    its notice says that this does not settle every permission. A plan does not list it, nor does the record of a
    result, so a license policy cannot block it yet: check it yourself if the use matters.

    Limit: the env of `pyfeat` has no build for Macs with an Intel processor. A plan for one is accepted all the same,
    and fails when the env is built.

    Limit: nothing fetches the env and the weights ahead of a run, and a plan declared offline is accepted without them.

    Limit: memory grows slowly with the length of the video and the size of its file. Two tiles took 1.7 GB on a CPU for
    3 minutes, nearly all of it the models. An hour was not measured; its rows add about 5 MB at 2 frames a second.
    """

    inputs = {"video": Video, "tiles": Intervals}
    outputs = {"affect": Intervals}
    Params = TileParams
