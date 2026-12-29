"""The task `video.facial_affect`."""

from senselab_core.kernel.declare import InputsAgree, task
from senselab_core.kernel.media import Video
from senselab_core.kernel.results import Intervals

from senselab.video.params import AffectParams


@task(
    name="video.facial_affect",
    version="2",
    kind="transform",
    constraints=(InputsAgree(ports=("video", "tiles"), property="clock_id"),),
    input_forms={"tiles": "senselab.video.tasks.forms:timed"},
)
class FacialAffect:
    """Score the expression of a face in each tile of a video: emotions, valence, arousal, action units.

    `tiles` says where to look and when: the output of `video.tiles`, or any `Intervals` on the video's clock, a row
    without columns being the whole frame. Rows with columns, but not `x`, `y`, `width` and `height`, are refused.
    `affect` has a row per tile and analyzed frame, labeled by the tile, from the frame's time to the next one's. A tile
    with no face found is a row with `face_present` 0 and its measures missing (NaN); a frame that was not analyzed has
    no row. The frames looked at are the first at or after each instant of the rate `fps`, 2 frames a second when none
    is given, or every frame of a slower video.

    `face` says which face is measured: the largest in each frame, or each (`all`), when rows of a tile overlap in time.
    With two people in a tile the largest can be another person from one frame to the next. `video.face_landmarks`
    follows a face by default, which need not be the largest, so the two tasks may measure different people in the same
    frame. Whenever a result under the default has frames with more than one face in a tile, its record says in how many
    (`frames_with_several_faces`, under `senselab:validation`), also when `largest` was asked for. In those frames the
    expression here and the head pose there can be of two people, so do not join the two results by tile and time alone,
    unless both took the `largest`. With `largest` in both tasks they take the same face of a tile when both find it and
    one is clearly larger. Each task has the boxes of its own model, so of two nearly equal faces they can take
    different ones.

    The columns are `face_present`, `n_faces`, `face` (the rank of the measured one by the longer side of its box in
    pixels, 0 the largest; a rank is not a person), `face_score` (the detector's, 0 to 1), the box of the square crop
    the face was read from in pixels of the video at the size of its first frame, as the boxes in `tiles`, `head_pitch`
    (up), `head_yaw` (to the person's right), `head_roll` (to their right), `gaze_pitch` (up) and `gaze_yaw` (to the
    person's right) in degrees, the probabilities of seven emotions, which sum to 1, `valence` and `arousal` (-1 to 1),
    and 20 facial action units by their FACS number, 0 to 1. They score what a face shows, as raters labeled other
    faces; they do not measure what a person feels.

    A rotation that the file states, as many phone videos do, is applied: frames are upright, and the boxes in `tiles`
    are read in its pixels. A file that states a mirroring, an angle that is no multiple of 90 degrees or a rotation
    that changes is refused. Frames of another size are measured at the first frame's; another shape is refused, and so
    is a box that is not inside the frame.

    Each tile is one camera's picture, from its own place and with its own lens. Do not compare positions or sizes
    between tiles, and do not conclude that two people look at each other. The tiles share the recording's clock, but
    each picture came with a delay of its own, which is not known. A tile is not a person: several can be in it.

    A call that leaves out `tiles` is refused with an example: one row over the whole frame for a video of one camera,
    and `video.tiles` for a call. Look at the tiles before you use them.

    Limit: by the model's card, AU20 does not work (F1 0.057), and AU06 and AU15 are weak.

    Limit: the default model is licensed for noncommercial research only.

    Limit: a CPU and a GPU give nearly the same values, not identical ones. On two short videos they found the same
    faces. Gaze differed by up to 0.7 degrees, head angles by 0.03 degrees, an action unit by 0.022, and an emotion,
    `valence` or `arousal` by 0.002.

    Limit: `gaze_pitch` and `gaze_yaw` are the model's own estimate from the face crop, not checked here against a known
    gaze. They are not those of `video.gaze`, which come from the landmarks' head pose and iris.

    Limit: tested on one photograph of one adult, not on children, dark scenes or side views.

    Limit: a small face is missed. One photograph, at five places in a tile of 480 pixels, was always found when the
    face was 17 pixels wide (3.5 % of the tile's width), and never at 13. The landmarks need a face three times as wide.

    Limit: on another device, or with other numeric settings, the same video can give an action unit a value a few
    hundredths away in rare frames. On one test video such a jump would be at most about 0.07. 1.x does the same.

    Limit: `pyfeat` runs a second model, RetinaFace, to find the faces. Its license is unclear: its card says MIT, and
    its notice says that this does not settle every permission. A plan and the record of a result list it, and a license
    policy checks it.

    Limit: the env of `pyfeat` has no build for Macs with an Intel processor. A plan for one is accepted all the same,
    and fails when the env is built.

    Limit: memory grows with the size of the video's file, and hardly with its length. On a computer with an H100 the
    worker's main memory peaked at 2.4 GB for two tiles of 3 minutes and at 2.6 GB for an hour, nearly all of it the
    models; up to 0.2 GB is the file being read. On a Mac's CPU, 3 minutes took 1.9 GB for tiles of one size and 2.9 GB
    for two; an hour was not measured there.

    Limit: the GPU held 1.8 GB for tiles of one size and 2.1 GB for two sizes, and a GPU with less than the second is
    not used. What a pass needs is set by the largest one, at most `batch_pixels`, and was the same for one size and
    two: raise that setting and it takes more, as many faces may. The rest is freed memory that PyTorch keeps for each
    size. With more sizes it may keep more on a GPU with room; that was not measured. PyTorch gives it back before it
    reports that memory ran out, so on a nearly full GPU more sizes should need no more.
    """

    inputs = {"video": Video, "tiles": Intervals}
    outputs = {"affect": Intervals}
    Params = AffectParams
