"""The task `video.face_embeddings`."""

from senselab_core.kernel.declare import InputsAgree, task
from senselab_core.kernel.media import Video
from senselab_core.kernel.results import EmbeddingRows, Intervals

from senselab.video.params import FaceEmbeddingsParams


@task(
    name="video.face_embeddings",
    version="2",
    kind="transform",
    constraints=(InputsAgree(ports=("video", "tiles"), property="clock_id"),),
    input_forms={"tiles": "senselab.video.tasks.forms:timed"},
    same_rows=("faces", "embeddings"),
)
class FaceEmbeddings:
    """Find the faces in each tile of a video, frame by frame, and give for each a vector made to tell people apart.

    The model is made so that two vectors of one person's face are more alike, by the cosine of their angle, than those
    of two different people. So the result can show which faces in a recording, or in several, are the same person's,
    as far as the limits below say. It can also find a person again who did not agree to it: treat
    `embeddings` as you treat the video, not as anonymous numbers. This task compares and names nobody.

    `tiles` says where to look and when: the output of `video.tiles`, or any `Intervals` on the video's clock, a row
    without columns being the whole frame. Rows with columns, but not `x`, `y`, `width` and `height`, are refused.
    `faces` has a row per face, tile and analyzed frame, labeled by the tile, from the frame's time to the next one's,
    and `embeddings` has the same rows in the same order. The frames looked at are the first at or after each instant of
    the rate `fps`, 2 frames a second when none is given, or every frame of a slower video. A tile in which no face is
    found is one row with `face_present` 0, its measures missing (NaN), and no embedding, for the cause `no-face`. A
    face so small that its points lie within one pixel has its row but no embedding (`too-small`), and so has one for
    which the model gives no usable numbers (`invalid-vector`).

    The columns are `face_present`; `n_faces`, the number of faces found in the tile; `face`, the rank of this one by
    the area of its box, 0 the largest; `face_score`, the detector's score; the face's box, and the points of its
    `right_eye`, `left_eye`, `nose`, `mouth_right` and `mouth_left`, right and left being the person's, in pixels of the
    video at the size of its first frame, as the boxes in `tiles`; and `face_height_read`, the height of the face in the
    picture it was found in, in pixels of that picture: the tile as it is read, or for a close face a smaller copy. A
    box within about 1 % of the tile's edge may be that of a face the edge cuts, or of a whole one that touches it. The
    rank is not a person: two people who change size change rank. `video.facial_affect` and `video.face_landmarks` rank
    by the longer side, so their largest face can be another one.

    There is no smallest size and no largest turn of the head: every face found is embedded, and its row says how large
    it was and where. Vectors of small, cut, turned or blurred faces are less like others of the same person, and can
    look like another person's. Measured on one portrait against itself at 160 pixels high: the cosine was 0.94 at 80
    pixels, 0.78 at 40 and 0.62 at 30, and 0.57 to 0.65 for faces of 80 to 400 pixels with half cut off against the
    whole face. This is an example, not a limit to use.

    A face is any that the detector takes for one, also on a poster, a screen or a photograph in the room. A person is
    not a tile: several can be in one, and one can be in two.

    A rotation that the file states, as many phone videos do, is applied: frames are upright, and the boxes in `tiles`
    are read in its pixels. A box that is not inside the frame is refused.

    Limit: small faces are missed. The widest tile is read at the backend's `tile_width` (960). Of one portrait in
    pictures of that width, faces from 30 pixels high were found, or from 22 in an upright one, and none of 10 or 20. A
    close face, higher than the backend's `close_height` (480), is taken from the copy, as the detector misses such
    faces or makes their box too low. When a face comes closer, its box and vector change a little more at that height
    than elsewhere. These numbers rest on one person, seen from the front, whose picture was enlarged for all faces
    above 115 pixels.

    Limit: two rare errors with close faces. When a face in front of a close one is higher than about half of a wrong
    box that the detector gives the close one in the large picture, that box can stand in its place. And a face in front
    that is higher than `close_height` and found in the large picture only is left out, without a sign. A row whose
    `face_height_read` is well above 480 is normally a box of the large picture that the copy did not confirm: look at
    it.

    Limit: nothing was measured on children, whose faces change quickly, or on relatives, whose faces are alike. Do not
    take two vectors close to each other for proof of one person.

    Limit: the comparison of people was tested on 30 photographs of ten adults only, mostly posed and well lit. The
    median cosine was 0.66 for the 31 pairs of pictures of one person and 0.11 for the 404 pairs of different people.
    The two overlap: from 0.23 to 0.86 for one person, and from -0.16 to 0.36 for different people. In the two
    lowest pairs of one person, 0.23 and 0.24, one box was a helmet, taken as the largest face. This does not say how
    often two people are taken for one, or one for two, and gives no value to use as a limit. The people were chosen to
    differ, and to include pairs alike by sex, age and appearance, but ten people show no difference between groups.
    They were photographs, not frames of a moving, compressed video, and of people in public life, whom the model may
    have seen in its training.

    Limit: with `face="largest"` the box taken need not be the person you mean, nor a face at all. In 2 of the 30
    photographs a box was found that is no face, and in 1 of them it was the largest. With several people in view, or to
    follow a person, use `all` and look at `face_score`.

    With `largest`, a result's record counts the frames in which another face of a tile had a higher score than the one
    taken (`frames_where_another_face_scored_higher`, under `senselab:validation`; absent when there are none). It says
    "look at these frames", not that they are wrong. It also counts good frames, as the scores of two real faces differ
    a little. It misses a wrong box that is the only one of its tile or has the highest score. To see which frames, and
    to judge, run `all`: it has a row for each face, with its `face_score`.

    Limit: the cards of both models point to training data with non-commercial terms, so both are refused until you
    allow them. Which data trained this file of SFace is not stated; the authors' repository names CASIA-WebFace,
    VGGFace2 and MS1MV2, sets of photographs collected from the web.

    Limit: nothing fetches the env and the weights ahead of a run, and a plan declared offline is accepted without them.
    """

    inputs = {"video": Video, "tiles": Intervals}
    outputs = {"faces": Intervals, "embeddings": EmbeddingRows}
    Params = FaceEmbeddingsParams
