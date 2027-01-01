"""The task `video.active_speaker`."""

from pydantic import Field
from senselab_core.kernel.declare import InputsAgree, task
from senselab_core.kernel.media import Video
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio

from senselab.video.params import BoxParams

SHORT_PIECES = "rows_in_short_pieces"
"""The note's count of rows in pieces of fewer than 7 frames at 25 frames a second."""
SHORT_AUDIO = "rows_without_enough_audio"
"""The note's count of rows with no sound at their middle."""


class ActiveSpeakerParams(BoxParams):
    """Params of `video.active_speaker`: which box the rows carry, and the gap that ends a piece."""

    longest_gap_s: float = Field(
        default=1.0,
        gt=0,
        allow_inf_nan=False,
        description="The most seconds without a row of a track before its piece ends. A longer gap starts a new "
        "piece, which is scored on its own. A shorter gap is filled in between the rows.",
        examples=[0.5],
    )


@task(
    name="video.active_speaker",
    version="1",
    kind="transform",
    constraints=(
        InputsAgree(ports=("video", "audio"), property="clock_id"),
        InputsAgree(ports=("video", "faces"), property="clock_id"),
    ),
    input_forms={"faces": "senselab.video.tasks.forms:numbered"},
    other_counts={
        SHORT_PIECES: "rows in pieces of fewer than 7 frames at 25 frames a second, which the median filter over "
        "13 frames would pull to a box of size 0",
        SHORT_AUDIO: "rows with no sound at their middle, as the sound ends before them",
    },
)
class ActiveSpeaker:
    """Score how much each visible face looks and sounds like the one speaking, as a logit.

    `faces` says who and when: a row per face and frame, with the four columns of a box in pixels of the upright
    frame and a `track`, as `video.track` gives them. `speaking` has the same rows in the same order with all their
    columns, plus `speaking_score`, unit "1": the class 1 output of the network, a logit, not a probability. No
    threshold is applied. The authors of the model call a face speaking when the score is 0 or more; how well that
    does is in the page's limits. A row that could not be scored has `speaking_score` NaN.

    `audio` is mono at 16 kHz, on the same clock as `video` and `faces`; other forms are refused, naming
    `signal.channels` and `signal.resample`. The sound and the picture must be in step: a face is scored against
    the sound of the same stretch, so a shift between them scores the wrong sound.

    The model reads 25 frames a second. For each track, from its first row to its last, the video frame nearest to
    each 1/25 s is taken, boxes are filled in between rows, and the sound of that stretch is taken. A gap between
    two rows of a track longer than `longest_gap_s` ends the piece: each side is scored on its own, never filled in
    across the gap. Each row gets the score of the 1/25 s frame nearest to the row's middle, among the frames the
    sound covers. A row in a piece of fewer than 7 frames, or one with no sound at its middle, gets NaN, and the
    result's record, under `senselab:validation`, counts the rows in each case.

    The face crop is resized with torch's bilinear interpolation without antialiasing, the resize the env already
    has; the original uses `cv2.resize` bilinear, and the two agree up to rounding. The video is read once, for all
    tracks, keeping only the 112 by 112 byte crops: an hour at 25 frames a second with four faces holds 90,000
    frames times 4 faces times 112 times 112 bytes, about 4.2 GiB, before the model runs on a piece.

    A rotation that the file states is applied, and the boxes are read in upright pixels. A box may pass the edge
    of the frame, but not lie outside it. A row without a box, or without a track, has no score.
    """

    inputs = {"video": Video, "audio": Audio, "faces": Intervals}
    outputs = {"speaking": Intervals}
    Params = ActiveSpeakerParams
