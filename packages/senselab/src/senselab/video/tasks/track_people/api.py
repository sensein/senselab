"""The task `video.track_people`."""

from pydantic import Field
from senselab_core.kernel.declare import InputsAgree, task
from senselab_core.kernel.media import Video
from senselab_core.kernel.results import Intervals

from senselab.video.params import READ_COUNTS, TileParams


class TrackPeopleParams(TileParams):
    """Params of `video.track_people`: the rate `fps`, and the word for what is followed."""

    prompt: str = Field(
        default="person",
        min_length=1,
        description="What is followed, as a short English noun phrase.",
        examples=["child"],
        json_schema_extra={"contract_probe": "child"},
    )


@task(
    name="video.track_people",
    version="1",
    kind="transform",
    constraints=(InputsAgree(ports=("video", "tiles"), property="clock_id"),),
    input_forms={"tiles": "senselab.video.tasks.forms:timed"},
    other_counts={
        **READ_COUNTS,
        "pieces": "stretches of a tile that were followed in one go",
        "joined": "people of one piece who have the same number in the next",
        "not_joined": "people in the shared frames of one of two pieces who fit nobody of the other",
    },
)
class TrackPeople:
    """Find the people in each tile of a video and follow each one: a box per person and frame, with a number.

    `tiles` says where to look and when: the output of `video.tiles`, or any `Intervals` on the video's clock, a row
    without columns being the whole frame. `people` has a row per person, tile, and analyzed frame, labeled by the tile,
    from the frame's time to the next one's. A frame with nobody is one row with `person_present` and `n_people` 0 and
    the rest missing (NaN). The frames looked at are the first at or after each instant of the rate `fps`, 10 frames a
    second when none is given, or every frame of a slower video.

    The columns: `person_present`; `n_people`, the number of people found in the tile; `track`, the person's number;
    `person_score`, how sure the model is that the person is in this frame, from 0 to 1; and the box around what is
    seen of the person (`person_x`, `person_y`, `person_width`, `person_height`), in pixels of the video at the size
    of its first frame, as the boxes in `tiles`. The masks that the boxes are read from are not kept.

    `track` is a whole number from 1 on. No two tiles have one in common, and each recording starts again: track 1 of
    one is nobody of another. A number says nothing about who the person is. A frame in which the person was not found
    has no row for them: nothing is filled in.

    The video is followed in pieces that share some frames with the next. A person of one piece and one of the next get
    the same number when their boxes overlap by at least `join_overlap`, as a mean over the shared frames in which both
    pieces found the person: two frames or more, unless the earlier piece had them in one alone. Where more than
    one pair fits, the one with the largest overlap summed over the frames goes first. Two pieces share at least two
    frames, also at a rate that takes fewer in `shared_s` seconds. Someone hidden in all the shared frames gets a
    new number, and nothing shows that the two are one. `tracks` has a row for each number, from its first box to
    its last, with the number of its `boxes`, the `longest_gap` without one in seconds, how many `joins` of two
    pieces it goes over, the `lowest_join_overlap` of those (that mean; NaN without a join), and `ended_unclear`, 1
    where the person was in the shared frames and nobody in the next piece fit. The result's record, under
    `senselab:validation`, counts the `pieces`, the people `joined`, and those of either piece who were
    `not_joined`, beside how much time was covered (`covered_ns`) and which instants of the rate have no frame of
    their own (`held_frames`, `late_frames`, `passed_over`).

    Meta gives SAM 3 to those who sign up on the Hugging Face Hub and whom it approves, under a license of its own with
    conditions on use. The license policy refuses it until you allow it: `sl.LicensePolicy(accept={"facebook/sam3"})`.

    Limits: a track can go over to someone else, and nothing shows it. Someone who comes back within a piece often
    keeps the number; after it, always gets a new one. Each tile is a camera of its own, and one that moves on the
    screen starts anew. A cut within a tile is not looked for: give each shot as a tile of its own name to be sure that
    no track goes over it.

    A rotation that the file states, as many phone videos do, is applied: frames are upright. A file that states a
    mirroring, an angle that is no multiple of 90 degrees or a rotation that changes is refused. Frames of another size
    are measured at the first frame's; another shape is refused, and so is a box that is not inside the frame.
    """

    inputs = {"video": Video, "tiles": Intervals}
    outputs = {"people": Intervals, "tracks": Intervals}
    Params = TrackPeopleParams
