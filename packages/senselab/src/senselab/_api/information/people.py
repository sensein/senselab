"""What `video.track_people` tells you."""

from senselab._api.information.shared import CAMERAS, NS, TILES_IN
from senselab._api.information.types import CODE_EXAMPLES, About, Output

ABOUT: dict[str, About] = {
    "video.track_people": About(
        questions=("events-in-video",),
        inputs={
            "video": "The video that shows the people.",
            "tiles": TILES_IN,
        },
        outputs={
            "people": Output(
                measures="Each person found in each tile: a number that stays the same (`track`), a box around what is "
                "seen of the person, and how sure the model is, with the number of people found (`n_people`).",
                units=f"{NS} on the video's clock; boxes in pixels of the upright frame; the rest without a unit.",
                resolution="One row per person, tile, and analyzed frame: 10 frames a second unless you set `fps`, or "
                "every frame of a slower video. A tile without a person is one row.",
                columns={"transformers": "senselab.video.tasks.track_people.transformers:COLUMNS"},
            ),
            "tracks": Output(
                measures="Each number: how many boxes it has, the longest time without one, how many `joins` of two "
                "pieces of the video it goes over, the lowest overlap of those joins (`lowest_join_overlap`, NaN "
                "without one), and whether nobody in the next piece fit (`ended_unclear`).",
                units=f"{NS} on the video's clock; `longest_gap` in s; the rest without a unit.",
                resolution="One row per number, from its first box to the end of its last.",
                columns={"transformers": "senselab.video.tasks.track_people.transformers:TRACKS"},
            ),
        },
        use="Following each person in view through a video, to measure one of them alone. It finds the people itself, "
        "where `video.track` follows boxes that you give.",
        limits=(
            "Counted by a script of ours that ran the model on the frames themselves, at 10 a second, in 12 videos of "
            "dancers (105 people) and 14 of pedestrians (462, labels 5 times a second): it found 94 and 80 % of the "
            "labeled bodies, with 1 second shared by two pieces in place of 2. "
            "A track went over to someone else 257 and 269 times, which is for each dancer about once "
            "in 18 seconds, and for each pedestrian about once in 15 seconds. People got 71 and 188 new tracks. The "
            "share of boxes that are right when each person has one track (IDF1) was 75.1 and 65.6 %.",
            "Known trackers on the boxes of a person detector, RT-DETR, in the same videos: IDF1 at most 41.3 and "
            "51.5 % (C-BIoU). On the labeled boxes themselves, which no detector gives, at most 59.7 % (ByteTrack) "
            "and 68.1 % (C-BIoU), so with perfect boxes C-BIoU was better in the crowds.",
            "Of the people who were away for a second or longer, 48 of 102 dancers and 245 of 465 pedestrians had the "
            "same number again. After the end of a piece someone who comes back always has a new one.",
            "A track that goes over to someone else shows nowhere. Look at the video before you use a track for one "
            "person, first where `ended_unclear` is 1, `lowest_join_overlap` is near `join_overlap`, or people "
            "overlap.",
            "It also finds people whom nobody labeled, such as those who watch in the background, and it misses "
            "small ones in a crowd.",
            "The box is around what is seen of the person: smaller behind a table, larger with an arm stretched out.",
            "Speed and memory depend on the number of people, not on the length: on an H100, 4 to 8 frames a second "
            "and 3 to 6 gigabytes with up to 19 people, and 2 to 6 frames a second and up to 14 gigabytes in crowds, "
            "where PyTorch set aside up to 38 gigabytes of a card that had them. Ten minutes with up to 24 people took "
            "20 minutes, and never more than 6 gigabytes. A longer `piece_s` finds more of those who come back and "
            "takes more of both.",
            "The frames of a piece are held in ordinary memory, for each tile: 12 seconds, which is about 0.7 "
            "gigabytes for a 16:9 tile at 10 frames a second, and more in proportion at a higher `fps` (2.0 gigabytes "
            "at 30). A tile under 1792 pixels wide takes less.",
            'If the GPU runs out of memory, follow shorter pieces: `backend_params={"transformers": {"settings": '
            '{"piece_s": 5}}}`. On a 51 second public video of many pedestrians, the most memory held fell from '
            "18 to 13 gigabytes, with 142 numbers instead of 122.",
            "A cut within a tile is not looked for, and a track can go over it. `video.sample_frames` finds cuts; give "
            "each shot as a tile with a name of its own.",
            "Children were not measured in videos. In 2,100 pictures of Open Images V7 it found 94 % of 1,004 "
            "labeled children and 96 % of 1,593 adults.",
            "Refused until you allow it, in the class `unknown`, as the license of SAM 3 sets conditions on use. It "
            "allows research and commercial use; you must follow the laws that apply, privacy and data protection "
            "laws among them, and trade controls; no military, weapons, nuclear, or espionage use; no reverse "
            "engineering; a publication names SAM 3. "
            '`sl.use(config=sl.RunConfig(licenses=sl.LicensePolicy(accept={"facebook/sam3"})))` allows it.',
            "On a public test video of this repository (5 seconds: a video call of seven adults), it found the 7 "
            "people of a hand count, each with one number in all 52 frames looked at; `video.face_boxes` with "
            "`video.track` gave 7 tracks, one from 1.7 seconds on. Nobody crosses or leaves, and it is shorter "
            "than a piece. It took 71 seconds with loading the model, and 4 gigabytes of an A100.",
            "Counted by program on the function as packaged, in MP4 copies of the 12 videos of dancers, a hard case: "
            "a dancer's number changed about once in 16 seconds (268 times). Most changes (230) and nearly all of "
            "those to someone else (189 of 198) were within a piece. Where two pieces meet, a number changed about 1 "
            "time in 11 (38 of 414), mostly to a new one (29). It found 94 % of the labeled bodies, with an IDF1 of "
            "73.9 %. In crowds of pedestrians about 1 in 3 changed there (99 of 275, 56 to a new one). Calm scenes "
            "longer than a piece were not measured.",
            "Masks are not kept. Someone hidden where two pieces of the video meet can get a new number.",
            CAMERAS,
        ),
        backends={
            "transformers": "The only backend: SAM 3, on an NVIDIA GPU; a run on the CPU is refused. Meta gives the "
            "model to those who sign up on the Hugging Face Hub, accept its license, and are approved: set a token of "
            "that account.",
        },
        example=CODE_EXAMPLES["video.track_people"],
    ),
}
