# `video.track_people`

Each person found in each tile: a number that stays the same (`track`), a box around what is seen of the person, and how sure the model is, with the number of people found (`n_people`).

**Helps answer:** [What is in the video, and when do events happen?](../questions/events-in-video/index.html)

**Used for:** Following each person in view through a video, to measure one of them alone. It finds the people itself, where `video.track` follows boxes that you give.

<div class="glance" markdown="1">

- **Runs on:** NVIDIA GPU
- **Default model:** `facebook/sam3`, LicenseRef-SAM, needs a sign-up; commercial use: yes
- **Refused until you allow it:** `facebook/sam3` ([why and how](../concepts.html#licenses))
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-video-track-people)

</div>

## What you get

### `people` (Intervals)

Each person found in each tile: a number that stays the same (`track`), a box around what is seen of the person, and how sure the model is, with the number of people found (`n_people`).

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the video's clock; boxes in pixels of the upright frame; the rest without a unit.
- **Time resolution:** One row per person, tile, and analyzed frame: 10 frames a second unless you set `fps`, or every frame of a slower video. A tile without a person is one row.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

<details markdown="1">
<summary>8 columns from the <code>transformers</code> backend, with their units</summary>

| Column | Unit |
|---|---|
| `person_present` | 1 |
| `n_people` | 1 |
| `track` | 1 |
| `person_score` | 1 |
| `person_x` | px |
| `person_y` | px |
| `person_width` | px |
| `person_height` | px |

</details>

### `tracks` (Intervals)

Each number: how many boxes it has, the longest time without one, how many `joins` of two pieces of the video it goes over, the lowest overlap of those joins (`lowest_join_overlap`, NaN without one), and whether nobody in the next piece fit (`ended_unclear`).

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the video's clock; `longest_gap` in s; the rest without a unit.
- **Time resolution:** One row per number, from its first box to the end of its last.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

<details markdown="1">
<summary>6 columns from the <code>transformers</code> backend, with their units</summary>

| Column | Unit |
|---|---|
| `track` | 1 |
| `boxes` | 1 |
| `longest_gap` | s |
| `joins` | 1 |
| `lowest_join_overlap` | 1 |
| `ended_unclear` | 1 |

</details>

## Example

```python
import numpy
from senselab_core.kernel.results import Intervals
from senselab_core.runtime.video_io import open_video

import senselab as sl

# SAM 3 has a license of its own: accept it on the Hugging Face Hub, and allow it here.
sl.use(config=sl.RunConfig(licenses=sl.LicensePolicy(accept={"facebook/sam3"})))

# One camera: the whole frame, from the start to past the end (a day, in nanoseconds).
video = open_video("home.mp4")
day_ns = 24 * 3600 * 1_000_000_000
whole = Intervals(
    start_ns=[0], end_ns=[day_ns], label=["camera"], clock_id=video.anchor.clock_id, time_step_ns=1
)
result = sl.video.track_people(video, whole)
people, tracks = result.outputs["people"], result.outputs["tracks"]

# A recorded call: a tile per camera. Look at the tiles before you use them.
tiles = sl.video.tiles("call.mp4").outputs["tiles"]
result = sl.video.track_people("call.mp4", tiles)

# The tracks to look at first: those that end where two pieces of the video meet.
unclear = tracks.values[:, tracks.value_names.index("ended_unclear")] == 1
to_check = tracks.values[unclear, tracks.value_names.index("track")]
```

## Limits and accuracy

- Counted by a script of ours that ran the model on the frames themselves, at 10 a second, in 12 videos of dancers (105 people) and 14 of pedestrians (462, labels 5 times a second): it found 94 and 80 % of the labeled bodies, with 1 second shared by two pieces in place of 2. A track went over to someone else 257 and 269 times, which is for each dancer about once in 18 seconds, and for each pedestrian about once in 15 seconds. People got 71 and 188 new tracks. The share of boxes that are right when each person has one track (IDF1) was 75.1 and 65.6 %.
- Known trackers on the boxes of a person detector, RT-DETR, in the same videos: IDF1 at most 41.3 and 51.5 % (C-BIoU). On the labeled boxes themselves, which no detector gives, at most 59.7 % (ByteTrack) and 68.1 % (C-BIoU), so with perfect boxes C-BIoU was better in the crowds.
- Of the people who were away for a second or longer, 48 of 102 dancers and 245 of 465 pedestrians had the same number again. After the end of a piece someone who comes back always has a new one.
- A track that goes over to someone else shows nowhere. Look at the video before you use a track for one person, first where `ended_unclear` is 1, `lowest_join_overlap` is near `join_overlap`, or people overlap.
- It also finds people whom nobody labeled, such as those who watch in the background, and it misses small ones in a crowd.
- The box is around what is seen of the person: smaller behind a table, larger with an arm stretched out.
- Speed and memory depend on the number of people, not on the length: on an H100, 4 to 8 frames a second and 3 to 6 gigabytes with up to 19 people, and 2 to 6 frames a second and up to 14 gigabytes in crowds, where PyTorch set aside up to 38 gigabytes of a card that had them. Ten minutes with up to 24 people took 20 minutes, and never more than 6 gigabytes. A longer `piece_s` finds more of those who come back and takes more of both.
- The frames of a piece are held in ordinary memory, for each tile: 12 seconds, which is about 0.7 gigabytes for a 16:9 tile at 10 frames a second, and more in proportion at a higher `fps` (2.0 gigabytes at 30). A tile under 1792 pixels wide takes less.
- If the GPU runs out of memory, follow shorter pieces: `backend_params={"transformers": {"settings": {"piece_s": 5}}}`. On a 51 second public video of many pedestrians, the most memory held fell from 18 to 13 gigabytes, with 142 numbers instead of 122.
- A cut within a tile is not looked for, and a track can go over it. `video.sample_frames` finds cuts; give each shot as a tile with a name of its own.
- Children were not measured in videos. In 2,100 pictures of Open Images V7 it found 94 % of 1,004 labeled children and 96 % of 1,593 adults.
- Refused until you allow it, in the class `unknown`, as the license of SAM 3 sets conditions on use. It allows research and commercial use; you must follow the laws that apply, privacy and data protection laws among them, and trade controls; no military, weapons, nuclear, or espionage use; no reverse engineering; a publication names SAM 3. `sl.use(config=sl.RunConfig(licenses=sl.LicensePolicy(accept={"facebook/sam3"})))` allows it.
- On a public test video of this repository (5 seconds: a video call of seven adults), it found the 7 people of a hand count, each with one number in all 52 frames looked at; `video.face_boxes` with `video.track` gave 7 tracks, one from 1.7 seconds on. Nobody crosses or leaves, and it is shorter than a piece. It took 71 seconds with loading the model, and 4 gigabytes of an A100.
- Counted by program on the function as packaged, in MP4 copies of the 12 videos of dancers, a hard case: a dancer's number changed about once in 16 seconds (268 times). Most changes (230) and nearly all of those to someone else (189 of 198) were within a piece. Where two pieces meet, a number changed about 1 time in 11 (38 of 414), mostly to a new one (29). It found 94 % of the labeled bodies, with an IDF1 of 73.9 %. In crowds of pedestrians about 1 in 3 changed there (99 of 275, 56 to a new one). Calm scenes longer than a piece were not measured.
- Masks are not kept. Someone hidden where two pieces of the video meet can get a new number.
- Each tile is one camera's picture, from its own place and with its own lens: do not compare positions or sizes between tiles, and do not conclude that two people look at each other. The tiles share the recording's clock, but each picture came with a delay of its own, which is not known. A tile is not a person: several can be in it.

<a id="choosing-a-backend"></a>

## Choosing a model

**The default model.** A default model is chosen because most people can use it, not for best performance. This one is an exception: it needs a sign-up on Hugging Face, and a run refuses `facebook/sam3` until you accept the terms, and it needs an NVIDIA GPU. Why this one: Its license, the SAM License, allows commercial use with conditions on what it is used for; no other model here does this task. `video.face_boxes` with `video.track` follows faces without a sign-up or a GPU. No more accurate model is recorded here. [How to choose another](../concepts.html#default-models).

Name a model as `model=sl.video.track_people.models.<name>`, or give its id and commit as the last column of the table below writes it; `print(sl.video.track_people.models)` shows the table in short. The model picks the backend: among backends that serve the model, the first listed runs, unless the execution profile's `stack_preferences` name another ([Concepts](../concepts.html#choosing-a-backend)).

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `transformers` | The only backend: SAM 3, on an NVIDIA GPU; a run on the CPU is refused. Meta gives the model to those who sign up on the Hugging Face Hub, accept its license, and are approved: set a token of that account. | own env `video-transformers` | cuda | 8.4 GB | unknown | yes |

Models:

| Name | Default | License | Commercial use | Runs by default | Sign-up | GPU | What it gives | Longest input | Backends | Model |
|---|---|---|---|---|---|---|---|---|---|---|
| `SAM3` | yes | LicenseRef-SAM | yes | refused until you allow it | needed | needed | a box of each person in each frame, followed over time | - | transformers | `facebook/sam3@3c879f39826c281e95690f02c7821c4de09afae7` |

Refused until you allow it, for its license: `facebook/sam3`. [Licenses](../concepts.html#licenses) says why and how.

<a id="api-details"></a>

## Settings and programming details

Find the people in each tile of a video and follow each one: a box per person and frame, with a number.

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

`senselab.video.track_people(...)` runs the task once. `senselab.video.TrackPeople(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "video.track_people", "inputs": {"video": "<path>", "tiles": "<object>"}, "params": {}, "model": "facebook/sam3@3c879f39826c281e95690f02c7821c4de09afae7", "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `video` | `Video` | The video that shows the people. Give a path to a local file, read when the call runs, or the Video object. |
| `tiles` | `Intervals` | Where to look and when: the output of `video.tiles`, or any spans of the video to look at the whole frame. Give the Intervals object as its format schema gives it; a string is not read as a path. |

### Settings

Params of `video.track_people`: the rate `fps`, and the word for what is followed.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `fps` | integer or number or string or null | `null` | Take the first frame at or after each instant of this rate, by the frames' own times and each frame once: a ratio such as `10000/1001`, or an int or float (`5`, `12.5`), kept as the reduced fraction. A rate that divides a constant frame rate takes every `d`th frame; one above the frame rate takes every frame. None: the backend's `max_fps`. |
| `prompt` | string | `"person"` | What is followed, as a short English noun phrase. |

Constraints between inputs or settings:

- `{"kind": "inputs_agree", "ports": ["video", "tiles"], "property": "clock_id"}`

### Settings of one backend

Params of the `transformers` backend, given as `backend_params={"transformers": {...}}`:

| Param | Type | Default | Meaning |
|---|---|---|---|
| `settings` | object | `{"max_fps": 10.0, "tile_width": 1792, "piece_s": 10.0, "shared_s": 2.0, "join_overlap": 0.5, "least_part": 0.05}` |  |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `transformers` | 1 | (Apache-2.0) AND (Apache-2.0 AND CNRI-Python) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (ISC) AND (LicenseRef-NVIDIA-Proprietary) AND (MIT) AND (MIT-CMU) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[video.track_people.json](video.track_people.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.

### What the record of a result counts

- The result's record, under `senselab:validation`, counts: `held_frames`, instants of the rate at which no new frame was there and the one before was still on screen; `late_frames`, instants whose frame may be one too late, by the rounding of the frame times; `passed_over`, instants that a frame is just too early for, so that the next one was taken; `covered_ns`, nanoseconds that the frames read cover; `pieces`, stretches of a tile that were followed in one go; `joined`, people of one piece who have the same number in the next; `not_joined`, people in the shared frames of one of two pieces who fit nobody of the other.
