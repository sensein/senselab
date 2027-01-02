# `video.face_embeddings`

Each face found in each tile: its box, the detector's score, and the places of the eyes, the nose and the corners of the mouth, with the number of faces found (`n_faces`).

**Helps answer:** [What is in the video, and when do events happen?](../questions/events-in-video/index.html)

**Used for:** Seeing which faces of a recording, or of several, are the same person's, such as how long each person is in view. The task compares nobody itself: `signal.group_embeddings` does.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** `opencv/face_recognition_sface`, Apache-2.0, no sign-up; commercial use: yes
- **Refused until you allow it:** `opencv/face_recognition_sface`, `opencv/face_detection_yunet` ([why and how](../concepts.html#licenses))
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-video-face-embeddings)

</div>

## What you get

### `faces` (Intervals)

Each face found in each tile: its box, the detector's score, and the places of the eyes, the nose and the corners of the mouth, with the number of faces found (`n_faces`).

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the video's clock; boxes and points in pixels of the upright frame; scores without a unit; `face_height_read` in pixels of the picture the face was found in.
- **Time resolution:** One row per face, tile and analyzed frame: 2 frames a second unless you set `fps`, or every frame of a slower video. A tile without a face is one row.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

<details markdown="1">
<summary>18 columns from the <code>sface</code> backend, with their units</summary>

| Column | Unit |
|---|---|
| `face_present` | 1 |
| `n_faces` | 1 |
| `face_score` | 1 |
| `face_x` | px |
| `face_y` | px |
| `face_width` | px |
| `face_height` | px |
| `face_height_read` | px |
| `right_eye_x` | px |
| `right_eye_y` | px |
| `left_eye_x` | px |
| `left_eye_y` | px |
| `nose_x` | px |
| `nose_y` | px |
| `mouth_right_x` | px |
| `mouth_right_y` | px |
| `mouth_left_x` | px |
| `mouth_left_y` | px |

</details>

### `embeddings` (EmbeddingRows)

A vector for each row of `faces`, in the same order, made to tell people apart: those of one person's face should be more alike than those of two. On photographs of ten adults they were, with some overlap.

- **Units:** 128 numbers of length 1, without a unit; compare two by their cosine.
- **Time resolution:** The rows of `faces`. A row without a face (`no-face`), with one too small to be read (`too-small`), or for which the model gave no usable numbers (`invalid-vector`) has none.

## Example

```python
import numpy
from senselab_core.kernel.results import EmbeddingRows, Intervals
from senselab_core.runtime.video_io import open_video

import senselab as sl

# One camera, several people: the whole frame, from the start to past the end (a day, in nanoseconds).
video = open_video("home.mp4")
day_ns = 24 * 3600 * 1_000_000_000
whole = Intervals(
    start_ns=[0], end_ns=[day_ns], label=["camera"], clock_id=video.anchor.clock_id, time_step_ns=1
)
found = sl.video.face_embeddings(video, whole).outputs

# A recorded call: a tile per camera. Look at the tiles before you use them.
tiles = sl.video.tiles("call.mp4").outputs["tiles"]
found = sl.video.face_embeddings("call.mp4", tiles).outputs

faces = found["faces"]

# Small and cut faces can end in another person's group, so leave them out first. The two numbers are examples, not
# recommendations: choose them by looking at faces you know. The height is that in the picture the face was found in: a
# close face is found in a copy three times smaller and has 160 or more there, so a number above 160 loses close faces.
# When no face is left, `kept` is empty and grouping refuses it with "there are no rows": ask for `len(kept)` first.
measure = {name: faces.values[:, k] for k, name in enumerate(faces.value_names)}
left, top = measure["face_x"], measure["face_y"]
right, bottom = left + measure["face_width"], top + measure["face_height"]
# The edges are those of each face's tile. `whole`, for one camera, has no box: there they are 0, 0, and the width and
# height of the video, upright.
boxes = tiles.values[:, [tiles.value_names.index(name) for name in ("x", "y", "width", "height")]]
box_of = dict(zip(tiles.label, boxes, strict=True))
x, y, width, height = numpy.array([box_of[tile] for tile in faces.label]).T
inside = numpy.min([left - x, top - y, x + width - right, y + height - bottom], axis=0)
not_cut = inside > 0.01 * height  # leaves out a face that fills the picture, too
kept = numpy.flatnonzero((measure["face_height_read"] >= 80) & not_cut)

# A low score can be a box that is no face, such as a helmet. No limit is known: look at the lowest in the video.
score, height = measure["face_score"], measure["face_height_read"]
for k in kept[numpy.argsort(score[kept])][:20]:
    print("score", score[k], "height", height[k], "at", faces.start_ns[k] / 1e9, "s, x and y", left[k], top[k])

every = found["embeddings"]
chosen = EmbeddingRows(
    vectors=every.vectors[kept], missing=tuple(every.missing[k] for k in kept), space=every.space
)

# Which faces are one person's. No `band` is known for this model, and the numbers here come from no test on faces:
# `signal.group_embeddings` says how to choose them.
groups = sl.signal.GroupEmbeddings(band=(0.4, 0.6))([chosen]).outputs["groups"]
rows = {}
for row, person in zip(groups.row, groups.label, strict=True):
    if person:  # not one that was unsure or left out
        rows.setdefault(person, []).append(kept[row])

# How long each person is in view.
for person, mine in rows.items():
    seen = Intervals(
        start_ns=faces.start_ns[mine],
        end_ns=faces.end_ns[mine],
        label=numpy.full(len(mine), person),
        clock_id=faces.clock_id,
        time_step_ns=faces.time_step_ns,
    )
    spans = sl.signal.spans([seen], op="union").outputs["spans"]
    print(person, (spans.end_ns - spans.start_ns).sum() / 1e9, "s, in", len(spans.start_ns), "stretches")
```

## Limits and accuracy

- The vectors identify people, also ones who did not agree to it. Keep and share them as you do the video.
- Nothing was measured on children, whose faces change quickly, or on relatives, who look alike: they can end in one group, and nothing says so.
- People were compared on 30 photographs of ten adults only, mostly posed and well lit. The median cosine was 0.66 for the 31 pairs of pictures of one person and 0.11 for the 404 pairs of different people. The two overlap: 0.23 to 0.86 for one person, -0.16 to 0.36 for different people. In the two lowest pairs of one person, 0.23 and 0.24, one box was a helmet, the largest box of its picture. This does not say how often two people are taken for one, or one for two, and gives no value to use as a limit or as a `band`.
- The ten people were chosen to differ, and to include pairs alike by sex, age and appearance, but so few show no difference between groups. The pictures were photographs, not frames of a moving, compressed video, and of people in public life, whom the model may have seen in its training.
- Every face found is embedded, whatever its size and turn. Vectors of small, cut, turned or blurred faces can look like another person's. One portrait against itself at 160 pixels high had a cosine of 0.94 at 80 pixels, 0.78 at 40 and 0.62 at 30, and of 0.57 to 0.65 with half of the face cut off: an example, not a limit to use. `face_height_read` has the height the model saw; a box within about 1 % of the tile's edge may be that of a cut face.
- Small faces are missed: of one portrait, faces were found from 30 pixels high in a picture 960 wide, from 22 in an upright one, none at 10 or 20. Close faces, higher than 480 pixels, are found in a smaller copy of the tile. The numbers rest on one person, from the front, enlarged for all faces above 115 pixels.
- Faces that overlap can be given as one: two boxes that share more than 0.3 of the area they cover together, the backend's `face_overlap`, are taken for one face, and `n_faces` does not say so. Of a face close to the camera, higher than 480 pixels, and one in front of it, a wrong box can stand in the place of the one in front, and one in front that is found in the large picture only is left out, without a sign. A row whose `face_height_read` is well above 480 is normally a box that the smaller copy of the tile did not confirm: look at it.
- A face on a poster, a screen or a photograph in the room is a face.
- A box need not be a face: in 2 of the 30 photographs one was not, and in 1 of them it was the largest. Look at `face_score`.
- The cards of both models point to training data with non-commercial terms, so both are refused until you allow them. The authors of SFace name CASIA-WebFace, VGGFace2 and MS1MV2, sets of photographs collected from the web; which of them trained this file is not stated.

<a id="choosing-a-backend"></a>

## Choosing a model

**The default model.** A default model is chosen because most people can use it, not for best performance. This one is an exception: a run refuses `opencv/face_recognition_sface` and `opencv/face_detection_yunet` until you accept the terms. Why this one: Its license is Apache-2.0 and it needs no sign-up, but its training data and the face finder it loads have unclear terms; no other model here does this task. No more accurate model is recorded here. [How to choose another](../concepts.html#default-models).

Name a model as `model=sl.video.face_embeddings.models.<name>`, or give its id and commit as the last column of the table below writes it; `print(sl.video.face_embeddings.models)` shows the table in short. The model picks the backend: among backends that serve the model, the first listed runs, unless the execution profile's `stack_preferences` name another ([Concepts](../concepts.html#choosing-a-backend)).

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `sface` (stack `opencv-face`) | The only backend: OpenCV's YuNet and SFace, on the CPU. | own env `opencv-face` | cpu | - | yes | yes |

Models:

| Name | Default | License | Commercial use | Runs by default | Sign-up | GPU | What it gives | Longest input | Backends | Model |
|---|---|---|---|---|---|---|---|---|---|---|
| `SFace` | yes | Apache-2.0; its card points to the authors' repository, whose training data has non-commercial terms | yes | refused until you allow it | no | not used | a vector of each face, to compare faces | - | sface | `opencv/face_recognition_sface@3d7082438a6e4551e840c9b2bb60b71e8da4b524` |

Models a backend loads by itself, which a call does not name:

| Model | Backend | Role | Loaded for | License | Commercial use |
|---|---|---|---|---|---|
| `opencv/face_detection_yunet@3cc26e7f1014a5ee5d74a42acee58bafc9d0a310` | sface | face_detector | every call | MIT | yes |

Refused until you allow it, for its license: `opencv/face_recognition_sface`, `opencv/face_detection_yunet`. [Licenses](../concepts.html#licenses) says why and how.

<a id="api-details"></a>

## Settings and programming details

Find the faces in each tile of a video, frame by frame, and give for each a vector made to tell people apart.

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

The columns are `face_present`; `n_faces`, the number of faces found in the tile; `face_score`, the detector's
score; the face's box, and the points of its `right_eye`, `left_eye`, `nose`, `mouth_right` and `mouth_left`, right
and left being the person's, in pixels of the video at the size of its first frame, as the boxes in `tiles`; and
`face_height_read`, the height of the face in the picture it was found in, in pixels of that picture: the tile as it
is read, or a smaller copy for a close face and one found there only. A box within about 1 % of the tile's edge may
be that of a face the edge cuts, or of a whole one that touches it. Nothing says who a face is: the rows of a tile
are in no fixed order.

There is no smallest size and no largest turn of the head: every face found is embedded, and its row says how large
it was and where. Vectors of small, cut, turned or blurred faces are less like others of the same person, and can
look like another person's. Measured on one portrait against itself at 160 pixels high: the cosine was 0.94 at 80
pixels, 0.78 at 40 and 0.62 at 30, and 0.57 to 0.65 for faces of 80 to 400 pixels with half cut off against the
whole face. This is an example, not a limit to use.

A face is any that the detector takes for one, also on a poster, a screen or a photograph in the room. A person is
not a tile: several can be in one, and one can be in two.

The result's record, under `senselab:validation`, says how much time of the tiles was covered
(`covered_ns`), and how many instants of the rate have no frame of their own (`held_frames`), one that may be too
late (`late_frames`) or one after a frame that reads just too early (`passed_over`), and where.

A rotation that the file states, as many phone videos do, is applied: frames are upright, and the boxes in `tiles`
are read in its pixels. A box that is not inside the frame is refused.

Limit: small faces are missed. The widest tile is read at the backend's `tile_width` (960). Of one portrait in
pictures of that width, faces from 30 pixels high were found, or from 22 in an upright one, and none of 10 or 20. A
close face, higher than the backend's `close_height` (480), is taken from the copy, as the detector misses such
faces or makes their box too low. When a face comes closer, its box and vector change a little more at that height
than elsewhere. These numbers rest on one person, seen from the front, whose picture was enlarged for all faces
above 115 pixels.

Limit: two boxes that share more than the backend's `face_overlap` (0.3) of the area they cover together are taken
for one face, so people whose faces overlap can be one row. And two rare errors with close faces. When a face in
front of a close one is higher than about half of a wrong box that the detector gives the close one in the large
picture, that box can stand in its place. And a face in front that is higher than `close_height` and found in the
large picture only is left out, without a sign. A row whose `face_height_read` is well above 480 is normally a box
of the large picture that the copy did not confirm: look at it.

Limit: nothing was measured on children, whose faces change quickly, or on relatives, whose faces are alike. Do not
take two vectors close to each other for proof of one person.

Limit: the comparison of people was tested on 30 photographs of ten adults only, mostly posed and well lit. The
median cosine was 0.66 for the 31 pairs of pictures of one person and 0.11 for the 404 pairs of different people.
The two overlap: from 0.23 to 0.86 for one person, and from -0.16 to 0.36 for different people. In the two lowest
pairs of one person, 0.23 and 0.24, one box was a helmet, the largest box of its picture. This does not say how
often two people are taken for one, or one for two, and gives no value to use as a limit. The people were chosen to
differ, and to include pairs alike by sex, age and appearance, but ten people show no difference between groups.
They were photographs, not frames of a moving, compressed video, and of people in public life, whom the model may
have seen in its training.

Limit: a box need not be a face. In 2 of the 30 photographs a box was found that is no face, and in 1 of them it was
the largest. Look at `face_score`.

Limit: the cards of both models point to training data with non-commercial terms, so both are refused until you
allow them. Which data trained this file of SFace is not stated; the authors' repository names CASIA-WebFace,
VGGFace2 and MS1MV2, sets of photographs collected from the web.

Limit: nothing fetches the env and the weights ahead of a run, and a plan declared offline is accepted without them.

`senselab.video.face_embeddings(...)` runs the task once. `senselab.video.FaceEmbeddings(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "video.face_embeddings", "inputs": {"video": "<path>", "tiles": "<object>"}, "params": {}, "model": "opencv/face_recognition_sface@3d7082438a6e4551e840c9b2bb60b71e8da4b524", "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `video` | `Video` | The video that shows the faces. Give a path to a local file, read when the call runs, or the Video object. |
| `tiles` | `Intervals` | Where to look and when: the output of `video.tiles`, or any spans of the video to look at the whole frame. Give the Intervals object as its format schema gives it; a string is not read as a path. |

### Settings

Params of a task that reads the tiles of a video at a rate: `fps`, kept as an exact ratio.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `fps` | integer or number or string or null | `null` | Take the first frame at or after each instant of this rate, by the frames' own times and each frame once: a ratio such as `10000/1001`, or an int or float (`5`, `12.5`), kept as the reduced fraction. A rate that divides a constant frame rate takes every `d`th frame; one above the frame rate takes every frame. None: the backend's `max_fps`. |

Constraints between inputs or settings:

- `{"kind": "inputs_agree", "ports": ["video", "tiles"], "property": "clock_id"}`

### Settings of one backend

Params of the `sface` backend, given as `backend_params={"sface": {...}}`:

| Param | Type | Default | Meaning |
|---|---|---|---|
| `settings` | object | `{"max_fps": 2.0, "tile_width": 960, "score_threshold": 0.6, "face_overlap": 0.3, "close_height": 480, "unseen_height": 400, "close_reduction": 3, "close_share": 0.5}` |  |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `sface` | 5 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-2-Clause) AND (BSD-2-Clause-Patent) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (BSD-3-Clause-Clear) AND (FTL OR GPL-2.0-or-later) AND (GPL-2.0-only) AND (GPL-2.0-or-later) AND (GPL-3.0-or-later WITH GCC-exception-3.1) AND (LGPL-2.1-or-later) AND (LGPL-3.0-or-later) AND (LGPL-3.0-or-later OR GPL-2.0-or-later) AND (MIT) AND (MPL-2.0 AND MIT) AND (PSF-2.0) AND (Zlib) AND (libpng-2.0) | strong | every value |

### Machine-readable

[video.face_embeddings.json](video.face_embeddings.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 4.

### What the record of a result counts

- The result's record, under `senselab:validation`, counts: `held_frames`, instants of the rate at which no new frame was there and the one before was still on screen; `late_frames`, instants whose frame may be one too late, by the rounding of the frame times; `passed_over`, instants that a frame is just too early for, so that the next one was taken; `covered_ns`, nanoseconds that the frames read cover.
