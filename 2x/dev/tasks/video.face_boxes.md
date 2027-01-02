# `video.face_boxes`

Each face found in each tile: its box and the detector's score, with the number of faces found (`n_faces`). `retinaface` also gives the eyes, the nose, and the corners of the mouth; `yunet` the same; `mediapipe` the eyes, the nose, the middle of the mouth, and the ears; `metrika`, the default, gives no points.

**Helps answer:** [What is in the video, and when do events happen?](../questions/events-in-video/index.html)

**Used for:** Counting the faces in view over time, and saying where they are. It does not say who they are or what they show.

<div class="glance" markdown="1">

- **Runs on:** CPU, NVIDIA GPU
- **Default model:** `metrika-labs/FaceDetector-medium`, Apache-2.0, no sign-up; commercial use: yes
- **Refused until you allow it:** `akhaliq/RetinaFace-R50`, `opencv/face_detection_yunet` ([why and how](../concepts.html#licenses))
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-video-face-boxes)

</div>

## What you get

### `faces` (Intervals)

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the video's clock; boxes and points in pixels of the upright frame; scores without a unit; `face_height_read` in pixels of the picture the face was found in.
- **Time resolution:** One row per face, tile and analyzed frame: 2 frames a second unless you set `fps`, or every frame of a slower video. A tile without a face is one row.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

<details markdown="1">
<summary>8 columns from the <code>metrika</code> backend, with their units</summary>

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

</details>

<details markdown="1">
<summary>18 columns from the <code>retinaface</code> backend, with their units</summary>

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

<details markdown="1">
<summary>18 columns from the <code>yunet</code> backend, with their units</summary>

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

<details markdown="1">
<summary>20 columns from the <code>mediapipe</code> backend, with their units</summary>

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
| `mouth_x` | px |
| `mouth_y` | px |
| `right_ear_x` | px |
| `right_ear_y` | px |
| `left_ear_x` | px |
| `left_ear_y` | px |

</details>

## Example

```python
from senselab_core.kernel.results import Intervals
from senselab_core.runtime.video_io import open_video

import senselab as sl

# One camera: the whole frame, from the start to past the end (a day, in nanoseconds).
video = open_video("home.mp4")
day_ns = 24 * 3600 * 1_000_000_000
whole = Intervals(
    start_ns=[0], end_ns=[day_ns], label=["camera"], clock_id=video.anchor.clock_id, time_step_ns=1
)
faces = sl.video.face_boxes(video, whole).outputs["faces"]

# A recorded call: a tile per camera. Look at the tiles before you use them.
tiles = sl.video.tiles("call.mp4").outputs["tiles"]
faces = sl.video.face_boxes("call.mp4", tiles).outputs["faces"]

# How many faces each tile shows at each time: the same number in each of its rows then.
n_faces = faces.values[:, faces.value_names.index("n_faces")]
counts = {(str(tile), int(start)): int(n) for tile, start, n in zip(faces.label, faces.start_ns, n_faces)}
```

## Limits and accuracy

- `n_faces` is the number of faces the detector found: people who turn away or stand far off are not in it.
- The default is the most widely usable detector, not the most accurate: Metrika's has the Apache 2.0 license, asks for no sign-up or permission, and runs on an ordinary computer. For more small and turned faces with fewer wrong boxes, take `retinaface` (RetinaFace with a ResNet-50): give its line of the table of models as `model=`.
- COCO val2017, 5,000 pictures, faces found by height in pixels (below 32, 32 to 64, from 32), and wrong boxes per 100 pictures: Metrika 82, 95, and 96 %, with 10; RetinaFace 91, 99, and 99 %, with 2; `mediapipe` 60, 94, and 94 %, with 11; `yunet` at 0.8 72, 93, and 93 %, with 1. From 32 pixels at 10 wrong boxes per 100 pictures, WIDER FACE (12,662 faces): Metrika 73, RetinaFace 90, `yunet` 82, `mediapipe` 57 %; Open Images (4,627 faces): Metrika 80, RetinaFace 87, `yunet` 81, `mediapipe` 75 %.
- Read those figures with their training pictures in mind: Metrika was trained on Open Images, on a part it does not name, so its Open Images figure may be too good; RetinaFace and YuNet were trained on the training part of WIDER FACE. COCO was not used by either Metrika or RetinaFace as far as is known. The figures are of single pictures, not of video, and were made with our own scripts, which search and merge boxes a little differently from senselab; senselab reads a tile at 960 pixels wide at most.
- `metrika` shrinks each tile to 640 pixels on its longer side before it searches it: a face 32 pixels high in a 1920 x 1080 video reaches the network at about 11 pixels. The COCO pictures are at most 640 wide, so its 82 % below 32 pixels does not carry over to larger video. `face_height_read`, in pixels of the tile, does not show this, and with `parts: 1` a larger `tile_width` does not help. For small faces set `backend_params={"metrika": {"settings": {"parts": 2}}}`: on COCO it found 97 % of the faces below 32 pixels instead of 82 %, with 37.7 wrong boxes per 100 pictures instead of 10.4.
- Time for one picture, on 8 CPU cores and on an H100: `metrika` 8 and 4 ms, `retinaface` 193 and 12 ms. `metrika` and `retinaface` install torch, several GB on Linux, and have no build for Macs with an Intel processor.
- `yunet` finds more small faces than `metrika` too: at 0.6, its packaged threshold, 93 % of the COCO faces below 32 pixels, with 8.5 wrong boxes per 100 pictures. In 25 videos of dancers, whose faces are small and often turned away, `mediapipe` gave the least usable tracks in `video.track`: 8,471 new tracks in 40,488 boxes, where `yunet` gave 3,874 in 50,127 at 0.8, and 8,059 in 91,633 at 0.6. `metrika` and `retinaface` were not compared on tracks.
- A low `score_threshold` keeps more true faces and more wrong boxes. `signal.select_rows` drops rows by `face_score` later; a face that was not found cannot be brought back.
- In every backend two boxes that share more than 0.3 of the area they cover together (`face_overlap`) are taken for one face, and in `metrika`, `retinaface`, and `mediapipe` a box of which more than 0.6 lies in another (`face_share`) too: a face in front of a much larger one can be left out. `n_faces` does not say so. With `yunet`, a face close to the camera, higher than 480 pixels, can also hide one in front of it: a row whose `face_height_read` is well above 480 is worth a look.
- A face on a poster, a screen or a photograph in the room is a face, and a box need not be a face: look at `face_score`.
- Nothing says who a face is, and the order of the rows says nothing about it.
- Each tile is one camera's picture, from its own place and with its own lens: do not compare positions or sizes between tiles, and do not conclude that two people look at each other. The tiles share the recording's clock, but each picture came with a delay of its own, which is not known. A tile is not a person: several can be in it.
- `retinaface` and `yunet` are refused until you allow them. Nobody states terms for the weights of `retinaface`; YuNet's file has the MIT license; both were trained on WIDER FACE, pictures with non-commercial terms.

<a id="choosing-a-backend"></a>

## Choosing a model

**The default model.** A default model is chosen because most people can use it, not for best performance. Why this one: Its license is Apache-2.0, it needs no sign-up, and it runs on a CPU or an NVIDIA GPU. More accurate where it was measured: `akhaliq/RetinaFace-R50`, which found 97 % of the faces under 32 pixels high, against 77 % for the default, and 99 % of the larger ones, against 94 %, at 5 wrong boxes in 100 pictures of COCO, and is refused until you accept its terms ([source](https://github.com/sensein/senselab/discussions/1278)). [How to choose another](../concepts.html#default-models).

Name a model as `model=sl.video.face_boxes.models.<name>`, or give its id and commit as the last column of the table below writes it; `print(sl.video.face_boxes.models)` shows the table in short. The model picks the backend: among backends that serve the model, the first listed runs, unless the execution profile's `stack_preferences` name another ([Concepts](../concepts.html#choosing-a-backend)).

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `metrika` (stack `torch-face`) | The default: Metrika's FaceDetector Medium, on a GPU or the CPU. Apache 2.0, no permission; boxes and scores, no points. | own env `torch-face` | cuda, cpu | 0.8 GB | yes | yes |
| `mediapipe` | MediaPipe's full-range face detector, on the CPU, in the tile whole and in 2 x 2 overlapping parts (`parts`). It is made for faces within about 5 meters, asks for no permission, gives the ears too, and does not run on Linux on ARM. | own env `mediapipe-face` | cpu | - | yes | yes |
| `retinaface` (stack `torch-face`) | RetinaFace with a ResNet-50, on a GPU or the CPU, and slower on a CPU. It finds more small and turned faces with fewer wrong boxes, gives five points, and asks for your permission. | own env `torch-face` | cuda, cpu | 1.8 GB | yes | unknown |
| `yunet` (stack `opencv-face`) | OpenCV's YuNet, on the CPU, as in `video.face_embeddings`. It finds more small and distant faces than `metrika` and `mediapipe` (on COCO below 32 pixels, 93 % at its threshold of 0.6), and asks for your permission. | own env `opencv-face` | cpu | - | yes | yes |

Models:

| Name | Default | License | Commercial use | Runs by default | Sign-up | GPU | What it gives | Longest input | Backends | Model |
|---|---|---|---|---|---|---|---|---|---|---|
| `MetrikaFaceDetector` | yes | Apache-2.0 | yes | yes | no | optional | face boxes and scores, without points | - | metrika | `metrika-labs/FaceDetector-medium@c5daea0ecaa32d8234011081983b379c7d7a17dd` |
| `RetinaFace` |  | LicenseRef-none-stated; nobody states terms for these weights, and they were trained on WIDER FACE, whose page (http://shuoyang1213.me/WIDERFACE/) says "Creative Common License (cc by-nc-nd)" | unknown | refused until you allow it | no | optional | face boxes, scores, and five points; more small and turned faces | - | retinaface | `akhaliq/RetinaFace-R50@4d828b4f30bb721ab59957024abecd42ffe88a13` |
| `BlazeFace` |  | Apache-2.0 | yes | yes | no | not used | face boxes, scores, and points with the ears, within about 5 meters | - | mediapipe | `litert-community/MediaPipe-FaceDetector-BlazeFace-Full-Range@6bc74b6a14695b84caafcfb763b14ee633f02f60` |
| `YuNet` |  | MIT; its card points for the training to https://github.com/ShiqiYu/libfacedetection.train, which trains on WIDER FACE, a data set with non-commercial terms (CC BY-NC-ND 4.0 by the notice of py-feat/retinaface_r34) | yes | refused until you allow it | no | not used | face boxes, scores, and five points; more small and distant faces | - | yunet | `opencv/face_detection_yunet@3cc26e7f1014a5ee5d74a42acee58bafc9d0a310` |

Refused until you allow it, for its license: `akhaliq/RetinaFace-R50`, `opencv/face_detection_yunet`. [Licenses](../concepts.html#licenses) says why and how.

<a id="api-details"></a>

## Settings and programming details

Find every face in each tile of a video, frame by frame: how many there are, where, and the detector's score.

`tiles` says where to look and when: the output of `video.tiles`, or any `Intervals` on the video's clock, a row
without columns being the whole frame. Rows with columns, but not `x`, `y`, `width` and `height`, are refused.
`faces` has a row per face, tile, and analyzed frame, labeled by the tile, from the frame's time to the next one's.
A tile with no face found is one row with `face_present` and `n_faces` 0 and the rest missing (NaN); a frame that
was not analyzed has no row. The frames looked at are the first at or after each instant of the rate `fps`, 2 frames
a second when none is given, or every frame of a slower video.

The columns: `face_present`; `n_faces`, the number of faces found in the tile; `face_score`, the detector's score;
the face's box (`face_x`, `face_y`, `face_width`, `face_height`), in pixels of the video at the size of its first
frame, as the boxes in `tiles`; and `face_height_read`, the height of the face in the picture it was found in, in
pixels of that picture. Backend `metrika`, the default, gives no points. The others add those of the `right_eye`,
`left_eye` and `nose`, right and left being the person's, and `retinaface` and `yunet` (whose rows are those of
`video.face_embeddings`) `mouth_right` and `mouth_left`, `mediapipe` the middle of the `mouth`, the `right_ear` and
the `left_ear`. A box can pass the edge of its tile.

Nothing says who a face is: the rows of a tile are in the detector's order, which can change from frame to frame,
and rows of one tile overlap in time when it has several faces.

Limit: faces that overlap can be given as one. Two boxes that share more than the backend's `face_overlap` (0.3)
of the area they cover together are taken for one face. `metrika`, `retinaface`, and `mediapipe` also take a box
that lies in another by more than their `face_share` (0.6) for the same face. With `yunet`, of a face close to
the camera, higher than its `close_height` (480), and one in front of it, a wrong box can stand in the place of
the one in front, or that one is left out. `n_faces` shows none of this.

The result's record, under `senselab:validation`, says how much time of the tiles was covered
(`covered_ns`), and how many instants of the rate have no frame of their own (`held_frames`), one that may be too
late (`late_frames`) or one after a frame that reads just too early (`passed_over`), and where.

A rotation that the file states, as many phone videos do, is applied: frames are upright, and the boxes in `tiles`
are read in its pixels. A file that states a mirroring, an angle that is no multiple of 90 degrees or a rotation
that changes is refused. Frames of another size are measured at the first frame's; another shape is refused, and so
is a box that is not inside the frame.

A tile is not a person: several can be in it. A call that leaves out `tiles` is refused with an example: one row
over the whole frame for a video of one camera, and `video.tiles` for a call.

`senselab.video.face_boxes(...)` runs the task once. `senselab.video.FaceBoxes(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "video.face_boxes", "inputs": {"video": "<path>", "tiles": "<object>"}, "params": {}, "model": "metrika-labs/FaceDetector-medium@c5daea0ecaa32d8234011081983b379c7d7a17dd", "backend_params": {}}`.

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

Params of the `metrika` backend, given as `backend_params={"metrika": {...}}`:

| Param | Type | Default | Meaning |
|---|---|---|---|
| `settings` | object | `{"max_fps": 2.0, "tile_width": 960, "score_threshold": 0.5, "parts": 1, "part_share": 0.6, "face_overlap": 0.3, "face_share": 0.6}` |  |

Params of the `mediapipe` backend, given as `backend_params={"mediapipe": {...}}`:

| Param | Type | Default | Meaning |
|---|---|---|---|
| `settings` | object | `{"max_fps": 2.0, "tile_width": 960, "score_threshold": 0.5, "parts": 2, "part_share": 0.6, "face_overlap": 0.3, "face_share": 0.6}` |  |

Params of the `retinaface` backend, given as `backend_params={"retinaface": {...}}`:

| Param | Type | Default | Meaning |
|---|---|---|---|
| `settings` | object | `{"max_fps": 2.0, "tile_width": 960, "score_threshold": 0.8, "parts": 1, "part_share": 0.6, "face_overlap": 0.3, "face_share": 0.6}` |  |

Params of the `yunet` backend, given as `backend_params={"yunet": {...}}`:

| Param | Type | Default | Meaning |
|---|---|---|---|
| `settings` | object | `{"max_fps": 2.0, "tile_width": 960, "score_threshold": 0.6, "face_overlap": 0.3, "close_height": 480, "unseen_height": 400, "close_reduction": 3, "close_share": 0.5}` |  |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `metrika` | 1 | (0BSD) AND (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-2-Clause) AND (BSD-2-Clause-Patent) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (BSD-3-Clause OR GPL-2.0-only) AND (BSD-3-Clause-Clear) AND (FTL OR GPL-2.0-or-later) AND (GPL-2.0-only) AND (GPL-2.0-or-later) AND (IJG AND BSD-3-Clause AND Zlib) AND (LGPL-2.1-or-later) AND (LGPL-3.0-or-later) AND (LGPL-3.0-or-later OR GPL-2.0-or-later) AND (MIT) AND (MIT-CMU) AND (MIT-open-group) AND (MPL-2.0 AND MIT) AND (PSF-2.0) AND (Zlib) AND (libpng-2.0) AND (libtiff) | strong | every value |
| `mediapipe` | 1 | (0BSD) AND (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-2-Clause) AND (BSD-2-Clause-Patent) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (BSD-3-Clause OR GPL-2.0-only) AND (BSD-3-Clause-Clear) AND (FTL OR GPL-2.0-or-later) AND (GPL-2.0-only) AND (GPL-2.0-or-later) AND (GPL-3.0-or-later WITH GCC-exception-3.1) AND (HPND-sell-variant) AND (IJG AND BSD-3-Clause AND Zlib) AND (LGPL-2.1-or-later) AND (LGPL-3.0-only) AND (LGPL-3.0-or-later) AND (LGPL-3.0-or-later OR GPL-2.0-or-later) AND (MIT) AND (MIT AND ISC AND MIT-open-group AND HPND AND HPND-sell-variant) AND (MIT-0) AND (MIT-CMU) AND (MIT-open-group) AND (MPL-2.0 AND MIT) AND (PSF-2.0) AND (Zlib) AND (libpng-2.0) AND (libtiff) | strong | every value |
| `retinaface` | 1 | (0BSD) AND (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-2-Clause) AND (BSD-2-Clause-Patent) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (BSD-3-Clause OR GPL-2.0-only) AND (BSD-3-Clause-Clear) AND (FTL OR GPL-2.0-or-later) AND (GPL-2.0-only) AND (GPL-2.0-or-later) AND (IJG AND BSD-3-Clause AND Zlib) AND (LGPL-2.1-or-later) AND (LGPL-3.0-or-later) AND (LGPL-3.0-or-later OR GPL-2.0-or-later) AND (MIT) AND (MIT-CMU) AND (MIT-open-group) AND (MPL-2.0 AND MIT) AND (PSF-2.0) AND (Zlib) AND (libpng-2.0) AND (libtiff) | strong | every value |
| `yunet` | 2 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-2-Clause) AND (BSD-2-Clause-Patent) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (BSD-3-Clause-Clear) AND (FTL OR GPL-2.0-or-later) AND (GPL-2.0-only) AND (GPL-2.0-or-later) AND (GPL-3.0-or-later WITH GCC-exception-3.1) AND (LGPL-2.1-or-later) AND (LGPL-3.0-or-later) AND (LGPL-3.0-or-later OR GPL-2.0-or-later) AND (MIT) AND (MPL-2.0 AND MIT) AND (PSF-2.0) AND (Zlib) AND (libpng-2.0) | strong | every value |

### Machine-readable

[video.face_boxes.json](video.face_boxes.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 2.

### What the record of a result counts

- The result's record, under `senselab:validation`, counts: `held_frames`, instants of the rate at which no new frame was there and the one before was still on screen; `late_frames`, instants whose frame may be one too late, by the rounding of the frame times; `passed_over`, instants that a frame is just too early for, so that the next one was taken; `covered_ns`, nanoseconds that the frames read cover.
