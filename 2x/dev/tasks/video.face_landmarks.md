# `video.face_landmarks`

Head pose and position, iris offset, mouth opening, movement and 52 expression scores of each face in each tile, with the number of faces the model could find (`n_faces`).

**Helps answer:** [What emotion or affect is expressed?](../questions/emotion-and-affect/index.html), [What is in the video, and when do events happen?](../questions/events-in-video/index.html)

**Used for:** Following head movement, blinks, mouth movement and expression of each face.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** `litert-community/MediaPipe-FaceLandmarker`, Apache-2.0, no sign-up; commercial use: yes
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-video-face-landmarks)

</div>

## What you get

### `faces` (Intervals)

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the video's clock; degrees, cm, pixels of the upright frame, and ratios or scores without a unit.
- **Time resolution:** One row per face, tile and analyzed frame: 8 frames a second unless you set `fps`, or every frame of a slower video.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

<details markdown="1">
<summary>68 columns from the <code>mediapipe</code> backend, with their units</summary>

| Column | Unit |
|---|---|
| `face_present` | 1 |
| `n_faces` | 1 |
| `motion_energy` | 1 |
| `head_pitch` | deg |
| `head_yaw` | deg |
| `head_roll` | deg |
| `head_x` | cm |
| `head_y` | cm |
| `head_z` | cm |
| `face_x` | px |
| `face_y` | px |
| `face_width` | px |
| `face_height` | px |
| `eye_horizontal` | 1 |
| `eye_vertical` | 1 |
| `mouth_aspect` | 1 |
| `_neutral` | 1 |
| `browDownLeft` | 1 |
| `browDownRight` | 1 |
| `browInnerUp` | 1 |
| `browOuterUpLeft` | 1 |
| `browOuterUpRight` | 1 |
| `cheekPuff` | 1 |
| `cheekSquintLeft` | 1 |
| `cheekSquintRight` | 1 |
| `eyeBlinkLeft` | 1 |
| `eyeBlinkRight` | 1 |
| `eyeLookDownLeft` | 1 |
| `eyeLookDownRight` | 1 |
| `eyeLookInLeft` | 1 |
| `eyeLookInRight` | 1 |
| `eyeLookOutLeft` | 1 |
| `eyeLookOutRight` | 1 |
| `eyeLookUpLeft` | 1 |
| `eyeLookUpRight` | 1 |
| `eyeSquintLeft` | 1 |
| `eyeSquintRight` | 1 |
| `eyeWideLeft` | 1 |
| `eyeWideRight` | 1 |
| `jawForward` | 1 |
| `jawLeft` | 1 |
| `jawOpen` | 1 |
| `jawRight` | 1 |
| `mouthClose` | 1 |
| `mouthDimpleLeft` | 1 |
| `mouthDimpleRight` | 1 |
| `mouthFrownLeft` | 1 |
| `mouthFrownRight` | 1 |
| `mouthFunnel` | 1 |
| `mouthLeft` | 1 |
| `mouthLowerDownLeft` | 1 |
| `mouthLowerDownRight` | 1 |
| `mouthPressLeft` | 1 |
| `mouthPressRight` | 1 |
| `mouthPucker` | 1 |
| `mouthRight` | 1 |
| `mouthRollLower` | 1 |
| `mouthRollUpper` | 1 |
| `mouthShrugLower` | 1 |
| `mouthShrugUpper` | 1 |
| `mouthSmileLeft` | 1 |
| `mouthSmileRight` | 1 |
| `mouthStretchLeft` | 1 |
| `mouthStretchRight` | 1 |
| `mouthUpperUpLeft` | 1 |
| `mouthUpperUpRight` | 1 |
| `noseSneerLeft` | 1 |
| `noseSneerRight` | 1 |

</details>

## Example

```python
import senselab as sl

# One camera: the whole frame, from start to end.
faces = sl.video.face_landmarks("interview.mp4").outputs["faces"]

# A recorded call: a tile per participant. Look at the tiles before you use them.
tiles = sl.video.tiles("call.mp4").outputs["tiles"]
faces = sl.video.face_landmarks("call.mp4", tiles).outputs["faces"]
```

## Limits and accuracy

- Small faces are neither counted nor measured (13 % of the rendered ones in whole pictures of 1280 x 720 were found at a `tile_width` of 640): one photograph, at five places in tiles of 640 and 320 pixels, was always found when the face was 12 % of the tile's longer side wide (37 of 320 pixels; 62 of 640 was enough), and never below 8 %.
- `n_faces` is the number of faces the model could find: 1 does not mean that one person is in view.
- With a limit, the backend's `num_faces`, the model follows the faces it has and looks for no other while it has that many; a frame in which it loses them can have none measured. With 1 it also smooths the measures over time, which assumes one person in the tile. The result's record counts the frames of a tile with more faces than the limit (`frames_over_num_faces`).
- Several faces in a tile are several rows, in no order that says who is who; to take one, choose by its box. Do not join the rows of `video.face_landmarks` and `video.facial_affect` by tile and time alone there: each has the boxes of its own model.
- Each tile is one camera's picture, from its own place and with its own lens: do not compare positions or sizes between tiles, and do not conclude that two people look at each other. The tiles share the recording's clock, but each picture came with a delay of its own, which is not known. A tile is not a person: several can be in it.
- The head's angles are against the line from the face to the camera, fitted for a camera that spans `long_side_fov_deg` (67 unless set) along the tile's longer side. On 432 faces of FairFace turned to places up to 35 degrees off the middle, with each view's own value, they changed by 2.2 degrees in the median and 7.3 at the 90th percentile (with 67 for views of 79 to 121 degrees: 3.4 and 8.1; MediaPipe's own angles: 10.8 and 18.0).
- On rendered heads, whole views of 1280 x 720, yaw was off by 1.9 and 5.9 degrees, and pitch by 3.7 and 8.5 after a fixed offset is removed: pitch reads low by 6 to 7 degrees on them. No pictures of real children with known angles were available.
- A wrong field of view, for a face 20 degrees to the side: a camera of 49 degrees taken as 67 is 2.1 degrees off in yaw and gives 73 % of the distance; one of 95 is 1.4 degrees off and gives 159 %. The distance also assumes a face of standard size.
- To find your camera's value, from the focal length f in 35 mm terms of its specification, for a phone's full-width video: `2 * atan(17.3 / f)`; from a 16:9 webcam's diagonal d: `2 * atan(0.872 * tan(d / 2))`.
- `eye_horizontal` and `eye_vertical` are along and across the line between the eye's corners, so a tilted head reads as an upright one. Far off the middle of the picture the eye is seen at an angle: on a made eye they shift the gaze by up to 1.9 degrees 20 degrees off and 6 at 35.
- Do not give boxes of faces as tiles: each would be taken for a camera's whole picture.
- The smallest size was found on one photograph of one adult; dark scenes and side views were not tested.
- No build for Linux on ARM or for Macs with an Intel processor.

<a id="choosing-a-backend"></a>

## Choosing a model

**The default model.** A default model is chosen because most people can use it, not for best performance. Why this one: Its license is Apache-2.0, it needs no sign-up, and it runs on a CPU. No more accurate model is recorded here. [How to choose another](../concepts.html#default-models).

Name a model as `model=sl.video.face_landmarks.models.<name>`, or give its id and commit as the last column of the table below writes it; `print(sl.video.face_landmarks.models)` shows the table in short. The model picks the backend: among backends that serve the model, the first listed runs, unless the execution profile's `stack_preferences` name another ([Concepts](../concepts.html#choosing-a-backend)).

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `mediapipe` | The only backend: Google's Face Landmarker, on the CPU. | own env `mediapipe-face` | cpu | - | yes | yes |

Models:

| Name | Default | License | Commercial use | Runs by default | Sign-up | GPU | What it gives | Longest input | Backends | Model |
|---|---|---|---|---|---|---|---|---|---|---|
| `MediaPipeFaceLandmarker` | yes | Apache-2.0 | yes | yes | no | not used | head pose, iris offset, mouth opening, and 52 expression scores | - | mediapipe | `litert-community/MediaPipe-FaceLandmarker@cfb66f449dc5cb9f8dada3d52174d4cdae1c9ef1` |

<a id="api-details"></a>

## Settings and programming details

Measure each face in each tile of a video: head pose, eyes, mouth and expression, frame by frame.

`tiles` says where to look and when: the output of `video.tiles`, or any `Intervals` on the video's clock, a row
without columns being the whole frame. Without `tiles`, it is one tile, `T0`, for the whole video, which is
right for a video of one camera. Give it for a recorded call, whose picture shows several cameras. Rows with
columns, but not `x`, `y`, `width` and `height`, are refused. `faces` has a row per face, tile, and analyzed frame,
labeled by the tile, from the frame's time to the next one's. A tile with no face measured is one row with
`face_present` 0 and its measures missing (NaN); a frame that was not analyzed has no row. The frames looked at are
the first at or after each instant of the rate `fps`, 8 frames a second when none is given, or every frame of a
slower video.

Nothing says who a face is: the rows of a tile are in the model's order, which can change from frame to frame, and
rows of one tile overlap in time when it has several faces. To take one of them, choose by its box. Joining these
rows with those of `video.facial_affect` by tile and time alone can mix two people: each task has the boxes of its
own model, and this one misses small faces that the other finds, as said below.

Every face the model finds is measured, and nothing is smoothed over time. The backend's `num_faces` sets a limit.
The model then follows the faces it found first and looks for no other while it has that many, even beside larger
ones; it takes others afterwards without a sign but their boxes, and a frame in which it loses them can have no face
measured although `n_faces` counts some. With 1 it also smooths the measures over time, which assumes that a tile
has one person. When a tile had more faces than the limit, the result's record says in how many frames
(`frames_over_num_faces`, under `senselab:validation`).

The columns are `face_present`; `n_faces`, the number of faces the model could find in the tile, measured or not, so
that 1 does not mean that one person is in view, and a row with `face_present` 0 can have some; `motion_energy` (the
tile's mean change in brightness since its frame before, 0 to 1; missing where it has none before), the head's
`head_pitch` (up), `head_yaw` (to the person's right) and `head_roll` (to their right) in degrees, against the line
from the face to the camera (0, 0, 0 is a face turned to the camera, wherever in the picture it is), its position
`head_x` (to the image's right), `head_y` (up), `head_z` (negative in front) in cm from the camera, the face's box
in pixels of the video at the size of its first frame, as the boxes in `tiles`, the iris offset in eye widths from
the middle of the eye's corners (`eye_horizontal` along the line between them, to the person's left; `eye_vertical`
across it, toward the chin), `mouth_aspect` (opening over width), and the model's
52 blendshapes, 0 to 1, by their own names.

The result's record, under `senselab:validation`, says how much time of the tiles was covered
(`covered_ns`), and how many instants of the rate have no frame of their own (`held_frames`), one that may be too
late (`late_frames`) or one after a frame that reads just too early (`passed_over`), and where.

A rotation that the file states, as many phone videos do, is applied: frames are upright, and the boxes in `tiles`
are read in its pixels. A file that states a mirroring, an angle that is no multiple of 90 degrees or a rotation
that changes is refused. Frames of another size are measured at the first frame's; another shape is refused, and so
is a box that is not inside the frame.

Each tile is one camera's picture, from its own place and with its own lens. Do not compare positions or sizes
between tiles, and do not conclude that two people look at each other. The tiles share the recording's clock, but
each picture came with a delay of its own, which is not known. A tile is not a person: several can be in it.

For a call, take the tiles from `video.tiles`, and look at them before you use them.

Limit: the model neither counts nor measures a small face, so a person at the back can be missed without a sign: of
rendered faces in whole pictures of 1280 x 720 it found 13 % at a `tile_width` of 640. One
photograph, at five places in tiles of 640 and 320 pixels, was always found when the face was 12 % of the tile's
longer side wide (37 of 320 pixels; 62 of 640 was enough), and never below 8 %.

The head's angles and position are fitted to the mesh points' places in the picture (not to MediaPipe's depth) by
a camera whose picture is the whole tile and spans `long_side_fov_deg` degrees along its longer side, the backend's
setting, 67 unless given. A head for which no pose fits has no angles and no position (NaN). The accuracy, and
what a wrong field of view costs, are on the task's page (`video.face_landmarks`).

Limit: do not give boxes of faces as `tiles`: each would be taken for the whole picture of a camera, and the
angles would be against the line to another camera.

Limit: the size of the smallest face was found on one photograph of one adult, and dark scenes and side views were
not tested.

Limit: `mediapipe` has no build for Linux on ARM (aarch64) or for Macs with an Intel processor. A plan for such a
host is accepted all the same. It fails when the env is built or its worker starts, before any video is read.

Limit: memory grows slowly with the length of the video and the size of its file. Two tiles at 10 frames a second
took 208 MB for 3 minutes and 386 MB for an hour.

`senselab.video.face_landmarks(...)` runs the task once. `senselab.video.FaceLandmarks(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "video.face_landmarks", "inputs": {"video": "<path>"}, "params": {}, "model": "litert-community/MediaPipe-FaceLandmarker@cfb66f449dc5cb9f8dada3d52174d4cdae1c9ef1", "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `video` | `Video` | The video that shows the faces. Give a path to a local file, read when the call runs, or the Video object. |
| `tiles` | `Intervals` | May be left out. Without it, the whole frame is one tile: right for one camera, wrong for a recorded call. Where to look and when: the output of `video.tiles`, or any spans of the video to look at the whole frame. Give the Intervals object as its format schema gives it; a string is not read as a path. |

### Settings

Params of a task that reads the tiles of a video at a rate: `fps`, kept as an exact ratio.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `fps` | integer or number or string or null | `null` | Take the first frame at or after each instant of this rate, by the frames' own times and each frame once: a ratio such as `10000/1001`, or an int or float (`5`, `12.5`), kept as the reduced fraction. A rate that divides a constant frame rate takes every `d`th frame; one above the frame rate takes every frame. None: the backend's `max_fps`. |

Constraints between inputs or settings:

- `{"kind": "inputs_agree", "ports": ["video", "tiles"], "property": "clock_id"}`

### Settings of one backend

Params of the `mediapipe` backend, given as `backend_params={"mediapipe": {...}}`:

| Param | Type | Default | Meaning |
|---|---|---|---|
| `settings` | object | `{"max_fps": 8.0, "tile_width": 640, "long_side_fov_deg": 67.0, "motion_width": 160, "num_faces": null, "min_face_detection_confidence": 0.5, "min_face_presence_confidence": 0.5, "min_tracking_confidence": 0.5}` |  |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `mediapipe` | 5 | (0BSD) AND (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-2-Clause) AND (BSD-2-Clause-Patent) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (BSD-3-Clause OR GPL-2.0-only) AND (BSD-3-Clause-Clear) AND (FTL OR GPL-2.0-or-later) AND (GPL-2.0-only) AND (GPL-2.0-or-later) AND (GPL-3.0-or-later WITH GCC-exception-3.1) AND (HPND-sell-variant) AND (IJG AND BSD-3-Clause AND Zlib) AND (LGPL-2.1-or-later) AND (LGPL-3.0-only) AND (LGPL-3.0-or-later) AND (LGPL-3.0-or-later OR GPL-2.0-or-later) AND (MIT) AND (MIT AND ISC AND MIT-open-group AND HPND AND HPND-sell-variant) AND (MIT-0) AND (MIT-CMU) AND (MIT-open-group) AND (MPL-2.0 AND MIT) AND (PSF-2.0) AND (Zlib) AND (libpng-2.0) AND (libtiff) | strong | every value |

### Machine-readable

[video.face_landmarks.json](video.face_landmarks.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 6.

### What the record of a result counts

- The result's record, under `senselab:validation`, counts: `held_frames`, instants of the rate at which no new frame was there and the one before was still on screen; `late_frames`, instants whose frame may be one too late, by the rounding of the frame times; `passed_over`, instants that a frame is just too early for, so that the next one was taken; `covered_ns`, nanoseconds that the frames read cover; `frames_over_num_faces`, frames in which a tile had more faces than `num_faces`.
