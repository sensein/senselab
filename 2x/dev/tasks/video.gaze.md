# `video.gaze`

An estimate of where each face looks against the line from the face to the camera, and the angle between the gaze and the camera (`gaze_off_camera`).

**Helps answer:** [What is in the video, and when do events happen?](../questions/events-in-video/index.html)

**Used for:** Measuring how far from the camera each face looks, wherever in the picture it is.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-video-gaze)

</div>

## What you get

### `gaze` (Intervals)

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the video's clock; degrees up, to the person's right and off the camera; the face's box in pixels of the upright video, as `video.face_landmarks` gives it.
- **Time resolution:** The rows of `video.face_landmarks`.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

## Example

```python
import numpy

import senselab as sl

# `faces` is the output of `sl.video.face_landmarks`. Each tile is a camera of its own, so take the rows of one.
faces = sl.signal.select_rows(faces, labels=("T0",)).outputs["rows"]

# A tile can show several faces, a row for each: take one person's.
# Here it is the face whose middle stays in this part of the tile: left, top, right, and bottom, in pixels of the video.
# Look at your video and set it so that no other face comes there: another person who is there alone is not noticed.
place = (0, 0, 640, 720)
gaze = sl.video.gaze(faces).outputs["gaze"]
measure = {name: gaze.values[:, k] for k, name in enumerate(gaze.value_names)}
x = measure["face_x"] + measure["face_width"] / 2
y = measure["face_y"] + measure["face_height"] / 2
mine = (x >= place[0]) & (y >= place[1]) & (x < place[2]) & (y < place[3])
if len(numpy.unique(gaze.start_ns[mine])) < mine.sum():
    raise ValueError("two faces are in this place in one frame: choose a smaller one")

# A stretch in which this person is known to look at the camera: here the first 10 seconds.
stretch = mine & (gaze.start_ns < 10 * 1_000_000_000)
looks = gaze.values[stretch, :2]  # gaze_pitch, gaze_yaw
looks = looks[~numpy.isnan(looks).any(axis=1)]
if len(looks) < 40:  # 5 seconds at 8 frames a second
    raise ValueError(f"a face was measured in only {len(looks)} frames of the stretch: choose another stretch")

# A pipeline states its own limit, here 10 degrees. A row with no face, or a head turned too far, is in neither.
at_camera = measure["gaze_off_camera"][mine] < 10
# Or the person's own median over the known looks stands for the camera:
own = numpy.hypot(*(gaze.values[mine, :2] - numpy.median(looks, axis=0)).T) < 10
```

## Limits and accuracy

- On 1,797 pictures of 15 adults at their laptops (MPIIFaceGaze; faces 285 pixels wide of 1280 in the median), whose gaze was known, off by 6.8 degrees in the median and 13.2 at the 90th percentile; answering that everyone looks at the camera was off by 14.9 and 23.1. The same pictures tilted by 20 and 45 degrees: 6.8 and 13.4, and 6.9 and 13.4.
- On rendered heads of 3 to 75 years, turned up to 45 degrees, whole views of 1280 x 720 (faces found: 159 pixels wide in the median), each with its camera's field of view, off by 12.6 and 24.5, against 28.0 and 49.4 for always at the camera on the same faces; with the default 67 for their cameras of 79 to 121 degrees, 13.1 and 25.0. Only 13 % of the views had a face found. No real children with known gazes were available.
- Gaze is read low on the rendered heads, by about 9 degrees, and not on the adults' pictures (0.8 degrees high). Head pitch reads low by 6 to 7 degrees on the rendered heads. Both matter for a limit such as `gaze_off_camera < 10`.
- Gaze up and down is weak: it changed by about a quarter of the true change on the adults' pictures, gaze to the sides by about 0.6.
- A head turned more than `max_head_turn_deg` (45 unless set) from the camera has no gaze (NaN), counted as `faces_beyond_range`; on the rendered heads that was 3 % of the faces found. A row with a finite `face_x` and a NaN gaze is such a face: a share of time taken over the other rows leaves out turned heads.
- The two eyes are read as one: eyes that point apart average toward the middle.
- With closed eyes the model still places the irises, so a number appears. Leave out rows with closed eyes, by the columns `eyeBlinkLeft` and `eyeBlinkRight`.
- Not calibrated to a person or a camera: the constants are of adults' anatomy. The eye grows until about 25, so expect a bias in children; it was not measured.
- Far faces are not found, so any share of time is one of near faces only.
- The field of view is `video.face_landmarks`' `long_side_fov_deg` (67 unless set). For a face 20 degrees to the side, a camera of 49 degrees taken as 67 moves the gaze by 1.4 degrees, one of 95 by 0.9. A cropped picture or a tile of a call spans less than its camera and needs its own value: a square crop of a 70-degree camera spans 43, and taken as 67 moves the gaze by 2.2 degrees. Find yours from the focal length f in 35 mm terms, for a phone's full-width video: `2 * atan(17.3 / f)`.
- Faces far off the middle are seen at an angle: on a made eye the gaze shifts by up to 1.9 degrees 20 degrees off and 6 at 35.
- How near counts as a look is a pipeline's rule: state the limit in degrees, such as `gaze_off_camera < 10`, or measure from the person's own median over known looks, as in the example.
- Each tile is one camera's picture, from its own place and with its own lens: do not compare positions or sizes between tiles, and do not conclude that two people look at each other. The tiles share the recording's clock, but each picture came with a delay of its own, which is not known. A tile is not a person: several can be in it.
- A tile can show several faces: keep one person's rows by the face's box. It runs no model.
- With a camera above the screen, looking at the screen reads as looking down.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: geometry, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Estimate where each face looks, from head pose and iris offset, against the line from the face to the camera.

`faces` is the output of `video.face_landmarks`. `gaze` has the same rows, with `gaze_pitch` (up), `gaze_yaw` (to
the person's right) and `gaze_off_camera`, the angle between the gaze and the camera, all in degrees. A look at
the camera is 0, wherever in the picture the face is. A row with no face, or with no head pose, has no gaze (NaN).
`n_faces` and the face's box are kept from `faces`, when it has them, to tell rows of one tile apart.

The gaze's parts to the picture's right and up are the iris's offset, `eye_horizontal` along and `eye_vertical`
less `eye_vertical_neutral` across the head's line of the eye corners, times `eye_gain_deg` in radians, plus
`head_gain` times those parts of the head's forward direction. A head turned more than `max_head_turn_deg` from
the camera, or an offset that reads as a gaze past sideways, gives no gaze (NaN), and the result's record counts
it (`faces_beyond_range`); a share of time over the other rows leaves such faces out. The blink scores are kept.
The three constants are made of published measures of the eye and eyelids, not fitted or set to a person.
`benchmarks/fit_gaze_constants.py` of the repository fits them to pictures of your own with known directions.

A limit in degrees is a pipeline's, such as `gaze_off_camera < 10`. For one person in one place, the distance from
that person's own median `gaze_pitch` and `gaze_yaw` over known looks removes much of the error.

Limit: the accuracy and the limits are on the task's page (`video.gaze`).

Each tile is one camera's picture, and each person looks at a screen of their own: do not conclude from the angles
that two people look at each other. With a camera above the screen, looking at the screen reads as looking down.
A tile can show several faces: keep the rows of one person by the face's box. It runs no model.

`senselab.video.gaze(...)` runs the task once. `senselab.video.Gaze(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "video.gaze", "inputs": {"faces": "<object>"}, "params": {}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `faces` | `Intervals` | The faces of `video.face_landmarks`, with head pose and iris offset. Give the Intervals object as its format schema gives it; a string is not read as a path. |

### Settings

Params of `video.gaze`, each the packaged value when None.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `eye_gain_deg` | number (exclusiveMinimum 0) or null | `null` | Degrees the eye turns per eye width that the iris moves; None: the packaged value. |
| `eye_vertical_neutral` | number or null | `null` | `eye_vertical` of a level gaze, in eye widths; None: the packaged value. |
| `head_gain` | number (exclusiveMinimum 0) or null | `null` | The share of the head's forward direction in the gaze; None: the packaged value. |
| `max_head_turn_deg` | number (maximum 90, exclusiveMinimum 0) or null | `null` | Degrees from the line to the camera, yaw and pitch together, past which a head has no gaze (NaN); None: the packaged value. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 6 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[video.gaze.json](video.gaze.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 6.

### What the record of a result counts

- The result's record, under `senselab:validation`, counts: `faces_beyond_range`, faces given no gaze, their head turned too far or their eyes read as past sideways.
