# `video.active_speaker`

The rows given, with `speaking_score` for each: how much the face looks and sounds like the one speaking, as a logit.

**Helps answer:** [Who is speaking, and when?](../questions/who-is-speaking-and-when/index.html), [What is in the video, and when do events happen?](../questions/events-in-video/index.html)

**Used for:** Following which visible face is speaking, frame by frame, from the face boxes and the sound.

<div class="glance" markdown="1">

- **Runs on:** CPU, NVIDIA GPU
- **Default model:** `https://raw.githubusercontent.com/Junhua-Liao/LR-ASD/1b6dcd2d8fc2895683de6508ec6294ec47d388ca/weight/pretrain_AVA.model`, MIT, no sign-up; commercial use: yes
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-video-active-speaker)

</div>

## What you get

### `speaking` (Intervals)

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the video's clock; `speaking_score` without a unit; the other columns as they were given.
- **Time resolution:** The rows given, in their order. Each row gets the score of the 1/25 s frame nearest to its middle, among the frames the sound covers; a row that could not be scored is NaN.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

<details markdown="1">
<summary>1 columns from the <code>lr-asd</code> backend, with their units</summary>

| Column | Unit |
|---|---|
| `speaking_score` | 1 |

</details>

## Example

```python
import senselab as sl

# Faces 10 times a second, followed so each face keeps a `track`:
tiles = sl.video.tiles("call.mp4").outputs["tiles"]
faces = sl.video.face_boxes("call.mp4", tiles, fps=10).outputs["faces"]
faces = sl.video.track(faces).outputs["boxes"]

# The soundtrack, mono at 16 kHz, on the video's clock:
audio = sl.multimodal.demux("call.mp4").outputs["audio"]
audio = sl.signal.channels(audio, op="mean").outputs["channels"]
audio = sl.signal.resample(audio, target_rate=16000).outputs["series"]

# The same rows with a column `speaking_score`: a logit, not a probability. No threshold is applied.
speaking = sl.video.active_speaker("call.mp4", audio, faces).outputs["speaking"]
```

## Limits and accuracy

- `speaking_score` is a logit, not a probability. The authors call a face speaking when the score is 0 or more; no threshold is applied here, and a score near 0 is not a certainty.
- The authors report a mean average precision of 94.45 % on films (AVA) and an F1 of 86.1 % on a panel discussion (Columbia). senselab has not measured its accuracy.
- In crowded classrooms, with 20 to 25 people talking, F1 was only 36 to 47 % in another group's study (arXiv 2612.11818). No figure for young children is known.
- The sound and the picture must be in step. A shift between them scores the face against the wrong sound, and nothing in the output says so.
- A face that chews, laughs, or sings may score as speaking: the model reads mouth movement and sound together, and does not know what made them.
- A row without a box or a track gets NaN. So does a row in a stretch of fewer than 7 frames at 25 frames a second, and one after the sound ends; the result's record counts both. A wrong box gives a wrong score.
- The face crop is resized with torch bilinear interpolation without antialiasing, not `cv2.resize` bilinear as in the original; the two agree up to rounding.

<a id="choosing-a-backend"></a>

## Choosing a model

**The default model.** A default model is chosen because most people can use it, not for best performance. Why this one: Its license is MIT, it needs no sign-up, and it runs on a CPU or an NVIDIA GPU; no other model here does this task. No more accurate model is recorded here. [How to choose another](../concepts.html#default-models).

Name a model as `model=sl.video.active_speaker.models.<name>`, or give its id and commit as the last column of the table below writes it; `print(sl.video.active_speaker.models)` shows the table in short. The model picks the backend: among backends that serve the model, the first listed runs, unless the execution profile's `stack_preferences` name another ([Concepts](../concepts.html#choosing-a-backend)).

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `lr-asd` (stack `torch-face`) | The only backend and the default: LR-ASD's audio and visual network, on tracked face boxes and mono 16 kHz sound, on a CPU or an NVIDIA GPU. | own env `torch-face` | cuda, cpu | not declared | yes | yes |

Models:

| Name | Default | License | Commercial use | Runs by default | Sign-up | GPU | What it gives | Longest input | Backends | Model |
|---|---|---|---|---|---|---|---|---|---|---|
| `LRASD` | yes | MIT | yes | yes | no | optional | a score of each face for being the one who speaks | - | lr-asd | `url:https://raw.githubusercontent.com/Junhua-Liao/LR-ASD/1b6dcd2d8fc2895683de6508ec6294ec47d388ca/weight/pretrain_AVA.model#sha256=85e6c77fc981595234790d1e128ebb60352d37726b2445e0ef8891e2512fe9e3` |

<a id="api-details"></a>

## Settings and programming details

Score how much each visible face looks and sounds like the one speaking, as a logit.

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

`senselab.video.active_speaker(...)` runs the task once. `senselab.video.ActiveSpeaker(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "video.active_speaker", "inputs": {"video": "<path>", "audio": "<path>", "faces": "<object>"}, "params": {}, "model": "url:https://raw.githubusercontent.com/Junhua-Liao/LR-ASD/1b6dcd2d8fc2895683de6508ec6294ec47d388ca/weight/pretrain_AVA.model#sha256=85e6c77fc981595234790d1e128ebb60352d37726b2445e0ef8891e2512fe9e3", "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `video` | `Video` | The video that shows the faces. Give a path to a local file, read when the call runs, or the Video object. |
| `audio` | `Audio` | Mono sound at 16 kHz, on the same clock as the video and the faces. Other forms are refused; convert with `signal.channels` and `signal.resample`. Give a path to a local file, read when the call runs, or the Audio object. |
| `faces` | `Intervals` | Who to score and when: a row for each face and frame, with the `x`, `y`, `width`, and `height` of a box in pixels and a `track`, as `video.track` gives them. The task finds no faces itself. Give the Intervals object as its format schema gives it; a string is not read as a path. |

### Settings

Params of `video.active_speaker`: which box the rows carry, and the gap that ends a piece.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `box` | string or null | `null` | What the names of the box's columns start with: `face_` for `face_x`, `face_y`, `face_width`, and `face_height`, an empty text for `x`, `y`, `width`, and `height`. None: the only box the rows have. |
| `longest_gap_s` | number (exclusiveMinimum 0) | `1.0` | The most seconds without a row of a track before its piece ends. A longer gap starts a new piece, which is scored on its own. A shorter gap is filled in between the rows. |

Constraints between inputs or settings:

- `{"kind": "inputs_agree", "ports": ["video", "audio"], "property": "clock_id"}`
- `{"kind": "inputs_agree", "ports": ["video", "faces"], "property": "clock_id"}`

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `lr-asd` | 1 | (0BSD) AND (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-2-Clause) AND (BSD-2-Clause-Patent) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (BSD-3-Clause OR GPL-2.0-only) AND (BSD-3-Clause-Clear) AND (FTL OR GPL-2.0-or-later) AND (GPL-2.0-only) AND (GPL-2.0-or-later) AND (IJG AND BSD-3-Clause AND Zlib) AND (LGPL-2.1-or-later) AND (LGPL-3.0-or-later) AND (LGPL-3.0-or-later OR GPL-2.0-or-later) AND (MIT) AND (MIT-CMU) AND (MIT-open-group) AND (MPL-2.0 AND MIT) AND (PSF-2.0) AND (Zlib) AND (libpng-2.0) AND (libtiff) | strong | every value |

### Machine-readable

[video.active_speaker.json](video.active_speaker.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.

### What the record of a result counts

- The result's record, under `senselab:validation`, counts: `rows_in_short_pieces`, rows in pieces of fewer than 7 frames at 25 frames a second, which the median filter over 13 frames would pull to a box of size 0; `rows_without_enough_audio`, rows with no sound at their middle, as the sound ends before them.
