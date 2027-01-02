# `video.facial_affect`

Emotions, valence, and arousal of each face in each tile, with the number of faces found (`n_faces`). `pyfeat` also gives 20 facial action units, head pose, and gaze.

**Helps answer:** [What emotion or affect is expressed?](../questions/emotion-and-affect/index.html)

**Used for:** Scoring the facial expression of each face over a call.

<div class="glance" markdown="1">

- **Runs on:** CPU, NVIDIA GPU
- **Default model:** `py-feat/face_multitask_v2`, LicenseRef-py-feat-research-only, no sign-up; commercial use: no
- **Refused until you allow it:** `py-feat/face_multitask_v2`, `https://raw.githubusercontent.com/sb-ai-lab/EmotiEffLib/8de2d590c5d6174cd6c381848db64da54daff46f/models/affectnet_emotions/onnx/enet_b0_8_va_mtl.onnx`, `py-feat/retinaface_r34` ([why and how](../concepts.html#licenses))
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-video-facial-affect)

</div>

## What you get

### `affect` (Intervals)

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the video's clock; probabilities that sum to 1, valence and arousal from -1 to 1 (`emotieff`: about), action units from 0 to 1, degrees, boxes in pixels of the upright frame.
- **Time resolution:** One row per face, tile and analyzed frame: 2 frames a second unless you set `fps`, or every frame of a slower video.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

<details markdown="1">
<summary>41 columns from the <code>pyfeat</code> backend, with their units</summary>

| Column | Unit |
|---|---|
| `face_present` | 1 |
| `n_faces` | 1 |
| `face_score` | 1 |
| `face_x` | px |
| `face_y` | px |
| `face_width` | px |
| `face_height` | px |
| `head_pitch` | deg |
| `head_yaw` | deg |
| `head_roll` | deg |
| `gaze_pitch` | deg |
| `gaze_yaw` | deg |
| `neutral` | 1 |
| `happy` | 1 |
| `sad` | 1 |
| `surprise` | 1 |
| `fear` | 1 |
| `disgust` | 1 |
| `anger` | 1 |
| `valence` | 1 |
| `arousal` | 1 |
| `AU01` | 1 |
| `AU02` | 1 |
| `AU04` | 1 |
| `AU05` | 1 |
| `AU06` | 1 |
| `AU07` | 1 |
| `AU09` | 1 |
| `AU10` | 1 |
| `AU11` | 1 |
| `AU12` | 1 |
| `AU14` | 1 |
| `AU15` | 1 |
| `AU17` | 1 |
| `AU20` | 1 |
| `AU23` | 1 |
| `AU24` | 1 |
| `AU25` | 1 |
| `AU26` | 1 |
| `AU28` | 1 |
| `AU43` | 1 |

</details>

<details markdown="1">
<summary>17 columns from the <code>emotieff</code> backend, with their units</summary>

| Column | Unit |
|---|---|
| `face_present` | 1 |
| `n_faces` | 1 |
| `face_score` | 1 |
| `face_x` | px |
| `face_y` | px |
| `face_width` | px |
| `face_height` | px |
| `neutral` | 1 |
| `happy` | 1 |
| `sad` | 1 |
| `surprise` | 1 |
| `fear` | 1 |
| `disgust` | 1 |
| `anger` | 1 |
| `contempt` | 1 |
| `valence` | 1 |
| `arousal` | 1 |

</details>

## Example

```python
import senselab as sl

# The two models are not for commercial use, or have unclear terms, so senselab asks you to allow them.
allowed = {"py-feat/face_multitask_v2", "py-feat/retinaface_r34"}
sl.use(config=sl.RunConfig(licenses=sl.LicensePolicy(accept=allowed)))

# One camera: the whole frame, from start to end.
affect = sl.video.facial_affect("interview.mp4").outputs["affect"]

# A recorded call: a tile per participant. Look at the tiles before you use them.
tiles = sl.video.tiles("call.mp4").outputs["tiles"]
affect = sl.video.facial_affect("call.mp4", tiles).outputs["affect"]

# The other model, EmotiEffLib's (backend `emotieff`), has unclear terms of its training data.
url = (
    "https://raw.githubusercontent.com/sb-ai-lab/EmotiEffLib/8de2d590c5d6174cd6c381848db64da54daff46f/"
    "models/affectnet_emotions/onnx/enet_b0_8_va_mtl.onnx"
)
sl.use(config=sl.RunConfig(licenses=sl.LicensePolicy(accept={url})))
model = f"url:{url}#sha256=c43e056ad388d4a8dc911832b8291435b2af537f967e5870ebd731574ec7e812"
affect = sl.video.facial_affect("interview.mp4", model=model).outputs["affect"]
```

## Limits and accuracy

- Scores a face's expression as raters would label it, not what a person feels. It is no diagnosis.
- `emotieff` differs from `pyfeat` in giving an eighth emotion, `contempt`, and no action units, head pose, or gaze, on faces found by another detector.
- `emotieff`, on AffectNet's validation photos from the web, mostly of adults, as published by others and not measured by senselab: its authors give 61.9 % of 8 emotions right (https://github.com/sb-ai-lab/EmotiEffLib), and an independent audit 67.5 % on 4,000 of them, with a concordance correlation of 0.58 for `valence` and 0.59 for `arousal` (https://arxiv.org/abs/2610.08279). Each emotion has the same number of photos there, so always answering one is right 12.5 % of the time. These are on that set's own face crops, not on the boxes found here; accuracy with them was not measured.
- `emotieff` and children: the same audit gives 63.7 % of 7 emotions on posed photos of children aged 2 to 8 (CAFE). On spontaneous video of children (LIRIS-CSE), five such models, this one among them, reached 0.30 to 0.46, where always giving the most frequent answer reaches 0.34. For infants and toddlers, one study of home video used a related EfficientNet-B0 with a changed output layer and reports an F1 of 0.54 over children and adults together, not split by age, with wrongly found faces removed by hand (https://eprints.whiterose.ac.uk/id/eprint/240736/).
- `emotieff` is refused until you allow it: its repository states Apache-2.0, but it was trained on AffectNet, whose agreement allows non-commercial research only, and on VGGFace2. To allow it: put `https://raw.githubusercontent.com/sb-ai-lab/EmotiEffLib/8de2d590c5d6174cd6c381848db64da54daff46f/models/affectnet_emotions/onnx/enet_b0_8_va_mtl.onnx` in `sl.use(config=sl.RunConfig(licenses=sl.LicensePolicy(accept={...})))`.
- `emotieff` gives the numbers of EmotiEffLib's own code: on 30 public portraits of adults, probabilities, `valence`, and `arousal` differed from it by less than 0.000001 on a CPU and 0.001 on a GPU.
- `pyfeat` is licensed for noncommercial research only. It is the default.
- Small faces are missed by `pyfeat`: one photograph, at five places in a tile of 480 pixels, was always found when the face was 17 pixels wide (3.5 % of the tile's width), and never at 13.
- `n_faces` is the number of faces the model could find: 1 does not mean that one person is in view.
- Several faces in a tile are several rows, in no order that says who is who; to take one, choose by its box. Do not join the rows of `video.face_landmarks` and `video.facial_affect` by tile and time alone there: each has the boxes of its own model.
- Each tile is one camera's picture, from its own place and with its own lens: do not compare positions or sizes between tiles, and do not conclude that two people look at each other. The tiles share the recording's clock, but each picture came with a delay of its own, which is not known. A tile is not a person: several can be in it.
- `pyfeat`: by the model's card, AU20 does not work (F1 0.057), and AU06 and AU15 are weak.
- `pyfeat`: `gaze_pitch` (up) and `gaze_yaw` (to the person's right) are the model's own estimate from the face crop, and not those of `video.gaze`. On 1,792 pictures of 15 adults at their laptops, whose gaze was known, they were off by 22.9 degrees in the median. To suppose that everyone looks straight at the camera was off by 14.8, and `video.gaze` by 6.8. For most of these people they also turned the wrong way.
- Tested on one photograph of one adult, not on children, dark scenes or side views.
- `pyfeat`: on another device an action unit can differ by a few hundredths in rare frames.
- `pyfeat`: the license of its face detector, RetinaFace, is unclear. A plan lists it.

<a id="choosing-a-backend"></a>

## Choosing a model

**The default model.** A default model is chosen because most people can use it, not for best performance. This one is an exception: a run refuses `py-feat/face_multitask_v2` and `py-feat/retinaface_r34` until you accept the terms. Why this one: Its license allows noncommercial research only, though it needs no sign-up; no other model here gives action units, head pose, and gaze. No more accurate model is recorded here. [How to choose another](../concepts.html#default-models).

Name a model as `model=sl.video.facial_affect.models.<name>`, or give its id and commit as the last column of the table below writes it; `print(sl.video.facial_affect.models)` shows the table in short. The model picks the backend: among backends that serve the model, the first listed runs, unless the execution profile's `stack_preferences` name another ([Concepts](../concepts.html#choosing-a-backend)).

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `emotieff` (stack `torch-face`) | EmotiEffLib's `enet_b0_8_va_mtl`, 16 MB, on Metrika's face boxes, on a GPU or the CPU. | own env `torch-face` | cuda, cpu | 0.8 GB | yes | yes |
| `pyfeat` | The default: py-feat's model, on a GPU of at least 2.2 GB, else on the CPU. | own env `pyfeat` | cuda, cpu | 2.1 GB | unknown | no, unknown |

Models:

| Name | Default | License | Commercial use | Runs by default | Sign-up | GPU | What it gives | Longest input | Backends | Model |
|---|---|---|---|---|---|---|---|---|---|---|
| `PyFeat` | yes | LicenseRef-py-feat-research-only | no | refused until you allow it | no | optional | emotions, valence, arousal, action units, head pose, and gaze | - | pyfeat | `py-feat/face_multitask_v2@d710b6f48edfed379ba422953ee2f123e250e698` |
| `EmotiEffLib` |  | Apache-2.0; the repository states Apache-2.0, but the weights were trained on AffectNet, whose agreement (http://mohammadmahoor.com/pages/databases/affectnet/) allows non-commercial research only, and on VGGFace2 | yes | refused until you allow it | no | optional | eight emotions, valence, and arousal | - | emotieff | `url:https://raw.githubusercontent.com/sb-ai-lab/EmotiEffLib/8de2d590c5d6174cd6c381848db64da54daff46f/models/affectnet_emotions/onnx/enet_b0_8_va_mtl.onnx#sha256=c43e056ad388d4a8dc911832b8291435b2af537f967e5870ebd731574ec7e812` |

Models a backend loads by itself, which a call does not name:

| Model | Backend | Role | Loaded for | License | Commercial use |
|---|---|---|---|---|---|
| `metrika-labs/FaceDetector-medium@c5daea0ecaa32d8234011081983b379c7d7a17dd` | emotieff | face_detector | every call | Apache-2.0 | yes |
| `py-feat/retinaface_r34@15191e03665fbf49e7610a1aee8d643f8a9119ca` | pyfeat | face_detector | every call | LicenseRef-py-feat-retinaface-notice | unknown |

Refused until you allow it, for its license: `py-feat/face_multitask_v2`, `https://raw.githubusercontent.com/sb-ai-lab/EmotiEffLib/8de2d590c5d6174cd6c381848db64da54daff46f/models/affectnet_emotions/onnx/enet_b0_8_va_mtl.onnx`, `py-feat/retinaface_r34`. [Licenses](../concepts.html#licenses) says why and how.

<a id="api-details"></a>

## Settings and programming details

Score the expression of each face in each tile of a video: emotions, valence, arousal, and, by backend, more.

`tiles` says where to look and when: the output of `video.tiles`, or any `Intervals` on the video's clock, a row
without columns being the whole frame. Without `tiles`, it is one tile, `T0`, for the whole video, which is
right for a video of one camera. Give it for a recorded call, whose picture shows several cameras. Rows with
columns, but not `x`, `y`, `width` and `height`, are refused. `affect` has a row per face, tile, and analyzed frame,
labeled by the tile, from the frame's time to the next one's. A tile with no face found is one row with
`face_present` 0 and its measures missing (NaN); a frame that was not analyzed has no row. The frames looked at are
the first at or after each instant of the rate `fps`, 2 frames a second when none is given, or every frame of a
slower video.

Nothing says who a face is: the rows of a tile are in the detector's order, which can change from frame to frame,
and rows of one tile overlap in time when it has several faces. To take one of them, choose by its box. Joining
these rows with those of `video.face_landmarks` by tile and time alone can mix two people: each task has the boxes
of its own model.

Every backend gives `face_present`, `n_faces`, the number of faces found in the tile, `face_score` (the detector's,
0 to 1), the box of the crop the face was read from in pixels of the video at the size of its first frame, as the
boxes in `tiles`, the probabilities of its emotions, which sum to 1, `valence` and `arousal`. They score what a face
shows, as raters labeled other faces; they do not measure what a person feels, and they are no diagnosis.

`pyfeat`, the default, gives `neutral`, `happy`, `sad`, `surprise`, `fear`, `disgust`, and `anger`, `valence` and
`arousal` from -1 to 1, `head_pitch` (up), `head_yaw` (to the person's right), `head_roll` (to their right),
`gaze_pitch` (up) and `gaze_yaw` (to the person's right) in degrees, and 20 facial action units by their FACS
number, 0 to 1. Its crop is a square around the face.

`emotieff` gives the same seven emotions and `contempt`, `valence` and `arousal`, which are about -1 to 1 and can
fall a little outside, and nothing else. It reads each face in the box that Metrika's face detector finds, on tiles
of up to 960 pixels wide.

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

The limits below are those of `pyfeat` unless they name `emotieff`.

Limit: `emotieff`: trained on web photos, mostly of adults. Do not rely on it for infants or toddlers.

Limit: `emotieff`: it is refused until you allow it, as it was trained on data with non-commercial terms.

Limit: by the model's card, AU20 does not work (F1 0.057), and AU06 and AU15 are weak.

Limit: the default model is licensed for noncommercial research only.

Limit: a CPU and a GPU give nearly the same values, not identical ones. On two short videos they found the same
faces. Gaze differed by up to 0.7 degrees, head angles by 0.03 degrees, an action unit by 0.022, and an emotion,
`valence` or `arousal` by 0.002.

Limit: `gaze_pitch` and `gaze_yaw` are the model's own estimate from the face crop, and were off by 22.9 degrees in
the median for 15 people with known gazes, where looking straight at the camera would have been off by 14.8. They
are not those of `video.gaze`, which come from the landmarks' head pose and iris.

Limit: tested on one photograph of one adult, not on children, dark scenes or side views.

Limit: a small face is missed. One photograph, at five places in a tile of 480 pixels, was always found when the
face was 17 pixels wide (3.5 % of the tile's width), and never at 13. The landmarks need a face three times as wide.

Limit: on another device, or with other numeric settings, the same video can give an action unit a value a few
hundredths away in rare frames. On one test video such a jump would be at most about 0.07. 1.x does the same.

Limit: `pyfeat` runs a second model, RetinaFace, to find the faces. Its license is unclear: its card says MIT, and
its notice says that this does not settle every permission. A plan and the record of a result list it, and a license
policy checks it.

Limit: the env of `pyfeat` has no build for Macs with an Intel processor. A plan for one is accepted all the same,
and fails when the env is built.

Limit: memory grows with the size of the video's file, and hardly with its length. On a computer with an H100 the
worker's main memory peaked at 2.4 GB for two tiles of 3 minutes and at 2.6 GB for an hour, nearly all of it the
models; up to 0.2 GB is the file being read. On a Mac's CPU, 3 minutes took 1.9 GB for tiles of one size and 2.9 GB
for two; an hour was not measured there.

Limit: the GPU held 1.8 GB for tiles of one size and 2.1 GB for two sizes, and a GPU with less than the second is
not used. What a pass needs is set by the largest one, at most `batch_pixels`, and was the same for one size and
two: raise that setting and it takes more, as many faces may. The rest is freed memory that PyTorch keeps for each
size. With more sizes it may keep more on a GPU with room; that was not measured. PyTorch gives it back before it
reports that memory ran out, so on a nearly full GPU more sizes should need no more.

`senselab.video.facial_affect(...)` runs the task once. `senselab.video.FacialAffect(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "video.facial_affect", "inputs": {"video": "<path>"}, "params": {}, "model": "py-feat/face_multitask_v2@d710b6f48edfed379ba422953ee2f123e250e698", "backend_params": {}}`.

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

Params of the `emotieff` backend, given as `backend_params={"emotieff": {...}}`:

| Param | Type | Default | Meaning |
|---|---|---|---|
| `settings` | object | `{"max_fps": 2.0, "tile_width": 960, "score_threshold": 0.5, "parts": 1, "part_share": 0.6, "face_overlap": 0.3, "face_share": 0.6}` |  |

Params of the `pyfeat` backend, given as `backend_params={"pyfeat": {...}}`:

| Param | Type | Default | Meaning |
|---|---|---|---|
| `settings` | object | `{"max_fps": 2.0, "tile_width": 480, "batch_size": 16, "batch_pixels": 2073600, "face_detection_threshold": 0.5, "face_overlap": 0.4, "face_margin": 1.2}` |  |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `emotieff` | 1 | (0BSD) AND (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-2-Clause) AND (BSD-2-Clause-Patent) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (BSD-3-Clause OR GPL-2.0-only) AND (BSD-3-Clause-Clear) AND (FTL OR GPL-2.0-or-later) AND (GPL-2.0-only) AND (GPL-2.0-or-later) AND (IJG AND BSD-3-Clause AND Zlib) AND (LGPL-2.1-or-later) AND (LGPL-3.0-or-later) AND (LGPL-3.0-or-later OR GPL-2.0-or-later) AND (MIT) AND (MIT-CMU) AND (MIT-open-group) AND (MPL-2.0 AND MIT) AND (PSF-2.0) AND (Zlib) AND (libpng-2.0) AND (libtiff) | strong | every value |
| `pyfeat` | 3 | (0BSD) AND (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-2-Clause) AND (BSD-2-Clause-Patent) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (BSD-3-Clause OR GPL-2.0-only) AND (BSD-3-Clause-Clear) AND (FTL OR GPL-2.0-or-later) AND (GPL-2.0-only) AND (GPL-2.0-or-later) AND (GPL-3.0-only) AND (GPL-3.0-or-later WITH GCC-exception-3.1) AND (IJG AND BSD-3-Clause AND Zlib) AND (LGPL-2.1-or-later) AND (LGPL-3.0-or-later) AND (LGPL-3.0-or-later OR GPL-2.0-or-later) AND (LicenseRef-NVIDIA-Proprietary) AND (MIT) AND (MIT-CMU) AND (MIT-open-group) AND (MPL-2.0 AND MIT) AND (PSF-2.0) AND (Zlib) AND (libpng-2.0) AND (libtiff) | strong | every value |

### Machine-readable

[video.facial_affect.json](video.facial_affect.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 4.

### What the record of a result counts

- The result's record, under `senselab:validation`, counts: `held_frames`, instants of the rate at which no new frame was there and the one before was still on screen; `late_frames`, instants whose frame may be one too late, by the rounding of the frame times; `passed_over`, instants that a frame is just too early for, so that the next one was taken; `covered_ns`, nanoseconds that the frames read cover.
