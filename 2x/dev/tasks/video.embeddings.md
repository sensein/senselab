# `video.embeddings`

A vector that places one video clip in the model's space: clips with similar content and motion are close.

**Helps answer:** [What is in the video, and when do events happen?](../questions/events-in-video/index.html)

**Used for:** Clustering, searching or classifying video clips, and features for models of behavior.

<div class="glance" markdown="1">

- **Runs on:** CPU, NVIDIA GPU
- **Default model:** `facebook/vjepa2-vitl-fpc64-256`, MIT, no sign-up; commercial use: yes
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-video-embeddings)

</div>

## What you get

### `embedding` (Embedding)

- **Units:** None; compare vectors by cosine similarity.
- **Time resolution:** One vector per clip (64 frames for V-JEPA 2).

## Example

```python
import senselab as sl

result = sl.video.embeddings("path/to/video")
embedding = result.outputs["embedding"]
```

## Limits and accuracy

- Each clip must be the model's length; window and crop a longer video first.
- A clip with too few frames, as a gap in its frame times leaves, is absent.
- An `fps` above the video's own rate takes every frame, so 64 frames cover more time than asked for: the result's record has the time (`covered_ns`, under `senselab:validation`).
- Whether a vector can identify a person in the clip is not known: treat it as if it can.

<a id="choosing-a-backend"></a>

## Choosing a model

**The default model.** A default model is chosen because most people can use it, not for best performance. Why this one: Its license is MIT, it needs no sign-up, it is the smaller of the two models here, and it runs on a CPU or an NVIDIA GPU; its speed on a CPU was not measured. No more accurate model is recorded here. [How to choose another](../concepts.html#default-models).

Name a model as `model=sl.video.embeddings.models.<name>`, or give its id and commit as the last column of the table below writes it; `print(sl.video.embeddings.models)` shows the table in short. The model picks the backend: among backends that serve the model, the first listed runs, unless the execution profile's `stack_preferences` name another ([Concepts](../concepts.html#choosing-a-backend)).

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `transformers` | Meta's V-JEPA 2 video encoders; a GPU is recommended. | own env `video-transformers` | cuda, cpu | not declared | unknown | yes |

Models:

| Name | Default | License | Commercial use | Runs by default | Sign-up | GPU | What it gives | Longest input | Backends | Model |
|---|---|---|---|---|---|---|---|---|---|---|
| `VJEPA2Large` | yes | MIT | yes | yes | no | optional | a vector of each clip, from the large encoder | - | transformers | `facebook/vjepa2-vitl-fpc64-256@b3c1679b7c34d3255ef3547f27c7b226aefab26f` |
| `VJEPA2Giant` |  | Apache-2.0 | yes | yes | no | optional | a vector of each clip, from the giant encoder | - | transformers | `facebook/vjepa2-vitg-fpc64-256@875c192b7b704b87d1e1d99345769632dd5f739a` |

<a id="api-details"></a>

## Settings and programming details

Embed one clip of a video in the space of the model that produced it.

The item is the clip: `frames_per_clip` frames, or one more, after resampling to `fps`; one vector. An item with
fewer, as a gap in its frame times leaves, is `Absent` (`too-short`); one with more is refused (`UnsupportedInput`).
A longer video is windowed and cropped first, one clip per item. A clip, a `Video` with a span, is read from its
span alone.

The result's record, under `senselab:validation`, says how much time the frames embedded cover (`covered_ns`), which
is more than `frames_per_clip` at `fps` for a rate above the video's own, and how many instants of `fps` have no
frame of their own (`held_frames`), one that may be too late (`late_frames`) or one after a frame that reads just
too early (`passed_over`), and where.

A rotation that the file states, as many phone videos do, is applied: frames are upright. A file that states a
mirroring, an angle that is no multiple of 90 degrees or a rotation that changes is refused.

`senselab.video.embeddings(...)` runs the task once. `senselab.video.Embeddings(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "video.embeddings", "inputs": {"video": "<path>"}, "params": {}, "model": "facebook/vjepa2-vitl-fpc64-256@b3c1679b7c34d3255ef3547f27c7b226aefab26f", "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `video` | `Video` | The clip to embed, a video or a part of one: `frames_per_clip` frames, or one more, at `fps`. Give a path to a local file, read when the call runs, or the Video object. |

### Settings

Params of `video.embeddings`: the clip's `fps` and `frames_per_clip`, each the model's or the video's if None.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `fps` | integer or number or string or null | `null` | Take the first frame at or after each instant of this rate, by the frames' own times and each frame once: a ratio such as `10000/1001`, or an int or float (`5`, `12.5`), kept as the reduced fraction. A rate that divides a constant frame rate takes every `d`th frame; one above the frame rate takes every frame. None: keep the frame rate. |
| `frames_per_clip` | integer (minimum 1) or null | `null` | Frames in the clip, after resampling; None: the model's own `frames_per_clip`. |
| `layers` | string | `"output"` | The model's output layer. |
| `pool` | string | `"mean"` | The mean of the output layer's tokens. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `transformers` | 2 | (Apache-2.0) AND (Apache-2.0 AND CNRI-Python) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (ISC) AND (LicenseRef-NVIDIA-Proprietary) AND (MIT) AND (MIT-CMU) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | `layers`: 'output'; `pool`: 'mean' |

### Machine-readable

[video.embeddings.json](video.embeddings.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 2.

### What the record of a result counts

- The result's record, under `senselab:validation`, counts: `held_frames`, instants of the rate at which no new frame was there and the one before was still on screen; `late_frames`, instants whose frame may be one too late, by the rounding of the frame times; `passed_over`, instants that a frame is just too early for, so that the next one was taken; `covered_ns`, nanoseconds that the frames read cover.
