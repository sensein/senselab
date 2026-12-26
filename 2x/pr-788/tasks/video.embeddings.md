# `video.embeddings`

A vector that places one video clip in the model's space: clips with similar content and motion are close.

Helps answer: [What is in the video, and when do events happen?](../index.html#events-in-video)

## What you get

### `embedding` (Embedding)

A vector that places one video clip in the model's space: clips with similar content and motion are close.

- **Units:** None; compare vectors by cosine similarity.
- **Time resolution:** One vector per clip (64 frames for V-JEPA 2).




## What it is used for

Clustering, searching or classifying video clips, and features for models of behaviour.

## Limits

- Each clip must be the model's length; window and crop a longer video first.

## Choosing a backend

The execution profile picks the backend: by default the first listed that serves the model.

| Backend | Pick it when | Runs in | Devices | GPU memory | Commercial use |
|---|---|---|---|---|---|
| `transformers` | Meta's V-JEPA 2 video encoders; a GPU is recommended. | own env `video-transformers` | cuda, cpu | - | unknown |

Models:

| Model | Backends | Licence | Commercial use | Gated | Longest input | Default |
|---|---|---|---|---|---|---|
| `facebook/vjepa2-vitl-fpc64-256` | transformers | MIT | yes | no | - | yes |
| `facebook/vjepa2-vitg-fpc64-256` | transformers | Apache-2.0 | yes | no | - |  |

## Example

```python
import senselab as sl

result = sl.video.embeddings("path/to/video")
embedding = result.outputs["embedding"]
```

## API details

Embed one clip of a video in the space of the model that produced it.

The item is the clip: `frames_per_clip` frames, or one more, after resampling to `fps`; one vector. An item with
fewer is `Absent` (`too-short`); one with more is refused (`UnsupportedInput`). A longer video is windowed and
cropped first, one clip per item. A clip, a `Video` with a
span, is read from its span alone.

`senselab.video.embeddings(...)` runs the task once. `senselab.video.Embeddings(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "video.embeddings", "inputs": {"video": "<path>"}, "params": {}, "model": "facebook/vjepa2-vitl-fpc64-256@b3c1679b7c34d3255ef3547f27c7b226aefab26f", "backend_params": {}}`.

Inputs:

| Port | Type | Given as |
|---|---|---|
| `video` | `Video` | a path to a local file, read when the call runs, or the Video object |

Params. Params of `video.embeddings`: the clip's `fps` and `frames_per_clip`, each the model's or the video's if None.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `fps` | integer or number or string or null | `null` | Resample to this exact rate, which must divide the video's frame rate: a ratio such as `10000/1001`, or an int or float that is exactly the rate (`5`, `12.5`); `9.99` is not `10000/1001`. It is kept as the reduced fraction. None: keep the frame rate. |
| `frames_per_clip` | integer (minimum 1) or null | `null` | Frames in the clip, after resampling; None: the model's own `frames_per_clip`. |
| `layers` | string | `"output"` | The model's output layer. |
| `pool` | string | `"mean"` | The mean of the output layer's tokens. |

Backends in detail:

| Backend | Version | Code licence | Copyleft | Supports |
|---|---|---|---|---|
| `transformers` | 1 | (Apache-2.0) AND (Apache-2.0 AND CNRI-Python) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (ISC) AND (LicenseRef-NVIDIA-Proprietary) AND (MIT) AND (MIT-CMU) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | `layers`: 'output'; `pool`: 'mean' |

Machine-readable: [video.embeddings.json](video.embeddings.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
