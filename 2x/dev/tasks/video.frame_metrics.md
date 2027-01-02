# `video.frame_metrics`

Light, contrast, sharpness, color, dark area and letterbox or pillarbox bars of each frame.

**Helps answer:** [How good is the recording?](../questions/recording-quality/index.html), [What is in the video, and when do events happen?](../questions/events-in-video/index.html)

**Used for:** Screening video recordings for dark, blurred or camera-off stretches.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-video-frame-metrics)

</div>

## What you get

### `measures` (Intervals)

Light, contrast, sharpness, color, dark area and letterbox or pillarbox bars of each frame.

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the video's clock; the columns are unitless.
- **Time resolution:** One row per frame taken: every frame, or at the `fps` given.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

<details markdown="1">
<summary>7 columns from the <code>pyav</code> backend, with their units</summary>

| Column | Unit |
|---|---|
| `brightness` | 1 |
| `contrast` | 1 |
| `laplacian_variance` | 1 |
| `colourfulness` | 1 |
| `near_black_fraction` | 1 |
| `bar_fraction` | 1 |
| `near_black_fraction_inside_bars` | 1 |

</details>

### `tiles` (Intervals)

For each participant tile you give, its dark area and whether its camera is off.

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the video's clock; a fraction, and 1 or 0.
- **Time resolution:** One row per frame and tile.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

<details markdown="1">
<summary>2 columns from the <code>pyav</code> backend, with their units</summary>

| Column | Unit |
|---|---|
| `near_black_fraction` | 1 |
| `camera_off` | 1 |

</details>

## Example

```python
import senselab as sl

result = sl.video.frame_metrics("path/to/video")
measures = result.outputs["measures"]
```

## Limits and accuracy

- `laplacian_variance` (sharpness) compares only between frames measured at one size.
- A gap in the frame times has no row of its own: the row before it lasts until the next frame, so a row much longer than the others is a gap. With `fps` the result's record also says where (`held_frames`, under `senselab:validation`); without it `held_frames` is 0. `covered_ns` there runs from the first frame to the end of the last, gaps included.
- The dark-area, bar and camera-off thresholds come from senselab 1.x and are not fitted.
- Tiles are not detected: without boxes you give, `tiles` is absent.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `pyav` | The only backend: PyAV, in its own environment; no model. | own env `av` | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Measure the light, sharpness, color and dark area of frames of a video; no model.

`measures` has a row per frame taken, over the frame's own span, labeled by its position among them, with columns
`brightness` and `contrast` (mean and standard deviation of luma, as a fraction of full scale),
`laplacian_variance` (higher is sharper; comparable only at one frame size), `colourfulness` (Hasler and
Suesstrunk, 0 for a grey frame), `near_black_fraction` (area in dark, flat blocks), `bar_fraction` (area in
letterbox and pillarbox bars) and `near_black_fraction_inside_bars` (the dark, flat area of what the bars leave).
`tiles` has a row per frame and tile, labeled by the tile's position in the param `tiles`, with its
`near_black_fraction` and `camera_off` (1 or 0); a tile smaller than a block has neither (NaN). With no tiles
given it is `Absent` (`not-requested`).

The result's record, under `senselab:validation`, says how much time was covered (`covered_ns`), from the first
frame to the end of the last, gaps included, and how many instants of `fps` have no frame of their own
(`held_frames`), one that may be too late (`late_frames`) or one after a frame that reads just too early
(`passed_over`), and where. Without `fps` these three are 0: a gap is then a row much longer than the others.

A rotation that the file states, as many phone videos do, is applied: frames are upright. A file that states a
mirroring, an angle that is no multiple of 90 degrees or a rotation that changes is refused.

`senselab.video.frame_metrics(...)` runs the task once. `senselab.video.FrameMetrics(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "video.frame_metrics", "inputs": {"video": "<path>"}, "params": {}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `video` | `Video` | The video to measure. Give a path to a local file, read when the call runs, or the Video object. |

### Settings

Params of `video.frame_metrics`: which frames, at what size, the call's tiles, and what counts as dark.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `fps` | integer or number or string or null | `null` | Take the first frame at or after each instant of this rate, by the frames' own times and each frame once: a ratio such as `10000/1001`, or an int or float (`5`, `12.5`), kept as the reduced fraction. A rate that divides a constant frame rate takes every `d`th frame; one above the frame rate takes every frame. None: every frame. |
| `long_side_px` | integer (minimum 2) | `896` | Frames are reduced to this many pixels on their longer side first; a smaller frame is measured as it is. `laplacian_variance` and the near-black blocks depend on it. |
| `tiles` | array of array | `[]` | The participant tiles of a recorded call, each `[x, y, width, height]` in the pixels of the upright frame, before it is reduced; each is measured on its own, in the output `tiles`. |
| `near_black` | object | `{"block": 16, "max_mean": 40.0, "max_std": 8.0}` | What a near-black block is. |
| `bars` | object | `{"max_mean": 40.0, "max_std": 8.0, "max_fraction": 0.75, "symmetry_tolerance": 0.02}` | What a letterbox or pillarbox bar is. |
| `camera_off` | object | `{"tile_min_near_black": 0.6}` | What a camera-off tile is. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `pyav` | 2 | (BSD-2-Clause) AND (BSD-2-Clause-Patent) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (BSD-3-Clause-Clear) AND (FTL OR GPL-2.0-or-later) AND (GPL-2.0-only) AND (GPL-2.0-or-later) AND (LGPL-2.1-or-later) AND (LGPL-3.0-or-later) AND (LGPL-3.0-or-later OR GPL-2.0-or-later) AND (MIT) AND (Zlib) | strong | every value |

### Machine-readable

[video.frame_metrics.json](video.frame_metrics.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 2.

### What the record of a result counts

- The result's record, under `senselab:validation`, counts: `held_frames`, instants of the rate at which no new frame was there and the one before was still on screen; `late_frames`, instants whose frame may be one too late, by the rounding of the frame times; `passed_over`, instants that a frame is just too early for, so that the next one was taken; `covered_ns`, nanoseconds that the frames read cover.
