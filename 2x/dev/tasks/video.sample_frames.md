# `video.sample_frames`

The still frames chosen: one at each scene cut and one per interval between them, with the color-histogram distance to the frame compared before it.

**Helps answer:** [What is in the video, and when do events happen?](../questions/events-in-video/index.html), [How do I prepare, cut and combine recordings for analysis?](../questions/preparing-recordings/index.html)

**Used for:** Choosing which frames of a long recording to cut out and describe.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-video-sample-frames)

</div>

## What you get

### `frames` (Intervals)

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the video's clock; the distance from 0 to 1.
- **Time resolution:** Frame by frame: each row runs from its frame to the next.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

<details markdown="1">
<summary>1 columns from the <code>pyav</code> backend, with their units</summary>

| Column | Unit |
|---|---|
| `histogram_distance` | 1 |

</details>

## Example

```python
import senselab as sl

result = sl.video.sample_frames("path/to/video")
frames = result.outputs["frames"]
```

## Limits and accuracy

- The default settings come from senselab 1.x and are not fitted; the scene-cut threshold has not been checked on recorded calls.
- Cuts are found at the rate frames are compared (`analysis_fps`), and a cross-fade gives one frame.
- An interval in a gap of the frame times has no frame; the result's record says where (`held_frames`, under `senselab:validation`).

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `pyav` | The only backend: PyAV, in its own environment. | own env `av` | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Choose still frames of a video by content: one at each scene cut, and one per interval between them.

Regular instants count from the video's zero, or a clip's start, not from its first frame. Regular frames alone need
no such choice: they are the first frames of `signal.windows` of the interval's length.

`frames` has a row per kept frame, from its time to the next frame's (so `signal.crop` cuts a clip of that frame
alone), labeled `interval` or `scene_cut`; a cut that falls on a regular instant is `interval`. The column
`histogram_distance` is the distance to the frame compared before it: half the L1 distance between the two
frames' per-channel color histograms, averaged over channels, from 0 to 1; missing for a frame that was not
compared. A cut inside a cross-fade gives one frame, since cuts are `min_scene_gap_s` from the frame kept before.

The result's record, under `senselab:validation`, says how much time was covered (`covered_ns`), and how many
instants of the interval have no frame of their own (`held_frames`), one that may be too late (`late_frames`) or
one after a frame that reads just too early (`passed_over`), and where.

A rotation that the file states, as many phone videos do, is applied: frames are upright. A file that states a
mirroring, an angle that is no multiple of 90 degrees or a rotation that changes is refused.

`senselab.video.sample_frames(...)` runs the task once. `senselab.video.SampleFrames(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "video.sample_frames", "inputs": {"video": "<path>"}, "params": {}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `video` | `Video` | The video to take still frames from. Give a path to a local file, read when the call runs, or the Video object. |

### Settings

Params of `video.sample_frames`: the regular instants, and what counts as a scene cut between them.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `interval_s` | number (exclusiveMinimum 0) | `60.0` | Keep the first frame at or after every multiple of this many seconds. |
| `scene_threshold` | number (minimum 0, maximum 1) | `0.3` | Also keep a frame whose histogram distance to the frame compared before it is above this, from 0 (one color distribution) to 1 (disjoint). |
| `max_frames` | integer (minimum 1) or null | `null` | Stop after this many frames, from the start; None keeps all. |
| `analysis_fps` | number (exclusiveMinimum 0) | `2.0` | How many frames per second are compared for scene cuts, at most. |
| `min_scene_gap_s` | number (minimum 0) | `2.0` | The least time from the frame kept before to a scene cut, in seconds. |
| `comparison` | object | `{"size": [64, 36], "bins": 16}` | The size frames are compared at and the histogram bins per channel. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `pyav` | 3 | (BSD-2-Clause) AND (BSD-2-Clause-Patent) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (BSD-3-Clause-Clear) AND (FTL OR GPL-2.0-or-later) AND (GPL-2.0-only) AND (GPL-2.0-or-later) AND (LGPL-2.1-or-later) AND (LGPL-3.0-or-later) AND (LGPL-3.0-or-later OR GPL-2.0-or-later) AND (MIT) AND (Zlib) | strong | every value |

### Machine-readable

[video.sample_frames.json](video.sample_frames.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 2.

### What the record of a result counts

- The result's record, under `senselab:validation`, counts: `held_frames`, instants of the rate at which no new frame was there and the one before was still on screen; `late_frames`, instants whose frame may be one too late, by the rounding of the frame times; `passed_over`, instants that a frame is just too early for, so that the next one was taken; `covered_ns`, nanoseconds that the frames read cover.
