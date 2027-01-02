# `video.tiles`

Where each participant's tile is in a recorded video call, where its name label is, and which rule found it.

**Helps answer:** [How do I prepare, cut and combine recordings for analysis?](../questions/preparing-recordings/index.html), [What is in the video, and when do events happen?](../questions/events-in-video/index.html)

**Used for:** Telling the participants of a recorded call apart before measuring each one's face.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** none to choose; a backend loads its own, listed below
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-video-tiles)

</div>

## What you get

### `tiles` (Intervals)

Where each participant's tile is in a recorded video call, where its name label is, and which rule found it.

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the video's clock; boxes in pixels of the upright frame; a confidence from 0 to 1.
- **Time resolution:** One row per tile, over the whole video.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

<details markdown="1">
<summary>13 columns from the <code>opencv</code> backend, with their units</summary>

| Column | Unit |
|---|---|
| `x` | px |
| `y` | px |
| `width` | px |
| `height` | px |
| `label_x` | px |
| `label_y` | px |
| `label_width` | px |
| `label_height` | px |
| `confidence` | 1 |
| `gutter` | 1 |
| `aspect_split` | 1 |
| `face_split` | 1 |
| `whole_frame` | 1 |

</details>

### `layout` (Intervals)

When the call shows these tiles (`reference`), some of them (`subset`) or another layout (`different`).

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the video's clock; counts.
- **Time resolution:** One row per run of sampled frames; a change is timed to the sample that first shows it.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

<details markdown="1">
<summary>2 columns from the <code>opencv</code> backend, with their units</summary>

| Column | Unit |
|---|---|
| `n_tiles` | 1 |
| `samples` | 1 |

</details>

## Example

```python
import senselab as sl

result = sl.video.tiles("path/to/video")
tiles = result.outputs["tiles"]
```

## Limits and accuracy

- For calls recorded in gallery view with fixed tiles: a row of `layout` that is not `reference` marks where the tiles do not hold.
- Each tile is one camera's picture, from its own place and with its own lens: do not compare positions or sizes between tiles, and do not conclude that two people look at each other. The tiles share the recording's clock, but each picture came with a delay of its own, which is not known. A tile is not a person: several can be in it.
- When no tile is found, the whole frame is one tile with confidence 0. Look at the tiles before you use them.
- The settings come from senselab 1.x and are not fitted.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `opencv` | The only backend: image rules and OpenCV's face detector, on the CPU. | own env `opencv` | cpu | - | yes | yes |

Models a backend loads by itself, which a call does not name:

| Model | Backend | Role | Loaded for | License | Commercial use |
|---|---|---|---|---|---|
| `package:opencv-python-headless==4.14.0.94/cv2/data/haarcascade_frontalface_default.xml#sha256=0f7d4527844eb514d4a4948e822da90fbb16a34a0bbbbc6adc6498747a5aafb0` | opencv | faces | every call | LicenseRef-Intel-OpenCV | yes |

<a id="api-details"></a>

## Settings and programming details

Find the fixed participant tiles of a video call recorded in gallery view, and when the layout differs.

`tiles` has one row per tile, labeled `T0`, `T1` and so on in reading order, over the whole video. Its columns are
the tile's box in the video's pixels, inside its border (`x`, `y`, `width`, `height`), the box of the name label
within the tile (`label_x`, `label_y`, `label_width`, `label_height`), a `confidence`, and which rule found the
tile, one of them 1: `gutter` (dark lines or an image seam), `aspect_split` (faces in every cell of an equal grid),
`face_split` (groups of faces apart from each other) or `whole_frame` (no tile was found; confidence 0 and no
label).

A rotation that the file states, as many phone videos do, is applied: frames are upright, and boxes are in the
pixels of the upright frame. A file that states a mirroring, an angle that is no multiple of 90 degrees or a
rotation that changes is refused.

`layout` has one row per run of sampled frames with one arrangement: `reference` (the tiles), `subset` (some of
them) or `different`, with the `n_tiles` seen and the `samples` in the run. A change is timed to the sample that
first shows it.

Each tile is one camera's picture, from its own place and with its own lens. Do not compare positions or sizes
between tiles, and do not conclude that two people look at each other. The tiles share the recording's clock, but
each picture came with a delay of its own, which is not known. A tile is not a person: several can be in it.

`senselab.video.tiles(...)` runs the task once. `senselab.video.Tiles(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "video.tiles", "inputs": {"video": "<path>"}, "params": {}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `video` | `Video` | The recording of a video call in gallery view. Give a path to a local file, read when the call runs, or the Video object. |

### Settings

Base for a task's params.

No params.

### Settings of one backend

Params of the `opencv` backend, given as `backend_params={"opencv": {...}}`:

| Param | Type | Default | Meaning |
|---|---|---|---|
| `settings` | object | `{"sample_frames": 48, "sample_margin": 0.01, "analysis_width": 960, "dark_level": 0.16, "gutter_fraction": 0.97, "min_tile_fraction": 0.12, "match_iou": 0.9, "signature_fraction": 0.02, "refine_iou": 0.5, "equalize_tolerance": 0.1, "label_width_fraction": 0.3, "label_height_fraction": 0.08, "border_inset_fraction": 0.012, "split": {"sample_frames": 12, "width": 1920, "aspects": [1.7778, 1.3333], "aspect_tolerance": 0.05, "max_grid": 4, "seam_search_fraction": 0.04, "seam_min_z": 8.0, "seam_dominance": 3.0, "seam_percentile": 99.0, "seam_max_gutter_px": 8, "seam_lags": [1, 3], "seam_band_inset": 0.05, "face_width": 960, "face_scale_step": 1.1, "face_neighbors": 5, "face_min_fraction": 0.5, "face_max_straddle": 0.2, "face_gap_widths": 1.0, "face_cell_aspects": [1.25, 2.0]}}` |  |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `opencv` | 1 | (Apache-2.0) AND (BSD-2-Clause) AND (BSD-2-Clause-Patent) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (BSD-3-Clause-Clear) AND (FTL OR GPL-2.0-or-later) AND (GPL-2.0-only) AND (GPL-2.0-or-later) AND (GPL-3.0-or-later WITH GCC-exception-3.1) AND (LGPL-2.1-or-later) AND (LGPL-3.0-or-later) AND (LGPL-3.0-or-later OR GPL-2.0-or-later) AND (MIT) AND (Zlib) AND (libpng-2.0) | strong | every value |

### Machine-readable

[video.tiles.json](video.tiles.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
