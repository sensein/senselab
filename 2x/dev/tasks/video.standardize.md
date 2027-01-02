# `video.standardize`

A copy of the video in one standard format (H.264 and AAC in MP4) that every tool can seek in, with its original timing.

**Helps answer:** [What is in the video, and when do events happen?](../questions/events-in-video/index.html)

**Used for:** Making videos from many phones and cameras readable the same way before analysis.

<div class="glance" markdown="1">

- **Runs on:** CPU, NVIDIA GPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-video-standardize)

</div>

## What you get

### `video` (Video)

- **Units:** A video file.
- **Time resolution:** Frame by frame, the input's timestamps.
- **Stored as:** `mtime_ns` (ns), `absolute_start_ns` (ns), `start_ns` (ns), `end_ns` (ns)

## Example

```python
from huggingface_hub import hf_hub_download

import senselab as sl

video = hf_hub_download("sensein/senselab-examples", "video/big_buck_bunny_10s_no_audio.mp4", repo_type="dataset", revision="427e01a65937e8b0996a038afb9178a8ea3b8332")
result = sl.video.standardize(video, profile='archival')
video = result.outputs["video"]
```

## Limits and accuracy

- Re-encoding loses some image quality; analyze the original when that matters.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `libx264` (stack `ffmpeg`) | Encodes on the CPU, the default. | own env `ffmpeg` | cpu | - | yes | - |
| `nvenc` (stack `ffmpeg`) | Encodes on an NVIDIA GPU, faster for many videos. | own env `ffmpeg` | cuda | not declared | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Re-encode a video to one seek-friendly H.264 and AAC MP4, keeping its native timestamps.

The output is H.264 High, `yuv420p`, AAC, `+faststart`, metadata stripped, no B-frames, a keyframe every
`round(fps)` frames, rotation applied, odd sizes cropped to even, the first video and first audio stream only,
also where only a later audio stream has a decoder. It is on the input's clock. A source that already conforms is
remuxed, and one whose audio alone differs has only the audio re-encoded. A file with no video stream (`no-video`)
or no frame (`no-frames`), or whose data is no video (`unreadable`), is an `Absent` output; a file that could not
be probed in time, or whose codec this build of FFmpeg does not decode, is a fault. An output that fails its check
(frame count, timestamps within the tolerance, GOP, no B-frames, geometry, audio) is a content fault and leaves no
file.

`senselab.video.standardize(...)` runs the task once. `senselab.video.Standardize(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "video.standardize", "inputs": {"video": "<path>"}, "params": {"profile": "archival"}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `video` | `Video` | The video to encode again. Give a path to a local file, read when the call runs, or the Video object. |

### Settings

Params of `video.standardize`: the `profile` and the targets; a target left `None` keeps the source's.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `profile` | `"archival"` or `"transient"` | required | `archival`: the dataset-wide standard (x264 `slow`); `transient`: on-the-fly preparation. |
| `resolution` | integer or array or null | `null` | An int: the longest side at most that many pixels, never upscaled; `(width, height)`: per mode. |
| `resolution_mode` | `"fit"` or `"pad"` or `"crop"` or `"stretch"` | `"fit"` | How a `(width, height)` target is reached: `fit`, `pad` with black, `crop` or `stretch`. |
| `resolution_multiple` | integer (minimum 2) or null | `null` | Every side is floored to a multiple of this; None: 2, which yuv420p needs. |
| `fps` | number (exclusiveMinimum 0) or null | `null` | Resample to this constant rate, each output tick taking the nearest source frame; None: keep. |
| `audio_rate` | integer (exclusiveMinimum 0) or null | `null` | Resample the audio to this rate, in Hz. |
| `audio_channels` | integer (exclusiveMinimum 0) or null | `null` | Remix the audio to this many channels. |

### Settings of one backend

Params of the `libx264` backend, given as `backend_params={"libx264": {...}}`:

| Param | Type | Default | Meaning |
|---|---|---|---|
| `settings` | object | `{"profiles": {"archival": {"preset": "slow", "crf": 23, "nvenc_preset": null}, "transient": {"preset": "veryfast", "crf": 23, "nvenc_preset": "p4"}}, "gop": {"max_keyint": 300, "unknown_rate_keyint": 30}, "audio": {"stereo_kbps": 192, "kbps_per_channel": 96}, "threads": 4, "geometry": {"min_multiple": 2}, "check": {"pts_tolerance_ms": 1.0, "audio_tolerance_s": 0.05, "resampled_count_tolerance": 2, "vfr_relative_gap": 0.01, "vfr_min_gap_s": 0.001}, "timeouts": {"encode_s": 43200.0, "probe_s": 3600.0}}` |  |

Params of the `nvenc` backend, given as `backend_params={"nvenc": {...}}`:

| Param | Type | Default | Meaning |
|---|---|---|---|
| `settings` | object | `{"profiles": {"archival": {"preset": "slow", "crf": 23, "nvenc_preset": null}, "transient": {"preset": "veryfast", "crf": 23, "nvenc_preset": "p4"}}, "gop": {"max_keyint": 300, "unknown_rate_keyint": 30}, "audio": {"stereo_kbps": 192, "kbps_per_channel": 96}, "threads": 4, "geometry": {"min_multiple": 2}, "check": {"pts_tolerance_ms": 1.0, "audio_tolerance_s": 0.05, "resampled_count_tolerance": 2, "vfr_relative_gap": 0.01, "vfr_min_gap_s": 0.001}, "timeouts": {"encode_s": 43200.0, "probe_s": 3600.0}}` |  |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `libx264` | 4 | (0BSD) AND (AFL-2.1 OR GPL-2.0-or-later) AND (Apache-2.0) AND (Apache-2.0 OR BSD-3-Clause) AND (Apache-2.0 WITH LLVM-exception) AND (BSD-2-Clause) AND (BSD-3-Clause) AND (GPL-2.0-only OR FTL) AND (GPL-2.0-or-later) AND (GPL-2.0-or-later OR LGPL-3.0-or-later) AND (GPL-3.0-only) AND (GPL-3.0-only WITH GCC-exception-3.1) AND (HPND) AND (IJG AND BSD-3-Clause AND Zlib) AND (ISC) AND (LGPL-2.0-only) AND (LGPL-2.0-or-later) AND (LGPL-2.1-only) AND (LGPL-2.1-only OR MPL-1.1) AND (LGPL-2.1-or-later) AND (LicenseRef-Public-Domain) AND (LicenseRef-libglvnd) AND (MIT) AND (MIT AND MIT-open-group AND HPND AND HPND-sell-variant AND ISC) AND (OFL-1.1) AND (Python-2.0) AND (TCL) AND (Ubuntu-font-1.0) AND (X11 AND BSD-3-Clause) AND (Zlib) AND (blessing) AND (bzip2-1.0.6) AND (zlib-acknowledgement) | strong | every value |
| `nvenc` | 4 | (0BSD) AND (AFL-2.1 OR GPL-2.0-or-later) AND (Apache-2.0) AND (Apache-2.0 OR BSD-3-Clause) AND (Apache-2.0 WITH LLVM-exception) AND (BSD-2-Clause) AND (BSD-3-Clause) AND (GPL-2.0-only OR FTL) AND (GPL-2.0-or-later) AND (GPL-2.0-or-later OR LGPL-3.0-or-later) AND (GPL-3.0-only) AND (GPL-3.0-only WITH GCC-exception-3.1) AND (HPND) AND (IJG AND BSD-3-Clause AND Zlib) AND (ISC) AND (LGPL-2.0-only) AND (LGPL-2.0-or-later) AND (LGPL-2.1-only) AND (LGPL-2.1-only OR MPL-1.1) AND (LGPL-2.1-or-later) AND (LicenseRef-Public-Domain) AND (LicenseRef-libglvnd) AND (MIT) AND (MIT AND MIT-open-group AND HPND AND HPND-sell-variant AND ISC) AND (OFL-1.1) AND (Python-2.0) AND (TCL) AND (Ubuntu-font-1.0) AND (X11 AND BSD-3-Clause) AND (Zlib) AND (blessing) AND (bzip2-1.0.6) AND (zlib-acknowledgement) | strong | `profile`: 'transient' |

### Machine-readable

[video.standardize.json](video.standardize.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 2.
