# `signal.windows`

Fixed-length windows across a recording or video.

**Helps answer:** [How do I prepare, cut and combine recordings for analysis?](../questions/preparing-recordings/index.html), [What is in the video, and when do events happen?](../questions/events-in-video/index.html)

**Used for:** Windowed analyses: scores, spectra or embeddings every few seconds.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-signal-windows)

</div>

## What you get

### `windows` (Intervals)

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the input's clock.
- **Time resolution:** Sample-exact edges.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

## Example

```python
from huggingface_hub import hf_hub_download

import senselab as sl

series = hf_hub_download("sensein/senselab-examples", "audio/read_speech.flac", repo_type="dataset", revision="427e01a65937e8b0996a038afb9178a8ea3b8332")
result = sl.signal.windows(series, length_s=1.0)
windows = result.outputs["windows"]
```

## Limits and accuracy

- The last partial window follows the `tail` rule.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | Windows a series. | this Python | cpu | - | yes | - |
| `pyav` | Windows a video by its frame times. | own env `av` | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Windows of `length_s` every `hop_s` from the start of a series or a video, as intervals on its clock.

Times are integer nanoseconds from the first sample of a series or from the start of a video's container; the last
window ends at the series' length, floored, or one frame step after a video's last frame. A span no longer than a
window is one window over all of it. `tail` says what happens past the last whole window; a series refuses a bare
group, which has no clock. The intervals' time step is the series' sample step, or a video's frame step (its median
spacing, for a variable frame rate). With `align="frames"` of a video each edge is a frame time; a window that then
holds no frame (over a gap) has zero length and keeps its label.

`senselab.signal.windows(...)` runs the task once. `senselab.signal.Windows(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "signal.windows", "inputs": {"series": "<path>"}, "params": {"length_s": 1.0}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `series` | `Sequenced` | The sound, other series, or video to divide. Give a path to a local file, read when the call runs, or the Accelerometry, Audio, RegularRecording or Video object. |

### Settings

Params of `signal.windows`: the window `length_s`, the `hop_s` between starts, the `tail` rule, `align`.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `length_s` | number (exclusiveMinimum 0) | required | Window length in seconds. |
| `hop_s` | number (exclusiveMinimum 0) or null | `null` | Seconds between window starts; None is `length_s`, so the windows tile. |
| `tail` | `"pin"` or `"fold"` or `"drop"` | `"pin"` | What happens past the last whole window. `pin`: one more window ends at the series' end. `fold`, `drop`: the windows tile and a tail shorter than `min_tail_s` joins the last window or is dropped. |
| `min_tail_s` | number (minimum 0) | `0.0` | The shortest tail kept as a window of its own, under `fold` or `drop`. |
| `align` | `"time"` or `"frames"` | `"time"` | `time`: edges at the plan's instants. `frames`: each edge moves to the first frame time at or after it, so a window holds whole frames; a video's backend takes it. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 2 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | `align`: 'time' |
| `pyav` | 2 | (BSD-2-Clause) AND (BSD-2-Clause-Patent) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (BSD-3-Clause-Clear) AND (FTL OR GPL-2.0-or-later) AND (GPL-2.0-only) AND (GPL-2.0-or-later) AND (LGPL-2.1-or-later) AND (LGPL-3.0-or-later) AND (LGPL-3.0-or-later OR GPL-2.0-or-later) AND (MIT) AND (Zlib) | strong | every value |

### Machine-readable

[signal.windows.json](signal.windows.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 2.
