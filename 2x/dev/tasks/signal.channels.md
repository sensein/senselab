# `signal.channels`

One channel mixed from several (mean or vector magnitude), or re-referenced channels.

**Helps answer:** [How do I prepare, cut and combine recordings for analysis?](../questions/preparing-recordings/index.html)

**Used for:** Mixing stereo audio to mono, or taking the magnitude of three-axis accelerometry.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-signal-channels)

</div>

## What you get

### `channels` (RegularSeries)

- **Units:** The series' own units, as the input.
- **Time resolution:** Sample by sample.
- **Stored as:** `timestamps_ns` (ns), `mtime_ns` (ns), `absolute_start_ns` (ns)

## Example

```python
from huggingface_hub import hf_hub_download

import senselab as sl

series = hf_hub_download("sensein/senselab-examples", "audio/read_speech.flac", repo_type="dataset", revision="427e01a65937e8b0996a038afb9178a8ea3b8332")
result = sl.signal.channels(series, op='mean')
channels = result.outputs["channels"]
```

## Limits and accuracy

- Mixing two microphones can cancel or blur sound picked up at different delays.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: plain signal processing, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Apply a channel operation to a regularly sampled series, keeping its rate and class.

`mean` and `vector_magnitude` give one channel, named `mean` and `magnitude`, of the type and units of the
channels combined; they refuse channels that differ in either. `vector_magnitude` refuses sound:
`signal.envelope` gives its level. `mean` refuses channels that cancel each other to silence; what cancels in
part is not noticed. `rereference` keeps every channel and records the
reference on each. The sum is in float64 and the output float32.

`senselab.signal.channels(...)` runs the task once. `senselab.signal.Channels(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "signal.channels", "inputs": {"series": "<path>"}, "params": {"op": "mean"}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `series` | `RegularSeries` | The sound or other evenly sampled series whose channels to pick or combine. Give a path to a local file, read when the call runs, or the Accelerometry, Audio or RegularRecording object. |

### Settings

Params of `signal.channels`: the operation `op` over the channels named in `channels`.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `op` | `"select"` or `"vector_magnitude"` or `"mean"` or `"rereference"` | required | select: keep `channels` in that order; vector_magnitude: their Euclidean norm; mean: their average; rereference: every channel minus the mean of `channels`. |
| `channels` | array of string | `[]` | Channel names; empty means every channel, except for `select`, which needs at least one. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 3 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[signal.channels.json](signal.channels.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 2.
