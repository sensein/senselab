# `signal.resample`

The series at a new sampling rate.

**Helps answer:** [How do I prepare, cut and combine recordings for analysis?](../questions/preparing-recordings/index.html)

**Used for:** Bringing recordings to the rate a model or a measure expects, such as 16 kHz for most speech models.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-signal-resample)

</div>

## What you get

### `series` (RegularSeries)

- **Units:** The series' own units, as the input.
- **Time resolution:** Sample by sample.
- **Stored as:** `timestamps_ns` (ns), `mtime_ns` (ns), `absolute_start_ns` (ns)

## Example

```python
from huggingface_hub import hf_hub_download

import senselab as sl

series = hf_hub_download("sensein/senselab-examples", "audio/read_speech.flac", repo_type="dataset", revision="427e01a65937e8b0996a038afb9178a8ea3b8332")
result = sl.signal.resample(series, target_rate=16000)
series = result.outputs["series"]
```

## Limits and accuracy

- Downsampling removes everything above half the new rate.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy-sinc` (stack `dsp`) | The only backend: a windowed-sinc resampler computed in float64. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Resample a regularly sampled series to `target_rate`, keeping its channels and gain.

The sum is computed in float64, whatever the input's dtype, and the output is float32.

`senselab.signal.resample(...)` runs the task once. `senselab.signal.Resample(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "signal.resample", "inputs": {"series": "<path>"}, "params": {"target_rate": 16000}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `series` | `RegularSeries` | The sound or other evenly sampled series to resample. Give a path to a local file, read when the call runs, or the Accelerometry, Audio or RegularRecording object. |

### Settings

Params of `signal.resample`: `target_rate` in Hz.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `target_rate` | integer (exclusiveMinimum 0) | required | The sampling rate to resample to, in Hz. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy-sinc` | 5 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[signal.resample.json](signal.resample.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 5.
