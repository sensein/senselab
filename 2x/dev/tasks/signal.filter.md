# `signal.filter`

The series filtered (low-pass, high-pass, band-pass, notch or detrend) without shifting it in time.

**Helps answer:** [How do I prepare, cut and combine recordings for analysis?](../questions/preparing-recordings/index.html)

**Used for:** Removing hum, drift or out-of-band noise before measuring.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-signal-filter)

</div>

## What you get

### `filtered` (RegularSeries)

- **Units:** The series' own units, as the input.
- **Time resolution:** Sample by sample.
- **Stored as:** `timestamps_ns` (ns), `mtime_ns` (ns), `absolute_start_ns` (ns)

## Example

```python
from huggingface_hub import hf_hub_download

import senselab as sl

series = hf_hub_download("sensein/senselab-examples", "audio/read_speech.flac", repo_type="dataset", revision="427e01a65937e8b0996a038afb9178a8ea3b8332")
result = sl.signal.filter(series, kind='lowpass', cutoff_hz=[100.0])
filtered = result.outputs["filtered"]
```

## Limits and accuracy

- Filtering changes the signal that voice measures are computed from; record the settings used.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: plain signal processing, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Filter each channel of a regularly sampled series, in zero phase, keeping its rate and class.

A Butterworth filter in second-order sections runs forward and backward (`sosfiltfilt`), so its gain is the
square of the design's and a feature stays at its sample. The notch is a band-stop of half-width
`notch_half_width` times its frequency. `detrend` subtracts a least-squares polynomial of degree `order`.

`senselab.signal.filter(...)` runs the task once. `senselab.signal.Filter(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "signal.filter", "inputs": {"series": "<path>"}, "params": {"kind": "lowpass", "cutoff_hz": [100.0]}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `series` | `RegularSeries` | The sound or other evenly sampled series to filter. Give a path to a local file, read when the call runs, or the Accelerometry, Audio or RegularRecording object. |

### Settings

Params of `signal.filter`: the `kind`, its `cutoff_hz` and its `order`.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `kind` | `"lowpass"` or `"highpass"` or `"bandpass"` or `"bandstop"` or `"notch"` or `"detrend"` | required | The filter, or `detrend` to remove a polynomial. |
| `cutoff_hz` | array of number | required | Cutoff in Hz: one for lowpass, highpass and notch, two ascending band edges for bandpass and bandstop, none for detrend. |
| `order` | integer or null | `null` | Butterworth order, or the polynomial degree of detrend; None takes `data/filter.yaml`'s. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[signal.filter.json](signal.filter.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
