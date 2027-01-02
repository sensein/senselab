# `metrics.resample_error`

Relative RMS error of a resampled series against its reference.

**Helps answer:** [How well does a model do on my data?](../questions/evaluating-models/index.html)

**Used for:** Checking a resampling chain.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-metrics-resample-error)

</div>

## What you get

### `metric` (Metric)

- **Units:** A fraction.
- **Time resolution:** One number per comparison.

## Example

```python
import senselab as sl

result = sl.metrics.resample_error("path/to/reference", "path/to/hypothesis")
metric = result.outputs["metric"]
```

## Limits and accuracy

- Both series must have the same rate and length.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy-resample-error` (stack `metric`) | The only backend: the standard computation, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Score a resampled series against its reference: the relative RMS error.

`senselab.metrics.resample_error(...)` runs the task once. `senselab.metrics.ResampleError(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "metrics.resample_error", "inputs": {"reference": "<path>", "hypothesis": "<path>"}, "params": {}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `reference` | `RegularSeries` | The series taken as exact. Give a path to a local file, read when the call runs, or the Accelerometry, Audio or RegularRecording object. |
| `hypothesis` | `RegularSeries` | The resampled series to score. Give a path to a local file, read when the call runs, or the Accelerometry, Audio or RegularRecording object. |

### Settings

Base for a task's params.

No params.

Constraints between inputs or settings:

- `{"kind": "inputs_agree", "ports": ["reference", "hypothesis"], "property": "channels"}`
- `{"kind": "inputs_agree", "ports": ["reference", "hypothesis"], "property": "sampling_rate"}`
- `{"kind": "inputs_agree", "ports": ["reference", "hypothesis"], "property": "frames"}`

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy-resample-error` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[metrics.resample_error.json](metrics.resample_error.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
