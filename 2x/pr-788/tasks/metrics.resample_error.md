# `metrics.resample_error`

Relative RMS error of a resampled series against its reference.

Helps answer: [How well does a model do on my data?](../index.html#evaluating-models)

## What you get

### `metric` (Metric)

Relative RMS error of a resampled series against its reference.

- **Units:** A fraction.
- **Time resolution:** One number per comparison.




## What it is used for

Checking a resampling chain.

## Limits

- Both series must have the same rate and length.

## Choosing a backend

The execution profile picks the backend: by default the first listed that serves the model.

| Backend | Pick it when | Runs in | Devices | GPU memory | Commercial use |
|---|---|---|---|---|---|
| `numpy-resample-error` | The only backend: the standard computation, no model. | this Python | cpu | - | yes |

This task loads no model.

## Example

```python
import senselab as sl

result = sl.metrics.resample_error("path/to/reference", "path/to/hypothesis")
metric = result.outputs["metric"]
```

## API details

Score a resampled series against its reference: the relative RMS error.

`senselab.metrics.resample_error(...)` runs the task once. `senselab.metrics.ResampleError(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "metrics.resample_error", "inputs": {"reference": "<path>", "hypothesis": "<path>"}, "params": {}, "model": null, "backend_params": {}}`.

Inputs:

| Port | Type | Given as |
|---|---|---|
| `reference` | `RegularSeries` | a path to a local file, read when the call runs, or the RegularSeries object |
| `hypothesis` | `RegularSeries` | a path to a local file, read when the call runs, or the RegularSeries object |

Params. Base for a task's params.

No params.

Constraints between inputs or params:

- `{"kind": "inputs_agree", "ports": ["reference", "hypothesis"], "property": "channels"}`
- `{"kind": "inputs_agree", "ports": ["reference", "hypothesis"], "property": "sampling_rate"}`
- `{"kind": "inputs_agree", "ports": ["reference", "hypothesis"], "property": "frames"}`

Backends in detail:

| Backend | Version | Code licence | Copyleft | Supports |
|---|---|---|---|---|
| `numpy-resample-error` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

Machine-readable: [metrics.resample_error.json](metrics.resample_error.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
