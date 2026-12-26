# `metrics.interval_detection`

Detection of intervals against reference intervals by temporal overlap.

Helps answer: [How well does a model do on my data?](../index.html#evaluating-models)

## What you get

### `metric` (Metric)

Detection of intervals against reference intervals by temporal overlap.

- **Units:** A fraction (precision, recall, F1 or average precision).
- **Time resolution:** One number per comparison.




## What it is used for

Checking event or segment detectors against hand-marked intervals.

## Limits

- Results depend on the overlap threshold; report it.

## Choosing a backend

The execution profile picks the backend: by default the first listed that serves the model.

| Backend | Pick it when | Runs in | Devices | GPU memory | Commercial use |
|---|---|---|---|---|---|
| `numpy-interval-detection` | The only backend: the standard computation, no model. | this Python | cpu | - | yes |

This task loads no model.

## Example

```python
import senselab as sl

result = sl.metrics.interval_detection(reference, hypothesis, measure='f1')  # reference, hypothesis: values an earlier call returned
metric = result.outputs["metric"]
```

## API details

Score hypothesis intervals against reference intervals by temporal IoU.

`senselab.metrics.interval_detection(...)` runs the task once. `senselab.metrics.IntervalDetection(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "metrics.interval_detection", "inputs": {"reference": "<object>", "hypothesis": "<object>"}, "params": {"measure": "f1"}, "model": null, "backend_params": {}}`.

Inputs:

| Port | Type | Given as |
|---|---|---|
| `reference` | `Intervals` | the Intervals object as its format schema gives it; a string is not read as a path |
| `hypothesis` | `Intervals` | the Intervals object as its format schema gives it; a string is not read as a path |

Params. Params of `metrics.interval_detection`: the `measure`, one `tiou` in (0, 1] and one `label`.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `measure` | `"precision"` or `"recall"` or `"f1"` or `"ap"` | required | What to score; `ap` is this recording's average precision and needs a `score` value column. |
| `tiou` | number (maximum 1.0, exclusiveMinimum 0.0) or null | `null` | The temporal IoU a match needs; none is the packaged default, and for `ap` all packaged ones. |
| `label` | string or null | `null` | The one label to score; none pools every label. |

Constraints between inputs or params:

- `{"kind": "inputs_agree", "ports": ["reference", "hypothesis"], "property": "clock_id"}`

Backends in detail:

| Backend | Version | Code licence | Copyleft | Supports |
|---|---|---|---|---|
| `numpy-interval-detection` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

Machine-readable: [metrics.interval_detection.json](metrics.interval_detection.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
