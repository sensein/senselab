# `metrics.event_detection`

Detection of point events against reference events within a time tolerance.

**Helps answer:** [How well does a model do on my data?](../questions/evaluating-models/index.html), [What is in the video, and when do events happen?](../questions/events-in-video/index.html)

**Used for:** Checking peak or event detectors against hand-marked times.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-metrics-event-detection)

</div>

## What you get

### `metric` (Metric)

- **Units:** A fraction (precision, recall or F1).
- **Time resolution:** One number per comparison.

## Example

```python
import senselab as sl

result = sl.metrics.event_detection(reference, hypothesis, measure='f1')  # reference, hypothesis: values an earlier call returned
metric = result.outputs["metric"]
```

## Limits and accuracy

- Results depend on the tolerance; report it.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy-event-detection` (stack `metric`) | The only backend: the standard computation, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Score hypothesis events against reference events by time, within a tolerance of frames.

`senselab.metrics.event_detection(...)` runs the task once. `senselab.metrics.EventDetection(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "metrics.event_detection", "inputs": {"reference": "<object>", "hypothesis": "<object>"}, "params": {"measure": "f1"}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `reference` | `Events` | The labeled events taken as true. Give the Events object as its format schema gives it; a string is not read as a path. |
| `hypothesis` | `Events` | The labeled events to score. Give the Events object as its format schema gives it; a string is not read as a path. |

### Settings

Params of `metrics.event_detection`: the `measure`, the `tolerance_frames` and one `label`.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `measure` | `"precision"` or `"recall"` or `"f1"` | required | What to score. |
| `tolerance_frames` | integer (minimum 0) | `1` | How many frames of the reference's time step apart two events may be and still match. |
| `label` | string or null | `null` | The one label to score; none pools every label. |

Constraints between inputs or settings:

- `{"kind": "inputs_agree", "ports": ["reference", "hypothesis"], "property": "clock_id"}`

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy-event-detection` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[metrics.event_detection.json](metrics.event_detection.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
