# `metrics.event_detection`

Detection of point events against reference events within a time tolerance.

Helps answer: [How well does a model do on my data?](../index.html#evaluating-models), [What is in the video, and when do events happen?](../index.html#events-in-video)

## What you get

### `metric` (Metric)

Detection of point events against reference events within a time tolerance.

- **Units:** A fraction (precision, recall or F1).
- **Time resolution:** One number per comparison.




## What it is used for

Checking peak or event detectors against hand-marked times.

## Limits

- Results depend on the tolerance; report it.

## Choosing a backend

The execution profile picks the backend: by default the first listed that serves the model.

| Backend | Pick it when | Runs in | Devices | GPU memory | Commercial use |
|---|---|---|---|---|---|
| `numpy-event-detection` | The only backend: the standard computation, no model. | this Python | cpu | - | yes |

This task loads no model.

## Example

```python
import senselab as sl

result = sl.metrics.event_detection(reference, hypothesis, measure='f1')  # reference, hypothesis: values an earlier call returned
metric = result.outputs["metric"]
```

## API details

Score hypothesis events against reference events by time, within a tolerance of frames.

`senselab.metrics.event_detection(...)` runs the task once. `senselab.metrics.EventDetection(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "metrics.event_detection", "inputs": {"reference": "<object>", "hypothesis": "<object>"}, "params": {"measure": "f1"}, "model": null, "backend_params": {}}`.

Inputs:

| Port | Type | Given as |
|---|---|---|
| `reference` | `Events` | the Events object as its format schema gives it; a string is not read as a path |
| `hypothesis` | `Events` | the Events object as its format schema gives it; a string is not read as a path |

Params. Params of `metrics.event_detection`: the `measure`, the `tolerance_frames` and one `label`.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `measure` | `"precision"` or `"recall"` or `"f1"` | required | What to score. |
| `tolerance_frames` | integer (minimum 0) | `1` | How many frames of the reference's time step apart two events may be and still match. |
| `label` | string or null | `null` | The one label to score; none pools every label. |

Constraints between inputs or params:

- `{"kind": "inputs_agree", "ports": ["reference", "hypothesis"], "property": "clock_id"}`

Backends in detail:

| Backend | Version | Code licence | Copyleft | Supports |
|---|---|---|---|---|
| `numpy-event-detection` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

Machine-readable: [metrics.event_detection.json](metrics.event_detection.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
