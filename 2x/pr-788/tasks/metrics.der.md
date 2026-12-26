# `metrics.der`

Diarization error rate: missed speech, false alarm and speaker confusion over the reference's speech time.

Helps answer: [How well does a model do on my data?](../index.html#evaluating-models), [Who is speaking, and when?](../index.html#who-is-speaking-and-when)

## What you get

### `metric` (Metric)

Diarization error rate: missed speech, false alarm and speaker confusion over the reference's speech time.

- **Units:** A fraction; 0 is perfect.
- **Time resolution:** One number per comparison.




## What it is used for

Checking diarization on hand-labelled turns from your recordings.

## Limits

- A forgiveness collar around boundaries changes the result; report the one used.

## Choosing a backend

The execution profile picks the backend: by default the first listed that serves the model.

| Backend | Pick it when | Runs in | Devices | GPU memory | Commercial use |
|---|---|---|---|---|---|
| `numpy-der` | The only backend: the standard computation, no model. | this Python | cpu | - | yes |

This task loads no model.

## Example

```python
import senselab as sl

result = sl.metrics.der(reference, hypothesis)  # reference, hypothesis: values an earlier call returned
metric = result.outputs["metric"]
```

## API details

Score hypothesis speaker turns against reference turns: the diarization error rate.

`senselab.metrics.der(...)` runs the task once. `senselab.metrics.Der(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "metrics.der", "inputs": {"reference": "<object>", "hypothesis": "<object>"}, "params": {}, "model": null, "backend_params": {}}`.

Inputs:

| Port | Type | Given as |
|---|---|---|
| `reference` | `Intervals` | the Intervals object as its format schema gives it; a string is not read as a path |
| `hypothesis` | `Intervals` | the Intervals object as its format schema gives it; a string is not read as a path |

Params. Params of `metrics.der`: `collar` in s, split over both sides of each reference boundary; `skip_overlap`.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `collar` | number (minimum 0.0) | `0.0` |  |
| `skip_overlap` | boolean | `false` |  |

Constraints between inputs or params:

- `{"kind": "inputs_agree", "ports": ["reference", "hypothesis"], "property": "clock_id"}`

Backends in detail:

| Backend | Version | Code licence | Copyleft | Supports |
|---|---|---|---|---|
| `numpy-der` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

Machine-readable: [metrics.der.json](metrics.der.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
