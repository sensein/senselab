# `metrics.der`

Diarization error rate: missed speech, false alarm and speaker confusion over the reference's speech time.

**Helps answer:** [How well does a model do on my data?](../questions/evaluating-models/index.html), [Who is speaking, and when?](../questions/who-is-speaking-and-when/index.html)

**Used for:** Checking diarization on hand-labeled turns from your recordings.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-metrics-der)

</div>

## What you get

### `metric` (Metric)

- **Units:** A fraction; 0 is perfect.
- **Time resolution:** One number per comparison.

## Example

```python
import senselab as sl

result = sl.metrics.der(reference, hypothesis)  # reference, hypothesis: values an earlier call returned
metric = result.outputs["metric"]
```

## Limits and accuracy

- A forgiveness collar around boundaries changes the result; report the one used.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy-der` (stack `metric`) | The only backend: the standard computation, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Score hypothesis speaker turns against reference turns: the diarization error rate.

`senselab.metrics.der(...)` runs the task once. `senselab.metrics.Der(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "metrics.der", "inputs": {"reference": "<object>", "hypothesis": "<object>"}, "params": {}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `reference` | `Intervals` | The speaker turns taken as true, labeled by speaker. Give the Intervals object as its format schema gives it; a string is not read as a path. |
| `hypothesis` | `Intervals` | The speaker turns to score, on the same clock. Its speaker names may differ. Give the Intervals object as its format schema gives it; a string is not read as a path. |

### Settings

Params of `metrics.der`.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `collar` | number (minimum 0.0) | `0.0` | The seconds around each boundary of the reference that are not scored, half on each side. |
| `skip_overlap` | boolean | `false` | Leave out the times at which the reference has more than one speaker. |

Constraints between inputs or settings:

- `{"kind": "inputs_agree", "ports": ["reference", "hypothesis"], "property": "clock_id"}`

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy-der` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[metrics.der.json](metrics.der.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
