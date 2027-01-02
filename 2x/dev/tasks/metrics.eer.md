# `metrics.eer`

Equal error rate of same-speaker and different-speaker trials scored by cosine.

**Helps answer:** [How well does a model do on my data?](../questions/evaluating-models/index.html), [Who is speaking, and when?](../questions/who-is-speaking-and-when/index.html)

**Used for:** Checking a speaker model, or a threshold for `audio.speaker_similarity`, on your data.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-metrics-eer)

</div>

## What you get

### `metric` (Metric)

- **Units:** A fraction; 0 is perfect.
- **Time resolution:** One number per comparison.

## Example

```python
import senselab as sl

result = sl.metrics.eer(trials)  # trials: values an earlier call returned
metric = result.outputs["metric"]
```

## Limits and accuracy

- Needs both same-speaker and different-speaker trials.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy-eer` (stack `metric`) | The only backend: the standard computation, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Score speaker-verification trials: the equal error rate of the cosine similarity of each pair.

`senselab.metrics.eer(...)` runs the task once. `senselab.metrics.Eer(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "metrics.eer", "inputs": {"trials": "<object>"}, "params": {}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `trials` | `Trials` | Pairs of embeddings, each marked as the same speaker or not. Give the Trials object as its format schema gives it; a string is not read as a path. |

### Settings

Base for a task's params.

No params.

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy-eer` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[metrics.eer.json](metrics.eer.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
