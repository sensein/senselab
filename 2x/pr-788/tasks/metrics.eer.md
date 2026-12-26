# `metrics.eer`

Equal error rate of same-speaker and different-speaker trials scored by cosine.

Helps answer: [How well does a model do on my data?](../index.html#evaluating-models), [Who is speaking, and when?](../index.html#who-is-speaking-and-when)

## What you get

### `metric` (Metric)

Equal error rate of same-speaker and different-speaker trials scored by cosine.

- **Units:** A fraction; 0 is perfect.
- **Time resolution:** One number per comparison.




## What it is used for

Checking a speaker model, or a threshold for `audio.speaker_similarity`, on your data.

## Limits

- Needs both same-speaker and different-speaker trials.

## Choosing a backend

The execution profile picks the backend: by default the first listed that serves the model.

| Backend | Pick it when | Runs in | Devices | GPU memory | Commercial use |
|---|---|---|---|---|---|
| `numpy-eer` | The only backend: the standard computation, no model. | this Python | cpu | - | yes |

This task loads no model.

## Example

```python
import senselab as sl

result = sl.metrics.eer(trials)  # trials: values an earlier call returned
metric = result.outputs["metric"]
```

## API details

Score speaker-verification trials: the equal error rate of the cosine similarity of each pair.

`senselab.metrics.eer(...)` runs the task once. `senselab.metrics.Eer(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "metrics.eer", "inputs": {"trials": "<object>"}, "params": {}, "model": null, "backend_params": {}}`.

Inputs:

| Port | Type | Given as |
|---|---|---|
| `trials` | `Trials` | the Trials object as its format schema gives it; a string is not read as a path |

Params. Base for a task's params.

No params.

Backends in detail:

| Backend | Version | Code licence | Copyleft | Supports |
|---|---|---|---|---|
| `numpy-eer` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

Machine-readable: [metrics.eer.json](metrics.eer.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
