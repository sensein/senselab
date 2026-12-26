# `labels.membership`

The top labels of each window, from a classifier's scores.

Helps answer: [What emotion or affect is expressed?](../index.html#emotion-and-affect), [How good is the recording?](../index.html#recording-quality)

## What you get

### `labels` (Intervals)

The top labels of each window, from a classifier's scores.

- **Units:** Labels with their scores from 0 to 1.
- **Time resolution:** One row per kept label per window.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)



## What it is used for

Turning per-label scores into a readable list of what was detected where.

## Limits

- Keeps the top `top_k` labels whatever their scores; filter low scores yourself.

## Choosing a backend

The execution profile picks the backend: by default the first listed that serves the model.

| Backend | Pick it when | Runs in | Devices | GPU memory | Commercial use |
|---|---|---|---|---|---|
| `numpy` | The only backend: no model. | this Python | cpu | - | yes |

This task loads no model.

## Example

```python
import senselab as sl

result = sl.labels.membership(scores)  # scores: values an earlier call returned
labels = result.outputs["labels"]
```

## API details

Pick the labels with the largest scores in each window of `Intervals` scores: one row per kept label.

`senselab.labels.membership(...)` runs the task once. `senselab.labels.Membership(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "labels.membership", "inputs": {"scores": "<object>"}, "params": {}, "model": null, "backend_params": {}}`.

Inputs:

| Port | Type | Given as |
|---|---|---|
| `scores` | `Intervals` | the Intervals object as its format schema gives it; a string is not read as a path |

Params. Params of `labels.membership`: `top_k`, the labels kept per window.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `top_k` | integer (minimum 1) | `1` | Labels kept per window, best first. |

Backends in detail:

| Backend | Version | Code licence | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

Machine-readable: [labels.membership.json](labels.membership.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
