# `labels.membership`

The top labels of each window or span, from a classifier's scores.

**Helps answer:** [What emotion or affect is expressed?](../questions/emotion-and-affect/index.html), [How good is the recording?](../questions/recording-quality/index.html)

**Used for:** Turning per-label scores into a readable list of what was detected where.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-labels-membership)

</div>

## What you get

### `labels` (LabelScores)

- **Units:** Labels with the classifier's scores: shares or sigmoid scores from 0 to 1, or unbounded logits where the classifier gives those.
- **Time resolution:** One row per kept label per window or span, of the type of `scores`.

## Example

```python
import senselab as sl

scores = sl.text.classify("a fine day, then rain").outputs["scores"]
print(scores)  # one row per label, with its score
top = sl.labels.membership(scores).outputs["labels"]
print(top)  # the top label, with its score
```

## Limits and accuracy

- Keeps the top `top_k` labels whatever their scores; filter low scores yourself.
- Rows of `TextSpans` with the same start and end are one span; a label twice in a span is refused.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Pick the labels with the largest scores in each window or span: one row per kept label.

`scores` are `Intervals`, a row per window and a column of scores per label, or `TextSpans`, a row per span and
label with its score. `labels` is of the same type.

`senselab.labels.membership(...)` runs the task once. `senselab.labels.Membership(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "labels.membership", "inputs": {"scores": "<object>"}, "params": {}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `scores` | `LabelScores` | One row per window and one score column per label, as `audio.classify` gives them, or one row per span and label with its score, as `text.classify` gives them. Give the Intervals or TextSpans object as its format schema gives it; a string is not read as a path. |

### Settings

Params of `labels.membership`: `top_k`, the labels kept per window or span.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `top_k` | integer (minimum 1) | `1` | Labels kept per window or span, best first. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[labels.membership.json](labels.membership.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
