# `text.valence`

The positive score less the negative score of each scored span of a text.

**Helps answer:** [What emotion or affect is expressed?](../questions/emotion-and-affect/index.html)

**Used for:** One signed number per transcript, or per window of it, from `text.classify` sentiment scores.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-text-valence)

</div>

## What you get

### `valence` (TextSpans)

- **Units:** From -1 to 1; `start`/`end` are character offsets into the text.
- **Time resolution:** One row per span of the scores given.

## Example

```python
import senselab as sl

result = sl.text.valence(scores)  # scores: values an earlier call returned
valence = result.outputs["valence"]
```

## Limits and accuracy

- Other labels, such as neutral, do not enter the number.
- Every span needs both labels; with an emotion model, name them in `positive` and `negative`.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: a subtraction, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Reduce each scored span of a text to one signed number: its positive less its negative score, in [-1, 1].

The output is a row per span, labeled `valence`. A span that does not hold both labels once is refused.

`senselab.text.valence(...)` runs the task once. `senselab.text.Valence(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "text.valence", "inputs": {"scores": "<object>"}, "params": {}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `scores` | `TextSpans` | Spans of a text with a score per label, positive and negative among them. Give the TextSpans object as its format schema gives it; a string is not read as a path. |

### Settings

Params of `text.valence`: the labels whose scores are the `positive` and the `negative` side.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `positive` | string | `"positive"` | The label whose score counts for. |
| `negative` | string | `"negative"` | The label whose score counts against. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[text.valence.json](text.valence.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
