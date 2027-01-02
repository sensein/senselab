# `metrics.span_f1`

Exact-match F1, precision or recall of found text spans against reference spans, over all labels or one.

**Helps answer:** [How well does a model do on my data?](../questions/evaluating-models/index.html), [What private information is present, and how is it removed?](../questions/private-information/index.html)

**Used for:** Checking identifier detection against a hand-marked sample.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-metrics-span-f1)

</div>

## What you get

### `metric` (Metric)

- **Units:** A fraction; 1 is perfect.
- **Time resolution:** One number per comparison.

## Example

```python
import senselab as sl

result = sl.metrics.span_f1(reference, hypothesis)  # reference, hypothesis: values an earlier call returned
metric = result.outputs["metric"]
```

## Limits and accuracy

- Only exact matches count; a span off by one character is a miss.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy-span-f1` (stack `metric`) | The only backend: the standard computation, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Score hypothesis text spans against reference spans: exact-match micro F1, precision or recall.

`senselab.metrics.span_f1(...)` runs the task once. `senselab.metrics.SpanF1(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "metrics.span_f1", "inputs": {"reference": "<object>", "hypothesis": "<object>"}, "params": {}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `reference` | `TextSpans` | The labeled text spans taken as true. Give the TextSpans object as its format schema gives it; a string is not read as a path. |
| `hypothesis` | `TextSpans` | The labeled text spans to score, of the same text. Give the TextSpans object as its format schema gives it; a string is not read as a path. |

### Settings

Params of `metrics.span_f1`: the `measure` and one `label`.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `measure` | `"f1"` or `"precision"` or `"recall"` | `"f1"` | What to score. |
| `label` | string or null | `null` | The one label to score; none pools every label. |

Constraints between inputs or settings:

- `{"kind": "inputs_agree", "ports": ["reference", "hypothesis"], "property": "text"}`

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy-span-f1` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[metrics.span_f1.json](metrics.span_f1.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
