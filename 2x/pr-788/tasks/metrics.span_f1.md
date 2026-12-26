# `metrics.span_f1`

Exact-match F1 of found text spans against reference spans.

Helps answer: [How well does a model do on my data?](../index.html#evaluating-models), [What private information is present, and how is it removed?](../index.html#private-information)

## What you get

### `metric` (Metric)

Exact-match F1 of found text spans against reference spans.

- **Units:** A fraction; 1 is perfect.
- **Time resolution:** One number per comparison.




## What it is used for

Checking identifier detection against a hand-marked sample.

## Limits

- Only exact matches count; a span off by one character is a miss.

## Choosing a backend

The execution profile picks the backend: by default the first listed that serves the model.

| Backend | Pick it when | Runs in | Devices | GPU memory | Commercial use |
|---|---|---|---|---|---|
| `numpy-span-f1` | The only backend: the standard computation, no model. | this Python | cpu | - | yes |

This task loads no model.

## Example

```python
import senselab as sl

result = sl.metrics.span_f1(reference, hypothesis)  # reference, hypothesis: values an earlier call returned
metric = result.outputs["metric"]
```

## API details

Score hypothesis text spans against reference spans: exact-match micro F1.

`senselab.metrics.span_f1(...)` runs the task once. `senselab.metrics.SpanF1(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "metrics.span_f1", "inputs": {"reference": "<object>", "hypothesis": "<object>"}, "params": {}, "model": null, "backend_params": {}}`.

Inputs:

| Port | Type | Given as |
|---|---|---|
| `reference` | `TextSpans` | the TextSpans object as its format schema gives it; a string is not read as a path |
| `hypothesis` | `TextSpans` | the TextSpans object as its format schema gives it; a string is not read as a path |

Params. Base for a task's params.

No params.

Constraints between inputs or params:

- `{"kind": "inputs_agree", "ports": ["reference", "hypothesis"], "property": "text"}`

Backends in detail:

| Backend | Version | Code licence | Copyleft | Supports |
|---|---|---|---|---|
| `numpy-span-f1` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

Machine-readable: [metrics.span_f1.json](metrics.span_f1.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
