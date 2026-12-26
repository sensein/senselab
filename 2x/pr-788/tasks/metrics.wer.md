# `metrics.wer`

Word error rate: substituted, deleted and inserted words over the reference's words.

Helps answer: [How well does a model do on my data?](../index.html#evaluating-models), [What was said, and when?](../index.html#what-was-said)

## What you get

### `metric` (Metric)

Word error rate: substituted, deleted and inserted words over the reference's words.

- **Units:** A fraction; 0 is perfect, and it can exceed 1.
- **Time resolution:** One number per comparison.




## What it is used for

Checking a speech recognition model on a hand-transcribed sample of your recordings.

## Limits

- The default normaliser is English; use `normalise="none"` for other languages.

## Choosing a backend

The execution profile picks the backend: by default the first listed that serves the model.

| Backend | Pick it when | Runs in | Devices | GPU memory | Commercial use |
|---|---|---|---|---|---|
| `numpy-wer` | The only backend: the standard computation, no model. | this Python | cpu | - | yes |

This task loads no model.

## Example

```python
import senselab as sl

result = sl.metrics.wer(reference, hypothesis)  # reference, hypothesis: values an earlier call returned
metric = result.outputs["metric"]
```

## API details

Score a hypothesis transcript against a reference: the word error rate, over the reference's words.

`senselab.metrics.wer(...)` runs the task once. `senselab.metrics.Wer(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "metrics.wer", "inputs": {"reference": "<object>", "hypothesis": "<object>"}, "params": {}, "model": null, "backend_params": {}}`.

Inputs:

| Port | Type | Given as |
|---|---|---|
| `reference` | `Transcript` | the Transcript object as its format schema gives it; a string is not read as a path |
| `hypothesis` | `Transcript` | the Transcript object as its format schema gives it; a string is not read as a path |

Params. Params of `metrics.wer`: `normalise` is `open_asr` (the leaderboard's English normaliser) or `none`.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `normalise` | `"open_asr"` or `"none"` | `"open_asr"` |  |

Backends in detail:

| Backend | Version | Code licence | Copyleft | Supports |
|---|---|---|---|---|
| `numpy-wer` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

Machine-readable: [metrics.wer.json](metrics.wer.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
