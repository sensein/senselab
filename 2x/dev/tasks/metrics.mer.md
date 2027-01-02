# `metrics.mer`

Match error rate: substituted, deleted and inserted words over the reference's and the inserted words.

**Helps answer:** [How well does a model do on my data?](../questions/evaluating-models/index.html), [What was said, and when?](../questions/what-was-said/index.html)

**Used for:** Checking a speech recognition model on a hand-transcribed sample of your recordings.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-metrics-mer)

</div>

## What you get

### `metric` (Metric)

- **Units:** A fraction from 0 to 1; 0 is perfect.
- **Time resolution:** One number per comparison.

## Example

```python
import senselab as sl

result = sl.metrics.mer(reference, hypothesis)  # reference, hypothesis: values an earlier call returned
metric = result.outputs["metric"]
```

## Limits and accuracy

- The default normalizer is English: a reference in another language is refused, and one that names no language is read as English, which the run says. Use `normalise="none"` for other languages.
- A reference without words is refused, whatever the hypothesis; `jiwer` gives 0 or 1 there.
- Words written together count as correct, as in `metrics.wer`: `a white paper` read as `a whitepaper` has no error. `jiwer`, which senselab 1.x used, counts two there: its word and match error rates are 0.67 and its word information lost is 0.83. With `normalise="none"`, without such words, and with spaces alone between words, the results are the same.
- In a language written without spaces a whole segment is one word: use `metrics.cer` there.
- Several alignments can have the same number of errors and another match error rate. The one counted is that of `jiwer`.
- Over several recordings, `senselab.evaluation.compare` gives one rate in which the errors of all are counted together, so a long recording weighs more than a short one.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy-mer` (stack `metric`) | The only backend: the standard computation, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Score a hypothesis transcript against a reference: the match error rate.

`senselab.metrics.mer(...)` runs the task once. `senselab.metrics.Mer(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "metrics.mer", "inputs": {"reference": "<object>", "hypothesis": "<object>"}, "params": {}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `reference` | `Transcript` | The transcript taken as true. Give the Transcript object as its format schema gives it; a string is not read as a path. |
| `hypothesis` | `Transcript` | The transcript to score. Give the Transcript object as its format schema gives it; a string is not read as a path. |

### Settings

Params of `metrics.mer`.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `normalise` | `"open_asr"` or `"none"` | `"open_asr"` | How both texts are made alike first: `open_asr` (the leaderboard's English normalizer) or `none`. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy-mer` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[metrics.mer.json](metrics.mer.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
