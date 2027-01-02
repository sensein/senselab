# `metrics.cka`

Centered kernel alignment of the two sets: how alike their rows sit against each other, by a linear dot product or an RBF kernel whose squared width is `rbf_width` squared times the median squared distance between rows.

**Helps answer:** [How well does a model do on my data?](../questions/evaluating-models/index.html)

**Used for:** Comparing two ways of representing the same recordings, such as two embedding models.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-metrics-cka)

</div>

## What you get

### `metric` (Metric)

- **Units:** A fraction from 0 to 1; 1 is the same pattern of rows against each other.
- **Time resolution:** One number per comparison.

## Example

```python
import senselab as sl

result = sl.metrics.cka(first, second)  # first, second: values an earlier call returned
metric = result.outputs["metric"]
```

## Limits and accuracy

- A high value means the items are alike or apart in the same pattern, not that the rows themselves are alike: with `standardize` off, a rotation of one set leaves the value unchanged, and the sets need not agree on any single item.
- The RBF value depends on `rbf_width` and on the spread of the rows; report both. With `standardize` on, a rotation changes the value.
- A pair with an absent or missing member is left out and counted, `pairs_left_out`, and a dimension constant over the items carries no value. A set with no varying dimension, and fewer than three pairs, are refused. The result counts only the pairs scored.
- This is the plain, biased estimator, not the debiased one, so unrelated sets do not give 0: with 32 dimensions, two independent normal sets give about 0.77 at 10 items (5th to 95th percentile 0.69 to 0.84, over 2,000 draws) and about 0.14 at 200. Compare sets on the same number of items and dimensions.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy-cka` (stack `metric`) | The only backend: the standard computation, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Score two sets of embeddings of the same items: their centered kernel alignment, 0 to 1.

`senselab.metrics.cka(...)` runs the task once. `senselab.metrics.Cka(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `first` | `list[Embedded]` | A list of embeddings of the items, each one `Embedding` or many as `EmbeddingRows`, all of one space; the rows are read in order, an absent value being one row. Give a list of Embedding, EmbeddingRows or ReducedEmbeddings, at least one. |
| `second` | `list[Embedded]` | A list of embeddings of the same items, in the same order, with the same number of rows; a different space and number of dimensions than `first` are allowed. Give a list of Embedding, EmbeddingRows or ReducedEmbeddings, at least one. |

### Settings

Params of `metrics.cka`.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `kernel` | `"linear"` or `"rbf"` | `"linear"` | `linear`, a dot product between the rows, or `rbf`, a Gaussian kernel. With `standardize` off, a rotation of a set leaves either value unchanged. |
| `rbf_width` | number (exclusiveMinimum 0) | `1.0` | The RBF kernel's width as a multiple of the median distance between the rows of a set: its squared width is `rbf_width` squared times their median squared distance. Ignored for `linear`. |
| `standardize` | boolean | `false` | Center each dimension and scale it to unit variance first. Turn it on to weight every dimension alike; a rotation of a set then changes the value. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy-cka` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[metrics.cka.json](metrics.cka.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.

### What the record of a result counts

- The result's record, under `senselab:validation`, counts: `pairs_left_out`, pairs left out because a member is absent or missing.
