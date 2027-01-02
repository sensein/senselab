# `metrics.cca`

The mean of the squared canonical correlations of the two sets, over the smaller of the two ranks after centering (the number of canonical correlations): the share of the linear structure one set shares with the other.

**Helps answer:** [How well does a model do on my data?](../questions/evaluating-models/index.html)

**Used for:** Comparing two ways of representing the same recordings, such as two embedding models.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-metrics-cca)

</div>

## What you get

### `metric` (Metric)

- **Units:** A fraction from 0 to 1; 1 is the same linear structure.
- **Time resolution:** One number per comparison.

## Example

```python
import senselab as sl

result = sl.metrics.cca(first, second)  # first, second: values an earlier call returned
metric = result.outputs["metric"]
```

## Limits and accuracy

- A high value means the sets span alike places, not that the same recording has alike rows: an invertible linear mixing of one set leaves the value unchanged, and the sets need not agree on any single item.
- With `n` items, centered data span at most `n - 1` dimensions. If either set varies in all `n - 1`, every correlation is 1 by construction, so the task refuses it: give more items. If the two ranks sum to more than `n - 1`, at least the excess over `n - 1` correlations are 1 by construction; the result carries a note, `correlations_that_are_1_by_construction`, counting them, and the value is lifted by them.
- Unrelated sets do not give 0: they give about the larger of the two ranks divided by `n - 1`, such as 0.48 for 400 items of 192 dimensions.
- A pair with an absent or missing member is left out and counted, `pairs_left_out`. A dimension constant over the items, or a sum of others, up to float32 rounding, adds no correlation. A set with no varying dimension is refused. The result counts only the pairs scored.
- The value grows with the ranks fitted, so compare sets with the same number of items and the same ranks.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy-cca` (stack `metric`) | The only backend: the standard computation, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Score two sets of embeddings of the same items: the mean of their squared canonical correlations, 0 to 1.

When the two ranks after centering sum to more than one less than the number of items, at least that many
correlations are 1 by construction. The result carries a note counting them,
`correlations_that_are_1_by_construction`; there is no note when none is forced.

`senselab.metrics.cca(...)` runs the task once. `senselab.metrics.Cca(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `first` | `list[Embedded]` | A list of embeddings of the items, each one `Embedding` or many as `EmbeddingRows`, all of one space; the rows are read in order, an absent value being one row. Give a list of Embedding, EmbeddingRows or ReducedEmbeddings, at least one. |
| `second` | `list[Embedded]` | A list of embeddings of the same items, in the same order, with the same number of rows; a different space and number of dimensions than `first` are allowed. Give a list of Embedding, EmbeddingRows or ReducedEmbeddings, at least one. |

### Settings

Params of `metrics.cca`.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `standardize` | boolean | `true` | Center each dimension and scale it to unit variance first. Turn it off to center only: the value is unchanged, up to rounding. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy-cca` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[metrics.cca.json](metrics.cca.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.

### What the record of a result counts

- The result's record, under `senselab:validation`, counts: `correlations_that_are_1_by_construction`, canonical correlations that are 1 by construction, because the two ranks sum to more than one less than the number of items; `pairs_left_out`, pairs left out because a member is absent or missing.
