# `signal.reduce`

Each embedding in fewer dimensions, by principal components, in the order given: `source` is the place of its value in the list, from 0, and `row` its row in that value, always 0 for an `Embedding`. `explained_variance_ratio` holds, one per component, the share of the variance of all dimensions of the vectors that were reduced that the component explains. `space` names the fit, from the input space and the digest of the fit.

**Helps answer:** [Who is speaking, and when?](../questions/who-is-speaking-and-when/index.html)

**Used for:** Seeing the structure of many embeddings at a glance, or putting them in fewer dimensions for a plot.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-signal-reduce)

</div>

## What you get

### `reduced` (ReducedEmbeddings)

- **Units:** `vectors` are unitless scores along the components; `explained_variance_ratio` is a share from 0 to 1.
- **Time resolution:** One row for each row of each value that was present, in order. A row without an embedding stays as a NaN row, with its cause in `missing`; an absent value is named in `absent_source` with its `absent_cause`.

## Example

```python
import numpy
import senselab as sl
from senselab_core.kernel.results import EmbeddingRows

# Made-up embeddings of one space: six vectors on two axes, mean zero.
rows = EmbeddingRows(
    vectors=numpy.array([[3, 0, 0], [1, 0, 0], [-1, 0, 0], [-3, 0, 0], [0, 2, 0], [0, -2, 0]], dtype=numpy.float32),
    missing=(None,) * 6,
    space="mine",
)
reduced = sl.signal.reduce([rows], n_components=2).outputs["reduced"]
print(reduced)  # the rows, how many components, and how much of the variance they hold
print(reduced.explained_variance_ratio)  # the share of the total variance of each component
```

## Limits and accuracy

- The vectors are centred on their mean: PCA is about the variance around it.
- `scale` is off, so a dimension with a larger spread takes more of the result; set it to scale each dimension to equal variance first.
- The sign of each component is fixed so its first largest loading is positive, so the same input gives the same result on every computer.
- When two components explain the same share, any turn of those two axes fits equally well, so their individual scores can differ between runs or computers, though the shares and the space they span do not.
- `n_components` is at most the number of directions the centred vectors vary in, up to float32 rounding: no more than one less than the number of vectors, or than the number of dimensions. More is refused, with the number that is possible.
- A row without an embedding stays in place as a NaN row and does not take part in the fit. An empty list, or present values with no row that has a vector, is refused. With every value absent, the result is an absence.
- A dimension that is constant up to rounding holds no variance, so it adds no direction. With `scale` it is refused, because it has no spread to scale. Vectors that are all the same have no variance to explain and are refused.
- Vectors of different models or of different lengths are refused: all of one space and one size.
- The fit cannot be applied to new vectors: reduce everything you compare in one call. Vectors from another fit have another `space`.
- Reduced vectors can still identify a person: treat them as embeddings, which are identifying data.
- Only PCA is here. t-SNE and UMAP are not here.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: principal components in numpy, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Reduce `embeddings` of one space together to fewer dimensions, by principal components.

Each value is one `Embedding` or many as `EmbeddingRows`; `source` and `row` of the result say which value
and which of its rows each row was, in the order given, and a row without an embedding stays as a NaN row
with its cause in `missing`. An `Absent` value is named in `absent_source` with its cause, and the others are
reduced; with every value absent the result is the first's absence. The vectors that were reduced are centred
on their mean, and scaled to equal variance only when `scale` is set. The sign of each component is fixed so
its first largest loading is positive. `space` names the fit, so vectors reduced apart have another space.

`senselab.signal.reduce(...)` runs the task once. `senselab.signal.Reduce(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `embeddings` | `list[Embedded]` | The embeddings to reduce together, all of one model: one per recording, or many rows from one recording. Give one group at a time: the components are of the group given, and vectors reduced apart are not comparable. Give a list of Embedding, EmbeddingRows or ReducedEmbeddings, at least one. |

### Settings

Params of `signal.reduce`: the `method`, how many `n_components` to keep, and whether to scale.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `method` | string | `"pca"` | The dimensionality reduction method. Only `pca` is here. |
| `n_components` | integer (minimum 1) | `2` | How many components to keep, at most as many as the directions the vectors vary in: no more than one less than the number of vectors, or than the number of dimensions. |
| `scale` | boolean | `false` | Scale each dimension to equal variance before reducing. Off by default. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[signal.reduce.json](signal.reduce.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
