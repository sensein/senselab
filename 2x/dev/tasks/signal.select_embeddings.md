# `signal.select_embeddings`

The rows that fulfill the rule, whole and in their order, with all their columns.

**Helps answer:** [Who is speaking, and when?](../questions/who-is-speaking-and-when/index.html)

**Used for:** Leaving out small or doubtful faces, or keeping one person's, before their embeddings are grouped or compared. The rule is the one of `signal.select_rows`; it is yours, and no limit is built in or recommended.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-signal-select-embeddings)

</div>

## What you get

### `rows` (Intervals)

The rows that fulfill the rule, whole and in their order, with all their columns.

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the input's clock.
- **Time resolution:** Sample-exact edges.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

### `embeddings` (EmbeddingRows)

The embeddings of those rows, in the same order, with the reason where one is missing.

- **Units:** None; those of the embeddings given.
- **Time resolution:** One row per row of `rows`.

## Example

```python
import senselab as sl

tiles = sl.video.tiles("call.mp4").outputs["tiles"]
found = sl.video.face_embeddings("call.mp4", tiles).outputs

# The rule: faces of 80 pixels and more. The number is an example: choose it by looking at faces you know.
large = sl.signal.select_embeddings(
    found["faces"], found["embeddings"], column="face_height_px", op=">=", value=80.0, unit="px"
).outputs
print(len(large["rows"].start_ns), "of", len(found["faces"].start_ns), "faces are left")

# `row` of the result counts the rows of `large`. No `band` is known for this model: the numbers are made up.
groups = sl.signal.group_embeddings([large["embeddings"]], band=(0.4, 0.6)).outputs["groups"]
for row, person in zip(groups.row, groups.label, strict=True):
    print(large["rows"].start_ns[row] / 1e9, "s:", person or "not clear")
```

## Limits and accuracy

- Rows and embeddings are paired by position alone: give the two outputs of one tool, unchanged. Another number of embeddings than rows is refused, but as many in another order are not noticed.
- A row without a value in the column is left out; `if_missing=True` keeps it. That is about the column, not the embedding: a row whose embedding is missing stays, with the reason.
- When no row fulfills the rule both outputs are empty, and `signal.group_embeddings` refuses them.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: plain signal processing, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

The rows that fulfill one rule, as `signal.select_rows` finds them, and their embeddings.

`embeddings` has a row for each of `rows`, in the same order, as `video.face_embeddings` gives them. They are paired
by the number of their row alone, so rows and embeddings selected apart would no longer belong together. Another
number of embeddings than rows is refused.

`senselab.signal.select_embeddings(...)` runs the task once. `senselab.signal.SelectEmbeddings(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "signal.select_embeddings", "inputs": {"rows": "<object>", "embeddings": "<object>"}, "params": {"labels": ["P0"]}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `rows` | `Intervals` | The rows to choose from, with their labels and value columns. Give the Intervals object as its format schema gives it; a string is not read as a path. |
| `embeddings` | `EmbeddingRows` | One embedding per row, in the same order, as `video.face_embeddings` gives them. Give the EmbeddingRows object as its format schema gives it; a string is not read as a path. |

### Settings

Params of `signal.select_rows` and `signal.select_embeddings`: `labels`, or a `column` compared with a `value`.

A comparison is whole: `column`, `op`, `value`, and `unit`. `if_missing` belongs to it.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `labels` | array of string or null | `null` | Keep the rows with one of these labels; a label that is a number is given as its digits. |
| `column` | string or null | `null` | Keep the rows whose value in this column fulfills the comparison. |
| `op` | `">"` or `">="` or `"<"` or `"<="` or `"=="` or null | `null` | The comparison of the row's value with `value`, exact, with no tolerance. |
| `value` | number or null | `null` | The number the row's value is compared with. |
| `unit` | string or null | `null` | The unit of `value`, which must be the column's own. |
| `if_missing` | boolean | `false` | Whether a row without a value in the column is kept. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[signal.select_embeddings.json](signal.select_embeddings.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
