# `signal.select_rows`

The rows that fulfill the rule, whole and in their order, with all their columns.

**Helps answer:** [How do I prepare, cut and combine recordings for analysis?](../questions/preparing-recordings/index.html), [Who is speaking, and when?](../questions/who-is-speaking-and-when/index.html)

**Used for:** Keeping the rows of one speaker, of one person's track, or with a value over a limit, for the next tool. The rule stands in your pipeline, where a reader sees it, and it is yours: no limit is built in or recommended.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-signal-select-rows)

</div>

## What you get

### `rows` (Intervals)

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the input's clock.
- **Time resolution:** Sample-exact edges.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

## Example

```python
import senselab as sl

one = sl.Pipeline("loud_sounds")
audio = one.input("audio", "Audio")  # one channel
level = one.add(sl.signal.Envelope(method="rms", smooth_s=0.05, units="dbfs"), series=audio)
sounds = one.add(
    sl.signal.Activity(on_level=20.0, relative=True, floor_percentile=10.0, min_gap_s=0.3), series=level.out.envelope
)

# The rule: sounds whose highest level is 40 dB or more above the floor. The number is made up; it is yours to choose.
loud = one.add(sl.signal.SelectRows(column="peak", op=">=", value=40.0, unit="dB"), rows=sounds.out.spans)
one.output(sounds=sounds.out.spans, loud=loud.out.rows)

batch = sl.Pipeline("loud_sounds_of_recordings")
each = batch.add(one, audio=batch.map(batch.input("audio", "list[Audio]")))
batch.output(sounds=each.out.sounds, loud=each.out.loud)
results = sl.run(batch, sl.Dataset.from_records([{"id": "rec", "inputs": {"audio": "rec.wav"}}]))
print(results.outputs("sounds")["rec"])  # `value_names` and `value_units` are the columns to choose from
print(results.outputs("loud")["rec"])

# By label: the turns of one speaker, as the default model names them.
turns = sl.audio.diarize("rec.wav").outputs["turns"]
mine = sl.signal.select_rows(turns, labels=["speaker_0"]).outputs["rows"]

# By a number that names a thing, such as a person's track, in rows that have such a column. Its unit is "1".
second = sl.signal.SelectRows(column="track", op="==", value=2, unit="1")
```

## Limits and accuracy

- The columns and their units are in `value_names` and `value_units` of the rows; the page of the tool that made them says what they mean. `unit` has to be the column's own: `1` for a number without one.
- A row without a value in the column (NaN, or the lowest level in dB) is left out; `if_missing=True` keeps it. The result does not say how many were left out: compare the numbers of rows.
- When no row fulfills the rule the result is empty and is no error. A label that no row has gives the same, so look at a misspelled label first.
- One rule at a time: for two that must both hold, select twice. `==` is exact, so use it for numbers of things, not for measurements.
- Embeddings are paired with their rows by position. Select both with `signal.select_embeddings`.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: plain signal processing, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

The rows that fulfill one rule, whole and in their order: `labels`, or a comparison of a `column` with a `value`.

A row without a value in the column, a NaN or the lowest level in a `dB` or `dBFS` column, is left out, or kept with
`if_missing`. When no row is left, `rows` is empty and keeps its columns. A column that is not there, or is in
another unit than `unit`, is refused.

`senselab.signal.select_rows(...)` runs the task once. `senselab.signal.SelectRows(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "signal.select_rows", "inputs": {"rows": "<object>"}, "params": {"labels": ["P0"]}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `rows` | `Intervals` | The rows to choose from, with their labels and value columns. Give the Intervals object as its format schema gives it; a string is not read as a path. |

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

[signal.select_rows.json](signal.select_rows.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
