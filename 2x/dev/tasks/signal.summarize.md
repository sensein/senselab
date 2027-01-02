# `signal.summarize`

Statistics (mean, median, min, max, standard deviation, ...) of each measure, over all rows, per label, such as per speaker, or per value of a column, such as per person's track.

**Helps answer:** [How do I prepare, cut and combine recordings for analysis?](../questions/preparing-recordings/index.html), [How does the voice sound: pitch, loudness, voice quality, breathiness?](../questions/how-the-voice-sounds/index.html)

**Used for:** One number per recording or per speaker from frame-by-frame measures.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-signal-summarize)

</div>

## What you get

### `summary` (Intervals)

Statistics (mean, median, min, max, standard deviation, ...) of each measure, over all rows, per label, such as per speaker, or per value of a column, such as per person's track.

- **Units:** The measure's own unit; a `count` asked for is unitless.
- **Time resolution:** One row per group.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

### `counts` (Intervals)

How many readings of each measure were measured.

- **Units:** `count`.
- **Time resolution:** One row per group, the same rows as `summary`.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

## Example

```python
import senselab as sl

result = sl.signal.summarize(measures, stats=['mean', 'std'])  # measures: values an earlier call returned
summary = result.outputs["summary"]
```

## Limits and accuracy

- Missing readings are left out. `counts` says how many were measured; with 0, a statistic is NaN.
- With `over_column`, the rows without a value there are a group of their own, the last, labeled `missing`. It is not one person: leave it out with `signal.select_rows` on that column.
- It does not know what the rows are of. Boxes, places, and gaze of several tiles of a video call are of several cameras, and a mean over them says nothing: use `over="label"`, one row per tile.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: plain signal processing, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Statistics of each value column of intervals, over all rows or those of each label or of each value of a column.

`summary` has a row per group, from the group's first start to its last end, labeled by the group (0 with no key),
and a value column `<column>.<stat>` for each column, then each statistic in the order given, in the column's unit
and `1` for `count`. `counts` has the same rows and a column `<column>.count` for each column: the number of its
measured readings, in the unit `count`, whatever the statistics asked for. A missing reading (NaN) is left out of
every statistic and of the counts, and so is a reading of a `dB` or `dBFS` column at `FLOOR_DBFS`, which has no
power. A statistic of a group with none measured is NaN, in any column.

With `over_column` that column stands first in both outputs, with the value of each group and no statistics of it,
and the label is the value as text. The rows without a value are the last group, labeled `missing`, with NaN there.

`senselab.signal.summarize(...)` runs the task once. `senselab.signal.Summarize(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "signal.summarize", "inputs": {"measures": "<object>"}, "params": {"stats": ["mean", "std"]}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `measures` | `Intervals` | The rows to summarize, with their value columns. Give the Intervals object as its format schema gives it; a string is not read as a path. |

### Settings

Params of `signal.summarize`: the `stats` of each column, and what the rows are grouped by.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `stats` | array of Stat | required | `mean`, `median`, `min`, `max`, `std` (population), `iqr` (75th less 25th percentile, linear) and `count`, in the order given. |
| `over` | string or null | `null` | `label`: one row per distinct label, ascending; None: one row for all rows. |
| `over_column` | string or null | `null` | One row per distinct value of this column, ascending, such as the number of each person's track; rows without a value are one more group, the last. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 4 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[signal.summarize.json](signal.summarize.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 4.
