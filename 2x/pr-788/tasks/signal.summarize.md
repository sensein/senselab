# `signal.summarize`

Statistics (mean, median, standard deviation, count, ...) of each measure, over all rows or per label, such as per speaker.

Helps answer: [How do I prepare, cut and combine recordings for analysis?](../index.html#preparing-recordings), [How does the voice sound: pitch, loudness, voice quality, breathiness?](../index.html#how-the-voice-sounds)

## What you get

### `summary` (Intervals)

Statistics (mean, median, standard deviation, count, ...) of each measure, over all rows or per label, such as per speaker.

- **Units:** The measure's own unit; counts are unitless.
- **Time resolution:** One row per group.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)



## What it is used for

One number per recording or per speaker from frame-by-frame measures.

## Limits

- Missing readings are left out, so check `count`.

## Choosing a backend

The execution profile picks the backend: by default the first listed that serves the model.

| Backend | Pick it when | Runs in | Devices | GPU memory | Commercial use |
|---|---|---|---|---|---|
| `numpy` | The only backend: plain signal processing, no model. | this Python | cpu | - | yes |

This task loads no model.

## Example

```python
import senselab as sl

result = sl.signal.summarize(measures, stats=['mean', 'std'])  # measures: values an earlier call returned
summary = result.outputs["summary"]
```

## API details

Statistics of each value column of intervals, over all rows or the rows of each label.

The result is one `Intervals` with a row per group, from the group's first start to its last end, labelled by the
group (0 with no key), and a value column `<column>.<stat>` for each column, then each statistic in the order given,
in the column's unit and `1` for `count`. A missing reading (NaN) is left out of every statistic and of `count`,
and so is a reading of a `dB` or `dBFS` column at `FLOOR_DBFS`, which has no power. A group with none measured
reads `FLOOR_DBFS` for `mean` and `median` and 0 for the rest in such a column, and NaN in any other.

`senselab.signal.summarize(...)` runs the task once. `senselab.signal.Summarize(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "signal.summarize", "inputs": {"measures": "<object>"}, "params": {"stats": ["mean", "std"]}, "model": null, "backend_params": {}}`.

Inputs:

| Port | Type | Given as |
|---|---|---|
| `measures` | `Intervals` | the Intervals object as its format schema gives it; a string is not read as a path |

Params. Params of `signal.summarize`: the `stats` of each column and the key `over` which rows are grouped.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `stats` | array of Stat | required | `mean`, `median`, `std` (population), `iqr` (75th less 25th percentile, linear) and `count`, in the order given. |
| `over` | string or null | `null` | `label`: one row per distinct label, ascending; None: one row for all rows. |

Backends in detail:

| Backend | Version | Code licence | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

Machine-readable: [signal.summarize.json](signal.summarize.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
