# `signal.changes`

Where a value column differs from the row before, labeled by the column, with the values `before` and `after`.

**Helps answer:** [How do I prepare, cut and combine recordings for analysis?](../questions/preparing-recordings/index.html), [What is in the video, and when do events happen?](../questions/events-in-video/index.html)

**Used for:** Finding when a measure changes, such as the layout of a recorded call from frame to frame.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-signal-changes)

</div>

## What you get

### `changes` (Intervals)

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the input's clock; `before` and `after` in the column's unit.
- **Time resolution:** From the start of the last row with the old value to the start of the first with the new one.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

## Example

```python
import senselab as sl

result = sl.signal.changes(measures)  # measures: values an earlier call returned
changes = result.outputs["changes"]
```

## Limits and accuracy

- Rows must be in order of their starts, and the columns compared in one unit.
- One thing at a time: rows that start together with different values, such as those of several tiles or faces, are refused. Keep those of one with `signal.select_rows`.
- A missing reading is passed over.
- Any difference counts, so use it on flags and counts rather than on continuous measures.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: plain signal processing, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Find where a value column of intervals changes from one row to the next.

`changes` has a row per change, from the start of the last row with the old value to the start of the first with
the new one, labeled by the column, with the values `before` and `after`; rows are in time order, then in the
order of the columns. Values are compared with exact `!=`, so any difference, floating-point jitter included, is a
change. A missing reading (NaN) is no value: the reading before it is compared with the one after.
The rows of `measures` must be in order of their starts. Rows that start together and have different values, such as
those of several faces, or of the tiles of a video call, are refused: `signal.select_rows` keeps those of one.

`senselab.signal.changes(...)` runs the task once. `senselab.signal.Changes(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "signal.changes", "inputs": {"measures": "<object>"}, "params": {}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `measures` | `Intervals` | The rows to compare, in order of their starts, with the value columns to follow, in one unit. Give the Intervals object as its format schema gives it; a string is not read as a path. |

### Settings

Params of `signal.changes`: the `columns` compared.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `columns` | array of string or null | `null` | The value columns compared, each once; None: every column. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 2 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[signal.changes.json](signal.changes.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 2.
