# `signal.concatenate`

The series one after another, on a new timeline from zero.

**Helps answer:** [How do I prepare, cut and combine recordings for analysis?](../questions/preparing-recordings/index.html)

**Used for:** Making one recording of several parts. To lead a time in `joined` back to its recording, take the interval of `extents` that holds it and subtract its start.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-signal-concatenate)

</div>

## What you get

### `joined` (RegularSeries)

The series one after another, on a new timeline from zero.

- **Units:** The series' own units, as the input.
- **Time resolution:** Sample by sample.
- **Stored as:** `timestamps_ns` (ns), `mtime_ns` (ns), `absolute_start_ns` (ns)

### `extents` (Intervals)

Where each input is in `joined`, one interval for each in the order given, labeled with its position from 0. In a pipeline over the records of each person (`over="person"`), the inputs are in the order of the record ids sorted as text, not in that of the dataset: `take1`, `take10`, `take2`. Name them `take01`, `take02`, `take10` to have them in the order of the takes. For each `group, _` of `results.groups["person"]`, `group.records[position]` is the record at a position of that person's list.

- **Units:** `start_ns`/`end_ns`, integer nanoseconds from the start of `joined`.
- **Time resolution:** Sample-exact edges.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

## Example

```python
import senselab as sl

result = sl.signal.concatenate(series)  # series: values an earlier call returned
joined = result.outputs["joined"]
```

## Limits and accuracy

- Time that passed between two recordings is not kept: the next one starts right after the last sample.
- All inputs have one sampling rate and the same channels; use `signal.resample` or `signal.channels` first.
- Sound can jump where two recordings meet, which can be heard as a click.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: plain signal processing, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Regularly sampled series joined in time in the order of the list, and an `Intervals` of where each one is.

Each series follows the last sample of the one before it, whatever time passed between them: no gap is kept or
filled. The result has the class of the first series, on a clock of its own whose zero is its first sample; its
absolute start is not known, as its parts may have been recorded at any time. `extents` is on that clock and has
one interval for each series, labeled with its position in the list from 0; that of a series without samples has
no length. A time in `joined` minus the start of the extent that holds it is the time from the first sample of
that series. A series at another sampling rate or with other channels than the first is refused. The samples are
float32.

`senselab.signal.concatenate(...)` runs the task once. `senselab.signal.Concatenate(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `series` | `list[RegularSeries]` | The sounds or other evenly sampled series to join, in the order they follow one another. Give a list of Accelerometry, Audio or RegularRecording, at least one. |

### Settings

Params of `signal.concatenate`: none; the order of `series` is the order of the join.

No params.

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[signal.concatenate.json](signal.concatenate.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
