# `signal.pad`

The series with zeros added at one end, so that it lasts `length_s`.

**Helps answer:** [How do I prepare, cut and combine recordings for analysis?](../questions/preparing-recordings/index.html)

**Used for:** Bringing recordings to one length, for a model that takes a fixed length.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-signal-pad)

</div>

## What you get

### `padded` (RegularSeries)

The series with zeros added at one end, so that it lasts `length_s`.

- **Units:** The series' own units, as the input.
- **Time resolution:** Sample by sample.
- **Stored as:** `timestamps_ns` (ns), `mtime_ns` (ns), `absolute_start_ns` (ns)

### `added` (Intervals)

The stretch of added zeros, on the timeline of `padded`; empty when nothing was added.

- **Units:** `start_ns`/`end_ns`, integer nanoseconds from the start of `padded`.
- **Time resolution:** Sample-exact edges.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

## Example

```python
import senselab as sl

result = sl.signal.pad("path/to/series", length_s=10.0)
padded = result.outputs["padded"]
```

## Limits and accuracy

- Added zeros are silence that was not recorded: leave out `added` when measuring levels or pauses.
- With `side="left"` the recording starts later in the result, where `added` ends.
- A longer recording is not cut; use `signal.crop`.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: plain signal processing, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

A regularly sampled series with zeros added at one end to last `length_s`, and an `Intervals` of the zeros.

`added` is on the clock of `padded` and has one interval, or none when the series is at least `length_s` long and
so unchanged. With `side="right"` a recording's result keeps the input's clock, as every sample keeps its time.
With `left` the samples move, so the result is on a clock of its own, its zero the first added sample; the input
starts where `added` ends. The result has the input's class, channels and rate, in float32.

`senselab.signal.pad(...)` runs the task once. `senselab.signal.Pad(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "signal.pad", "inputs": {"series": "<path>"}, "params": {"length_s": 10.0}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `series` | `RegularSeries` | The sound or other evenly sampled series to make longer. Give a path to a local file, read when the call runs, or the Accelerometry, Audio or RegularRecording object. |

### Settings

Params of `signal.pad`: the length `length_s` to reach, and the `side` the zeros go on.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `length_s` | number (exclusiveMinimum 0) | required | The length to reach, in seconds, to the nearest sample. A series at least this long is unchanged. |
| `side` | `"right"` or `"left"` | `"right"` | The end the zeros go on: `right`, after the samples, or `left`, before them. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[signal.pad.json](signal.pad.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
