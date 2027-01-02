# `signal.regularize`

An irregularly timed recording interpolated onto a regular grid.

**Helps answer:** [How do I prepare, cut and combine recordings for analysis?](../questions/preparing-recordings/index.html)

**Used for:** Making phone or wearable sensor logs usable by the other `signal` tasks.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-signal-regularize)

</div>

## What you get

### `regular` (RegularSeries)

An irregularly timed recording interpolated onto a regular grid.

- **Units:** The series' own units, as the input.
- **Time resolution:** Sample by sample.
- **Stored as:** `timestamps_ns` (ns), `mtime_ns` (ns), `absolute_start_ns` (ns)

### `gaps` (Intervals)

Stretches with no samples, where the grid carries no information.

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the input's clock.
- **Time resolution:** Sample-exact edges.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

### `timemap` (TimeMap)

How the new grid's timeline maps to the original.

- **Units:** `offset_ns` and `uncertainty_ns` in integer nanoseconds; `drift_ppm` in parts per million.
- **Time resolution:** One map for the recording.
- **Stored as:** `offset_ns` (ns), `drift_ppm` (ppm), `uncertainty_ns` (ns)

## Example

```python
import senselab as sl

result = sl.signal.regularize(recording, rate=50.0, max_gap_s=0.5)  # recording: values an earlier call returned
regular = result.outputs["regular"]
```

## Limits and accuracy

- Interpolation across a gap carries no information; read `gaps`.
- With `group`, interpolation stays inside a run of one value of that channel; grid points between runs take the earlier run's edge value and are in `gaps`, whatever their length.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: plain signal processing, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

The one irregular group of a recording, linearly interpolated onto a grid at `rate` from its first timestamp.

Grid sample `k` is at the first timestamp plus `k / rate` (floored to ns) and the grid ends at the last timestamp.
`regular` is a recording of the channels' type (accelerometry or audio; others are refused) on a clock of its own,
whose zero is the first timestamp and whose absolute start is the recording's plus it; `timemap` maps that clock to
the recording's, so the result is placed in time.
A channel's NaN is a missing sample and is not read. A channel that has no sample at all is refused. A stretch
longer than `max_gap_s` between two samples of a channel, or between the grid's start or end and the channel's
first or last sample, is an interval of `gaps`, on the clock of `regular` (whose zero
is the first timestamp), labeled by the channel's index; the samples there are the line across the stretch, or
the edge sample's value, and carry no information, so a consumer reads `gaps`. Nothing is zero-filled.
With `group`, the samples are runs of one value of that channel, and interpolation stays inside a run: grid
points between runs take the earlier run's edge value and are a `gaps` interval for every channel, whatever
their length, so two values never mix.

`senselab.signal.regularize(...)` runs the task once. `senselab.signal.Regularize(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "signal.regularize", "inputs": {"recording": "<object>"}, "params": {"rate": 50.0, "max_gap_s": 0.5}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `recording` | `Recording` | The recording with one group of unevenly timed samples. Give the Recording object as its format schema gives it; a string is not read as a path. |

### Settings

Params of `signal.regularize`: the `rate` of the grid and the longest stretch with no sample that is no gap.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `rate` | number (exclusiveMinimum 0) | required | The sampling rate of the regular series, in Hz. |
| `max_gap_s` | number (minimum 0) | required | The longest stretch between two samples of a channel that is interpolated without being a gap, in seconds. |
| `group` | string or null | `null` | Name of a channel whose value divides the samples into runs of one value; interpolation never crosses a change in it, and grid points between runs take the earlier run's edge value and are recorded in `gaps`. None interpolates across the whole recording. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 2 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[signal.regularize.json](signal.regularize.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 2.
