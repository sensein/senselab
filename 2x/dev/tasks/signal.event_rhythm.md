# `signal.event_rhythm`

The interval between the starts of two events in time order.

**Helps answer:** [How do I prepare, cut and combine recordings for analysis?](../questions/preparing-recordings/index.html)

**Used for:** How often events occur and how steady their spacing is, such as coughs, syllables or breaths.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-signal-event-rhythm)

</div>

## What you get

### `intervals` (Intervals)

The interval between the starts of two events in time order.

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the input's clock; `interval_s` in `s` and `near_median` as 1 or 0.
- **Time resolution:** One row per interval.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

### `summary` (Intervals)

How many events, their rate per minute, and the median, IQR and near-median share of the intervals between their starts.

- **Units:** `count`, `rate_per_min` in `1/min`, times in `s` and a share.
- **Time resolution:** One row.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

## Example

```python
import senselab as sl

result = sl.signal.event_rhythm(spans, tolerance_s=0.1)  # spans: values an earlier call returned
intervals = result.outputs["intervals"]
```

## Limits and accuracy

- The rate is over `observed_s`, the length of the stretch looked at; without it the rate is missing, never over the time between the first and the last event.
- With fewer than two events there is no interval: the median, IQR and near-median share are missing, not 0.
- `tolerance_s` has no default; state how far from the median counts as near.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: plain signal processing, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

The intervals between the starts of events, and how steady they are.

`spans` are events as spans: the start of each is an event time, and the length of a span is not used. `intervals`
has one row per interval between the starts of two events in time order, from the first start to the next,
labeled by the first event, with `interval_s` in seconds and `near_median` (1 when the interval is within
`tolerance_s` of the median interval, else 0). `summary` has one row, over the spans, with `count` (the events),
`rate_per_min` (the count times 60 over `observed_s`, NaN when `observed_s` is not given), `interval_median_s`,
`interval_iqr_s` (the 75th less the 25th percentile, linear) and `near_median_share` (the share of intervals
within `tolerance_s` of the median). With fewer than two events there is no interval: `intervals` is empty and
the median, IQR and near share are NaN, not 0.

`senselab.signal.event_rhythm(...)` runs the task once. `senselab.signal.EventRhythm(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "signal.event_rhythm", "inputs": {"spans": "<object>"}, "params": {"tolerance_s": 0.1}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `spans` | `Intervals` | The events as spans, such as coughs or syllables: the start of each is an event time. Give the Intervals object as its format schema gives it; a string is not read as a path. |

### Settings

Params of `signal.event_rhythm`: how near the median an interval may be, and the time looked at.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `tolerance_s` | number (minimum 0) | required | How far from the median interval an interval may be and still count as near it, in seconds. |
| `observed_s` | number (exclusiveMinimum 0) or null | `null` | The length, in seconds, of the stretch that was looked at for events. None: the rate is missing, never over the time between the first and the last event. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[signal.event_rhythm.json](signal.event_rhythm.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
