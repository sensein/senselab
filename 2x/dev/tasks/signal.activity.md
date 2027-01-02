# `signal.activity`

Where a level track (such as an envelope in dB) is above a threshold, with hysteresis, with its highest value in each span (`peak`) and the seconds the span takes to it (`rise_s`).

**Helps answer:** [How is the speech produced: rate, pauses, articulation?](../questions/speech-rate-and-pauses/index.html), [How good is the recording?](../questions/recording-quality/index.html)

**Used for:** Sound and pause detection from loudness, without a model: number and length of pauses.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-signal-activity)

</div>

## What you get

### `spans` (Intervals)

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the input's clock.
- **Time resolution:** Sample-exact edges.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

## Example

```python
import senselab as sl

result = sl.signal.activity("path/to/series", on_level=12.0)
spans = result.outputs["spans"]
```

## Limits and accuracy

- The sound itself is refused: give its level, from `signal.envelope`.
- Any loud noise counts as activity; it does not tell speech from other sound.
- `rise_s` ends where a track in dB is first within 1 dB of its highest value, as the highest value itself can be anywhere on a steady sound; with other units it ends at the highest value. It is missing (NaN) for a span that begins with the recording.
- `rise_s` starts where the span does. A lower `off_level`, or an earlier sound joined by `min_gap_s`, makes it longer. It is no finer than one step of the track, and the `smooth_s` of a level blurs it.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: plain signal processing, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

The spans where a one-channel regularly sampled track is up, with hysteresis.

A span is a maximal run of samples at or above `off_level` that holds one at or above `on_level`; spans apart by at
most `min_gap_s` merge, and spans shorter than `min_duration_s` are dropped. With `relative` the levels are offsets
above the `floor_percentile` of the track, or of `floor` when it is given: a track in the same units, such as the
level of the whole recording for a part of it, or a group of channels for each of them, whose channels give one
floor together. A `floor` without `relative` is refused. Times are integer nanoseconds from the series' first
sample, a span ending at the first sample after its run. The result is one `Intervals` with two value columns:
`peak`, the track's largest value in the span (dB above the floor for a `dBFS` track read `relative`), and `rise_s`,
the seconds from the span's start to its first sample within `RISE_BELOW_PEAK_DB` of the peak on a `dB` or `dBFS`
track, and at the peak on any other. It is NaN for a span that begins with the track, whose start is not known. A
`dB` or `dBFS` sample at `FLOOR_DBFS` is unmeasured: it is outside every span and out of the floor, and a floor from
a track with none measurable is refused. A track of several channels is refused; take their mean with
`signal.channels` first. The sound itself (`Audio`) is refused: `signal.envelope` gives its level.

`senselab.signal.activity(...)` runs the task once. `senselab.signal.Activity(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "signal.activity", "inputs": {"series": "<path>"}, "params": {"on_level": 12.0}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `series` | `RegularSeries` | The track to search, one channel, such as a level. Give a path to a local file, read when the call runs, or the Accelerometry, Audio or RegularRecording object. |
| `floor` | `RegularSeries` | May be left out. Without it, the floor is that of the track itself. The track whose `floor_percentile` is the floor, in the same units, for levels that are `relative`: the level of the whole recording for one part of it, or a group of channels for each of them. Give a path to a local file, read when the call runs, or the Accelerometry, Audio or RegularRecording object. |

### Settings

Params of `signal.activity`: the `on_level` and `off_level` of the hysteresis and the rules for short spans.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `on_level` | number | required | A span opens at a sample at or above this level, in the track's units. |
| `off_level` | number or null | `null` | A span holds while the track stays at or above this level; None is `on_level`. |
| `relative` | boolean | `false` | Both levels are offsets above the floor (`floor_percentile`) and the span's `peak` is above it. |
| `floor_percentile` | number (minimum 0, maximum 100) or null | `null` | The percentile of the track, or of the input `floor`, that is the floor; required with `relative`, refused without. |
| `min_duration_s` | number (minimum 0) | `0.0` | Spans shorter than this are dropped, after merging. |
| `min_gap_s` | number (minimum 0) | `0.0` | Spans apart by at most this merge into one; the rule of `signal.spans` `merge_gaps`. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 5 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[signal.activity.json](signal.activity.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 5.
