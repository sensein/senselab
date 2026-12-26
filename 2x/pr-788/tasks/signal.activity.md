# `signal.activity`

Where a level track (such as an envelope in dB) is above a threshold, with hysteresis, and its peak in each span.

Helps answer: [How is the speech produced: rate, pauses, articulation?](../index.html#speech-rate-and-pauses), [How good is the recording?](../index.html#recording-quality)

## What you get

### `spans` (Intervals)

Where a level track (such as an envelope in dB) is above a threshold, with hysteresis, and its peak in each span.

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the input's clock.
- **Time resolution:** Sample-exact edges.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)



## What it is used for

Sound and pause detection from loudness, without a model: number and length of pauses.

## Limits

- Any loud noise counts as activity; it does not tell speech from other sound.

## Choosing a backend

The execution profile picks the backend: by default the first listed that serves the model.

| Backend | Pick it when | Runs in | Devices | GPU memory | Commercial use |
|---|---|---|---|---|---|
| `numpy` | The only backend: plain signal processing, no model. | this Python | cpu | - | yes |

This task loads no model.

## Example

```python
import senselab as sl

result = sl.signal.activity("path/to/series", on_level=12.0)
spans = result.outputs["spans"]
```

## API details

The spans where a one-channel regularly sampled track is up, with hysteresis.

A span is a maximal run of samples at or above `off_level` that holds one at or above `on_level`; spans apart by at
most `min_gap_s` merge, and spans shorter than `min_duration_s` are dropped. With `relative` the levels are
offsets above the track's `floor_percentile`. Times are integer nanoseconds from the series' first sample, a span
ending at the first sample after its run. The result is one `Intervals` with a value column `peak`, the track's
largest value in the span (dB above the floor for a `dBFS` track read `relative`). A `dBFS` sample at
`FLOOR_DBFS` is unmeasured: it is outside every span and out of the floor, and a track with none measurable is
refused. A track of several channels is refused; take their mean with `signal.channels` first.

`senselab.signal.activity(...)` runs the task once. `senselab.signal.Activity(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "signal.activity", "inputs": {"series": "<path>"}, "params": {"on_level": 12.0}, "model": null, "backend_params": {}}`.

Inputs:

| Port | Type | Given as |
|---|---|---|
| `series` | `RegularSeries` | a path to a local file, read when the call runs, or the RegularSeries object |

Params. Params of `signal.activity`: the `on_level` and `off_level` of the hysteresis and the rules for short spans.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `on_level` | number | required | A span opens at a sample at or above this level, in the track's units. |
| `off_level` | number or null | `null` | A span holds while the track stays at or above this level; None is `on_level`. |
| `relative` | boolean | `false` | Both levels are offsets above the track's floor (`floor_percentile`) and the span's `peak` is above it. |
| `floor_percentile` | number (minimum 0, maximum 100) or null | `null` | The percentile of the track that is its floor; required with `relative`, refused without. |
| `min_duration_s` | number (minimum 0) | `0.0` | Spans shorter than this are dropped, after merging. |
| `min_gap_s` | number (minimum 0) | `0.0` | Spans apart by at most this merge into one; the rule of `signal.spans` `merge_gaps`. |

Backends in detail:

| Backend | Version | Code licence | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

Machine-readable: [signal.activity.json](signal.activity.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
