# `signal.impute`

The series with short gaps filled.

Helps answer: [How do I prepare, cut and combine recordings for analysis?](../index.html#preparing-recordings)

## What you get

### `imputed` (RegularSeries)

The series with short gaps filled.

- **Units:** The series' own units, as the input.
- **Time resolution:** Sample by sample.
- **Stored as:** `timestamps_ns` (ns), `mtime_ns` (ns), `absolute_start_ns` (ns)



### `filled` (Intervals)

The gaps that were filled.

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the input's clock.
- **Time resolution:** Sample-exact edges.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)



## What it is used for

Filling short dropouts in sensor data before filtering or windowing.

## Limits

- Only gaps up to `max_gap_s` are filled; longer ones stay missing.

## Choosing a backend

The execution profile picks the backend: by default the first listed that serves the model.

| Backend | Pick it when | Runs in | Devices | GPU memory | Commercial use |
|---|---|---|---|---|---|
| `numpy` | The only backend: plain signal processing, no model. | this Python | cpu | - | yes |

This task loads no model.

## Example

```python
import senselab as sl

result = sl.signal.impute("path/to/series", gaps, method='linear', max_gap_s=0.5)  # gaps: values an earlier call returned
imputed = result.outputs["imputed"]
```

## API details

A series with its samples inside `gaps` filled, and an `Intervals` of the gaps that were.

A gap holds the samples at or after its start and before its end; gaps of one channel that touch or overlap are
one gap. A gap of at most `max_gap_s` is filled by `method`, which needs the sample before it (`hold`) or both
neighbours (`linear`): a gap at the start or end of the series, or one a method cannot read, and a longer gap,
are left as they are and are not in `filled`. `filled` has one interval per gap filled, on the series' clock,
labelled by its channel, whose extent is the gap's samples. The gaps are on the series' clock, and the result is
of the series' class.

`senselab.signal.impute(...)` runs the task once. `senselab.signal.Impute(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "signal.impute", "inputs": {"series": "<path>", "gaps": "<object>"}, "params": {"method": "linear", "max_gap_s": 0.5}, "model": null, "backend_params": {}}`.

Inputs:

| Port | Type | Given as |
|---|---|---|
| `series` | `RegularSeries` | a path to a local file, read when the call runs, or the RegularSeries object |
| `gaps` | `Intervals` | the Intervals object as its format schema gives it; a string is not read as a path |

Params. Params of `signal.impute`: the `method`, the longest gap filled, and whether a gap's label names its channel.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `method` | `"linear"` or `"hold"` | required | `linear` joins the samples either side of a gap by a line; `hold` repeats the one before it. |
| `max_gap_s` | number (minimum 0) | required | The longest gap filled, in seconds; a gap of at most this is filled, a longer one is left. |
| `by_channel` | boolean | `false` | A gap's label is the index of the channel it is in (as `signal.qc` labels them); otherwise a gap is in every channel. |

Constraints between inputs or params:

- `{"kind": "inputs_agree", "ports": ["series", "gaps"], "property": "clock_id"}`

Backends in detail:

| Backend | Version | Code licence | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

Machine-readable: [signal.impute.json](signal.impute.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
