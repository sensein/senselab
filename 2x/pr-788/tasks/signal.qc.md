# `signal.qc`

Runs where the signal is held at its extreme (clipping).

Helps answer: [How good is the recording?](../index.html#recording-quality)

## What you get

### `clipping` (Intervals)

Runs where the signal is held at its extreme (clipping).

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the input's clock.
- **Time resolution:** Sample-exact edges.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)



### `gaps` (Intervals)

Runs of exact zeros (dropouts).

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the input's clock.
- **Time resolution:** Sample-exact edges.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)



### `flatline` (Intervals)

Runs of one repeated non-zero value.

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the input's clock.
- **Time resolution:** Sample-exact edges.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)



### `discontinuities` (Intervals)

Sudden steps between two samples.

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the input's clock.
- **Time resolution:** Sample-exact edges.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)



### `measures` (Intervals)

Per window: SNR estimate, mains hum share, clipped share, out-of-range share.

- **Units:** dB or fraction from 0 to 1, per column.
- **Time resolution:** One row per window.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)



## What it is used for

Screening recordings for technical faults before analysis, and reporting data quality.

## Limits

- It reports where and how much; deciding what to exclude is yours.

## Choosing a backend

The execution profile picks the backend: by default the first listed that serves the model.

| Backend | Pick it when | Runs in | Devices | GPU memory | Commercial use |
|---|---|---|---|---|---|
| `numpy` | The only backend: plain signal processing, no model. | this Python | cpu | - | yes |

This task loads no model.

## Example

```python
from huggingface_hub import hf_hub_download

import senselab as sl

series = hf_hub_download("sensein/senselab-examples", "audio/read_speech_telephone.wav", repo_type="dataset", revision="427e01a65937e8b0996a038afb9178a8ea3b8332")
result = sl.signal.qc(series)
clipping = result.outputs["clipping"]
```

## API details

Where each channel of a regularly sampled series is broken, and per window how much it is, with no verdict.

`gaps` are runs of exact zeros, `flatline` runs of one non-zero value, each at least the minimum long (the channel
type's, or `gap_min_s` and `flatline_min_s`); `clipping` are ClipDaT's runs held at the channel's own extreme, each
ending at its last sample within the near threshold, with `polarity` (+1 or -1) as a value column; `discontinuities`
are the steps between two samples that exceed the type's factor of the local variation either side. Each is an
`Intervals` of sample ranges, labelled by the channel's index; the four overlap where one fault is another's (a
clipped run is also flat). ClipDaT measures against zero, so only types with a `clip` entry in `data/qc.yaml`
(`audio`) have it: `clipped_fraction` is refused on others and their `clipping` is `Absent` (`not-measured`), and
`at_range_fraction` and `out_of_range_fraction` are their ceiling measures. `measures` is the windows with value
columns `<channel>.<measure>`: `snr_db` is the mean frame variance over the `snr_noise_percentile` frame's,
`line_noise_db` the share of power within `line_half_width_hz` of `line_hz`, `clipped_fraction` the share of samples
in a clip event, `out_of_range_fraction` the share beyond `valid_range` (the type's `range` by default) and
`at_range_fraction` the share at or beyond it, to the type's `at_range_tolerance` (one int16 step on `FS`, else half
a float32 step): a sensor that saturates reports its rail, not more. A window with no frame above float32's step
reads `FLOOR_DBFS` for `snr_db`; so does one without line power for `line_noise_db`.

`senselab.signal.qc(...)` runs the task once. `senselab.signal.Qc(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "signal.qc", "inputs": {"series": "<path>"}, "params": {}, "model": null, "backend_params": {}}`.

Inputs:

| Port | Type | Given as |
|---|---|---|
| `series` | `RegularSeries` | a path to a local file, read when the call runs, or the RegularSeries object |

Params. Params of `signal.qc`: the per-window `measures`, their `window_s`, the mains `line_hz` and a device's bounds.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `measures` | array of QcMeasure | `["out_of_range_fraction", "at_range_fraction"]` | `snr_db`, `line_noise_db` (needs `line_hz`), `clipped_fraction` (types with ClipDaT only), `out_of_range_fraction` and `at_range_fraction`. |
| `window_s` | number (exclusiveMinimum 0) or null | `null` | Window length in seconds, the windows tiling the recording with a short tail folded into the last; None is one window over the whole recording. |
| `line_hz` | number (exclusiveMinimum 0) or null | `null` | The mains frequency `line_noise_db` is read at, 50 or 60 by the region; required with it. |
| `valid_range` | array or null | `null` | The sensor's `[low, high]` in the channels' own units; None takes the channel type's `range`. |
| `gap_min_s` | number (exclusiveMinimum 0) or null | `null` | The shortest run of zeros that is a gap; None takes the channel type's. |
| `flatline_min_s` | number (exclusiveMinimum 0) or null | `null` | The shortest run of one value that is a flatline; None takes the channel type's. |

Backends in detail:

| Backend | Version | Code licence | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

Machine-readable: [signal.qc.json](signal.qc.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
