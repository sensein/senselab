# `signal.qc`

Runs where the signal is held at its extreme (clipping).

**Helps answer:** [How good is the recording?](../questions/recording-quality/index.html)

**Used for:** Screening recordings for technical faults before analysis, and reporting data quality.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-signal-qc)

</div>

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

Per window, the measures named in `measures`: by default out-of-range and at-range shares; on request SNRs (frame, spectral-gating and peak), mains hum, clipped share, silence shares and lead and tail, headroom, RMS, variance, dynamic range, mean absolute, mean absolute deviation, crest factor, skew, kurtosis, entropy, interquartile range, zero-crossing rate, modulation depth, and `channel_correlation`, one column per window rather than per channel.

- **Units:** dB, bit, a unitless number, or the channel's own unit (squared for variance), per column.
- **Time resolution:** One row per window.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

## Example

```python
from huggingface_hub import hf_hub_download

import senselab as sl

series = hf_hub_download("sensein/senselab-examples", "audio/read_speech_telephone.wav", repo_type="dataset", revision="427e01a65937e8b0996a038afb9178a8ea3b8332")
result = sl.signal.qc(series)
clipping = result.outputs["clipping"]
```

## Limits and accuracy

- It reports where and how much; deciding what to exclude is yours.
- `snr_db` takes the quietest tenth of its frames as noise, so it reads low without pauses. Silent frames are left out; `snr_frames_left_out` is their share.
- A measure undefined on a window, such as a crest factor of silence, reads NaN, not 0; `snr_db` and `line_noise_db` with nothing to measure read the floor.
- A constant window reads NaN for the spectral SNRs (every frame is silent), skew and kurtosis, 0 for entropy and modulation depth, and the floor for `snr_db` and `line_noise_db`.
- The spectral SNRs leave silent frames out; `spectral_frames_left_out` is their share. A window of a few frames reads lower: steady noise about 1 dB lower over 0.3 seconds than over 10 seconds.
- Values are per channel. To give one number for a recording, take the smallest headroom and lead and tail, not their mean.
- The spectral SNRs and modulation depth hold the whole window in memory, about 3 GiB for an hour at 16 kHz; `window_s` bounds it.
- Silence measures are refused off audio. `clipped_fraction` is audio only too, and `clipping` is absent, not empty, on other types.
- `line_noise_db` needs `line_hz`, and its band must lie below Nyquist.
- Variance, skew and kurtosis are population values.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: plain signal processing, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Where each channel of a regularly sampled series is broken, and per window how much it is, with no verdict.

`gaps` are runs of exact zeros, `flatline` runs of one non-zero value, each at least the minimum long (the channel
type's, or `gap_min_s` and `flatline_min_s`); `clipping` are ClipDaT's runs held at the channel's own extreme, each
ending at its last sample within the near threshold, with `polarity` (+1 or -1) as a value column; `discontinuities`
are the steps between two samples that exceed the type's factor of the local variation either side. Each is an
`Intervals` of sample ranges, labeled by the channel's index; the four overlap where one fault is another's (a
clipped run is also flat). ClipDaT measures against zero, so only types with a `clip` entry in `data/qc.yaml`
(`audio`) have it: `clipped_fraction` is refused on others and their `clipping` is `Absent` (`not-measured`), and
`at_range_fraction` and `out_of_range_fraction` are their ceiling measures. `measures` is the windows with value
columns `<channel>.<measure>`: `snr_db` is the mean frame variance over the `snr_noise_percentile` frame's,
`snr_frames_left_out` the share of frames with no variance above float32's step, which `snr_db` ignores,
`line_noise_db` the share of power within `line_half_width_hz` of `line_hz`, `clipped_fraction` the share of samples
in a clip event, `out_of_range_fraction` the share beyond `valid_range` (the type's `range` by default) and
`at_range_fraction` the share at or beyond it, to the type's `at_range_tolerance` (one int16 step on `FS`, else half
a float32 step): a sensor that saturates reports its rail, not more. A window with no frame above float32's step
reads `FLOOR_DBFS` for `snr_db`; so does one without line power for `line_noise_db`. The further measures are
of the window's samples alone, per channel: `silent_fraction` the share below the type's `silence_threshold`,
`silence_at_beginning_fraction` and `silence_at_end_fraction` the lead and tail before the first and after the
last sample at or above it, `headroom` the nearer distance to `valid_range`, `spectral_gating_snr_db` the mean
over the frequency bins of the frame power over the `snr_noise_percentile` frame magnitude squared,
`peak_snr_db` the largest absolute sample over the root mean square noise floor, `spectral_frames_left_out`
the share of silent frames the two ignore, `modulation_depth` the `(max - min) / (max + min)` of the
Hilbert magnitude, `rms`, population `variance`, `dynamic_range`, `mean_absolute` and
`mean_absolute_deviation`, `shannon_entropy` in `entropy_bins` bins over the window's range, `crest_factor`
the peak over the RMS, population `amplitude_skew` and `amplitude_kurtosis`, `amplitude_interquartile_range`
and `zero_crossing_rate` the sign changes over `n - 1` steps. `silent_fraction` and its lead and tail are
refused on types without a threshold in `data/qc.yaml` (`audio` only). A measure undefined on a window, such
as `crest_factor` of silence, `amplitude_kurtosis` of a constant window or a spectral SNR with no sounding
frame, reads NaN. `channel_correlation` is the one exception to the per-channel columns: one column per window,
the mean Pearson correlation of each pair of channels over the type's spectral frames, constant channels left out.

`senselab.signal.qc(...)` runs the task once. `senselab.signal.Qc(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "signal.qc", "inputs": {"series": "<path>"}, "params": {}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `series` | `RegularSeries` | The sound or other evenly sampled series to check. Give a path to a local file, read when the call runs, or the Accelerometry, Audio or RegularRecording object. |

### Settings

Params of `signal.qc`: the per-window `measures`, their `window_s`, the mains `line_hz` and a device's bounds.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `measures` | array of QcMeasure | `["out_of_range_fraction", "at_range_fraction"]` | `snr_db`, `snr_frames_left_out` (the share of silent frames `snr_db` ignores), `line_noise_db` (needs `line_hz`), `clipped_fraction` (types with ClipDaT only), `out_of_range_fraction`, `at_range_fraction`, `silent_fraction`, `silence_at_beginning_fraction`, `silence_at_end_fraction`, `headroom`, `spectral_gating_snr_db`, `peak_snr_db`, `spectral_frames_left_out` (the share of silent frames the two ignore), `modulation_depth`, `rms`, `variance`, `dynamic_range`, `mean_absolute`, `mean_absolute_deviation`, `shannon_entropy`, `crest_factor`, `amplitude_skew`, `amplitude_kurtosis`, `amplitude_interquartile_range`, `zero_crossing_rate` and `channel_correlation` (one column per window, not per channel). |
| `window_s` | number (exclusiveMinimum 0) or null | `null` | Window length in seconds, the windows tiling the recording with a short tail folded into the last; None is one window over the whole recording. |
| `line_hz` | number (exclusiveMinimum 0) or null | `null` | The mains frequency `line_noise_db` is read at, 50 or 60 by the region; required with it. |
| `valid_range` | array or null | `null` | The sensor's `[low, high]` in the channels' own units; None takes the channel type's `range`. |
| `gap_min_s` | number (exclusiveMinimum 0) or null | `null` | The shortest run of zeros that is a gap; None takes the channel type's. |
| `flatline_min_s` | number (exclusiveMinimum 0) or null | `null` | The shortest run of one value that is a flatline; None takes the channel type's. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 2 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[signal.qc.json](signal.qc.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 2.
