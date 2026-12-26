# `signal.detect_peaks`

The peaks of a signal, such as heartbeats in ECG or steps in accelerometry.

Helps answer: [How do I prepare, cut and combine recordings for analysis?](../index.html#preparing-recordings)

## What you get

### `peaks` (Events)

The peaks of a signal, such as heartbeats in ECG or steps in accelerometry.

- **Units:** The series' units.
- **Time resolution:** Sample-exact times.
- **Stored as:** `time_ns` (ns), `time_step_ns` (ns)



### `prominences` (Events)

How far each peak stands out from its surroundings.

- **Units:** The series' units.
- **Time resolution:** As the peaks.
- **Stored as:** `time_ns` (ns), `time_step_ns` (ns)



## What it is used for

Heart rate from ECG, step counts from accelerometry.

## Limits

- Its prominence threshold is fitted per dataset and must be supplied.

## Choosing a backend

The execution profile picks the backend: by default the first listed that serves the model.

| Backend | Pick it when | Runs in | Devices | GPU memory | Commercial use |
|---|---|---|---|---|---|
| `numpy` | The only backend: plain signal processing, no model. | this Python | cpu | - | yes |

This task loads no model.

## Example

```python
import senselab as sl

result = sl.signal.detect_peaks("path/to/series")
peaks = result.outputs["peaks"]
```

## API details

The peaks of a one-channel series, with their amplitude and prominence, as two `Events` at the same times.

The series is band-passed in zero phase (`signal.filter`'s bandpass) over the profile's `band`, and a peak is a
local maximum of the result at least `prominence` above its surroundings within `wlen_s` and at least
`refractory_s` from a larger such one; a series with more than `max_rate_hz` peaks a second on average keeps the
most prominent. `peaks` holds the band-limited value at each peak as its `value` and `prominences` the prominence,
in the series' units. It is read in blocks with a halo of the filter's settling length and the prominence window, so
its memory does not grow with the series' length and a block gives what the whole series would, up to peaks whose
heights differ by less than float32's resolution, which are ordered by position.

The packaged profile leaves `prominence` to the dataset: the task reads the slice `dataset.fitted.peaks.<profile>`,
which must give it (a missing one is a `MissingProfileSlice` at plan time, a `null` one an `Absent` (`unfitted`)
node), may override any other value of the profile, and gives no key the profile lacks (`check_fitted`). A series
of several channels, or of another channel type than the profile's, is refused.

`senselab.signal.detect_peaks(...)` runs the task once. `senselab.signal.DetectPeaks(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "signal.detect_peaks", "inputs": {"series": "<path>"}, "params": {}, "model": null, "backend_params": {}}`.

Inputs:

| Port | Type | Given as |
|---|---|---|
| `series` | `RegularSeries` | a path to a local file, read when the call runs, or the RegularSeries object |

Params. Params of `signal.detect_peaks`: the `profile`, a packaged one, whose dataset-fitted values are a slice.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `profile` | string | `"ecg_rpeak"` | The peak profile (`default_profile` gives the one of a channel type); its values a dataset fits are read from `dataset.fitted.peaks.<profile>`. |

Backends in detail:

| Backend | Version | Code licence | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

Machine-readable: [signal.detect_peaks.json](signal.detect_peaks.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
