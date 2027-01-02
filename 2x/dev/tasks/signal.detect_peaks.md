# `signal.detect_peaks`

The peaks of a signal, such as heartbeats in ECG or steps in accelerometry.

**Helps answer:** [How do I prepare, cut and combine recordings for analysis?](../questions/preparing-recordings/index.html)

**Used for:** Heart rate from ECG, step counts from accelerometry.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-signal-detect-peaks)

</div>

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

## Example

```python
import numpy
from senselab_core.kernel.signals import ChannelInfo, RegularGroup

import senselab as sl

samples = numpy.zeros((1, 250 * 60), dtype=numpy.float32)  # your ECG in mV, one row per channel
ecg = RegularGroup(channels=(ChannelInfo(name="ecg", type="ecg", units="mV"),), sampling_rate=250.0, data=samples)
# 0.3 mV is made up. With 0 every peak is kept, and `prominences` says how far each stands out on your data.
beats = sl.signal.DetectPeaks(prominence=0.3)
peaks = beats(ecg).outputs["peaks"]

# Steps of a walk, from the magnitude of an accelerometer: another profile, with one of its values changed.
steps = sl.signal.DetectPeaks(prominence=0.1, profile="accel_step", max_rate_hz=3.0)

# Many recordings, or a step of a pipeline.
results = beats.map(sl.Dataset.from_mapping({"rec": {"series": ecg}}))
pipeline = sl.Pipeline("beats")
found = pipeline.add(beats, series=pipeline.input("ecg", "RegularSeries"))
pipeline.output(peaks=found.out.peaks)
```

## Limits and accuracy

- `prominence` has no default, as it is in the series' units and depends on the sensor and the person. It is measured after the band-pass, so it can differ from the height you see in the recording.
- The other values come from the profile: conventions for ECG and for walking, not fitted to recordings. Each is a param, so a child or a runner can have another `max_rate_hz`.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: plain signal processing, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

The peaks of a one-channel series, with their amplitude and prominence, as two `Events` at the same times.

The series is band-passed in zero phase (`signal.filter`'s bandpass) over the profile's `band`, and a peak is a
local maximum of the result at least `prominence` above its surroundings within `wlen_s` and at least
`refractory_s` from a larger such one; a series with more than `max_rate_hz` peaks a second on average keeps the
most prominent. `peaks` holds the band-limited value at each peak as its `value` and `prominences` the prominence,
in the series' units. It is read in blocks with a halo of the filter's settling length and the prominence window, so
its memory does not grow with the series' length and a block gives what the whole series would, up to peaks whose
heights differ by less than float32's resolution, which are ordered by position.

A series of several channels, or of another channel type than the profile's, is refused.

`senselab.signal.detect_peaks(...)` runs the task once. `senselab.signal.DetectPeaks(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "signal.detect_peaks", "inputs": {"series": "<path>"}, "params": {"prominence": 0.3}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `series` | `RegularSeries` | The series to search, one channel of the type that the `profile` is for, such as ECG. Give a path to a local file, read when the call runs, or the Accelerometry, Audio or RegularRecording object. |

### Settings

Params of `signal.detect_peaks`: the `prominence`, the `profile`, and values in place of the profile's.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `prominence` | number (minimum 0) | required | How far a peak must stand above its surroundings, in the series' units after the band-pass. It depends on the sensor and the person, so it has no default. |
| `profile` | string | `"ecg_rpeak"` | The peak profile, which has every other value: `ecg_rpeak` for channels of type `ecg`, `accel_step` for `accel`. |
| `low_hz` | number (exclusiveMinimum 0) or null | `null` | Lower edge of the band the peaks are looked for in; None takes the profile's. |
| `high_hz` | number (exclusiveMinimum 0) or null | `null` | Upper edge of that band; None takes the profile's. |
| `wlen_s` | number (exclusiveMinimum 0) or null | `null` | Length in seconds of the window around a peak its prominence is measured in; None takes the profile's. |
| `refractory_s` | number (minimum 0) or null | `null` | Of two peaks closer than this many seconds the higher stays; None takes the profile's. |
| `max_rate_hz` | number (exclusiveMinimum 0) or null | `null` | The most peaks a second, on average over the series; None takes the profile's. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 2 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[signal.detect_peaks.json](signal.detect_peaks.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 2.
