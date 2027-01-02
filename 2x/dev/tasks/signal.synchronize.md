# `signal.synchronize`

The offset and drift between two recordings of the same event, with its uncertainty.

**Helps answer:** [How do I prepare, cut and combine recordings for analysis?](../questions/preparing-recordings/index.html), [What is in the video, and when do events happen?](../questions/events-in-video/index.html)

**Used for:** Aligning a camera's audio with a separate microphone or sensor.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-signal-synchronize)

</div>

## What you get

### `timemap` (TimeMap)

- **Units:** `offset_ns` and `uncertainty_ns` in integer nanoseconds; `drift_ppm` in parts per million.
- **Time resolution:** One map per pair of recordings; `uncertainty_ns` is never below one sample of the reference.
- **Stored as:** `offset_ns` (ns), `drift_ppm` (ppm), `uncertainty_ns` (ns)

## Example

```python
import senselab as sl

result = sl.signal.synchronize("path/to/reference", "path/to/other", window_s=30.0, max_offset_s=1.0)
timemap = result.outputs["timemap"]
```

## Limits and accuracy

- Signals that repeat themselves cannot be aligned unambiguously; both series need one channel.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: plain signal processing, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

The `TimeMap` from the clock of `other` to the clock of `reference`, with its uncertainty.

The reference is cut into windows of `window_s`, each at least `max_offset_s` from the series' ends. Each window
is cross-correlated with `other` over lags of at most `max_offset_s`, normalized by `other`'s energy under the
window, and its peak, refined by a parabola through it, is that window's lag. A window counts only when the lag is
unambiguous, which `data/synchronize.yaml` bounds: its peak is inside the search range and not at its end, its
correlation is at least `MIN_CORRELATION`, the lags reaching `MAX_SIDELOBE_RATIO` of the peak are one stretch, and
the reference window's own autocorrelation, to half the window, has one stretch at that level too. A line through
the lags of the windows that count gives the offset and the drift, and `uncertainty_ns` is the largest distance of
a lag from the line, at least one sample.

A true lag beyond `max_offset_s` of a signal that does not repeat matches nowhere in range. A signal that repeats
itself, or holds a delayed copy of itself, has the same lag at its repeats: one a period or a delay from the best in
range, or, with a repeat longer than the range, an alias in range that is unique there. Correlation cannot resolve
a lag known only to a repeat, in range or not, so such windows do not count. A repeat longer than half a window is
not seen, so give a window at least twice the longest period the signal has. Both series have one channel and one
rate; resample or take a mean first (`signal.resample`, `signal.channels`). Fewer than two windows, or fewer than
two that count, give no drift and are refused.

`senselab.signal.synchronize(...)` runs the task once. `senselab.signal.Synchronize(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "signal.synchronize", "inputs": {"reference": "<path>", "other": "<path>"}, "params": {"window_s": 30.0, "max_offset_s": 1.0}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `reference` | `RegularSeries` | The series whose clock the other is put on, one channel. Give a path to a local file, read when the call runs, or the Accelerometry, Audio or RegularRecording object. |
| `other` | `RegularSeries` | The series of the other device, of the same events: one channel, at the same rate. Give a path to a local file, read when the call runs, or the Accelerometry, Audio or RegularRecording object. |

### Settings

Params of `signal.synchronize`: the window each lag is measured over and the offset searched either way.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `window_s` | number (exclusiveMinimum 0) | required | The length of each window of the reference, in seconds; the windows tile the series. |
| `max_offset_s` | number (exclusiveMinimum 0) | required | The largest lag, either way, searched in each window, in seconds. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[signal.synchronize.json](signal.synchronize.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
