# `signal.envelope`

How loud the signal is over time (Hilbert or RMS envelope), optionally in dB relative to full scale.

**Helps answer:** [How does the voice sound: pitch, loudness, voice quality, breathiness?](../questions/how-the-voice-sounds/index.html), [How is the speech produced: rate, pauses, articulation?](../questions/speech-rate-and-pauses/index.html)

**Used for:** Loudness contours, and finding where sound starts and stops with `signal.activity`.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-signal-envelope)

</div>

## What you get

### `envelope` (RegularRecording)

- **Units:** The series' own units, as the input.
- **Time resolution:** Sample by sample.
- **Stored as:** `timestamps_ns` (ns), `mtime_ns` (ns), `absolute_start_ns` (ns)

## Example

```python
from huggingface_hub import hf_hub_download

import senselab as sl

series = hf_hub_download("sensein/senselab-examples", "audio/read_speech.flac", repo_type="dataset", revision="427e01a65937e8b0996a038afb9178a8ea3b8332")
result = sl.signal.envelope(series)
envelope = result.outputs["envelope"]
```

## Limits and accuracy

- Full-scale dB depends on recording gain; it is not sound pressure level.
- The result is not a sound: tasks for sound, `write_audio`, and listening pages do not take it.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: plain signal processing, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

The amplitude envelope of every channel of a regularly sampled series, at its rate and on its clock.

`hilbert` is `|hilbert(x)|`, smoothed by a sliding median of `smooth_s` when given (its
ends padded with the nearest sample). `rms` is the square root of the mean square over a window of `smooth_s`.
`dbfs` is `20 log10` of the envelope for full-scale (`FS`) samples; an envelope at or under float32 spacing at
full scale has no decibel value and reads `FLOOR_DBFS`. Channels are not combined: take their mean with
`signal.channels` first. The result is a `RegularRecording`, not a sound: tasks for sound refuse it.

`senselab.signal.envelope(...)` runs the task once. `senselab.signal.Envelope(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "signal.envelope", "inputs": {"series": "<path>"}, "params": {}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `series` | `RegularSeries` | The sound or other evenly sampled series. Give a path to a local file, read when the call runs, or the Accelerometry, Audio or RegularRecording object. |

### Settings

Params of `signal.envelope`: the `method`, its `smooth_s` window and the `units` of the result.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `method` | `"hilbert"` or `"rms"` | `"hilbert"` | `hilbert`: the magnitude of the analytic signal; `rms`: the root mean square over `smooth_s`. |
| `smooth_s` | number (exclusiveMinimum 0) or null | `null` | Window in seconds: a sliding median of the Hilbert magnitude, or the RMS window. None leaves a Hilbert magnitude unsmoothed; RMS needs one. |
| `units` | `"linear"` or `"dbfs"` | `"linear"` | `linear`: in the samples' units; `dbfs`: 20 log10 of the amplitude, for full-scale samples. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 4 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[signal.envelope.json](signal.envelope.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 4.
