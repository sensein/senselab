# `signal.spectrum`

Spectral measures per window: band power, roll-off, dominant frequency, spectral entropy.

Helps answer: [How does the voice sound: pitch, loudness, voice quality, breathiness?](../index.html#how-the-voice-sounds), [How good is the recording?](../index.html#recording-quality)

## What you get

### `measures` (Intervals)

Spectral measures per window: band power, roll-off, dominant frequency, spectral entropy.

- **Units:** dB, Hz or unitless, per column.
- **Time resolution:** One row per window you give.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)



## What it is used for

Describing where the energy of a sound lies, and comparing bands across conditions.

## Limits

- Band power is in the samples' units, so it depends on recording gain.

## Choosing a backend

The execution profile picks the backend: by default the first listed that serves the model.

| Backend | Pick it when | Runs in | Devices | GPU memory | Commercial use |
|---|---|---|---|---|---|
| `numpy` | The only backend: plain signal processing, no model. | this Python | cpu | - | yes |

This task loads no model.

## Example

```python
import senselab as sl

result = sl.signal.spectrum("path/to/series", spans)  # spans: values an earlier call returned
measures = result.outputs["measures"]
```

## API details

Spectral measures of each window of a regularly sampled series, as value columns of the windows.

Channels are not combined. `band_power` is `10 log10` of the mean one-sided power spectral density in a band, in dB
re the samples' units squared per Hz, so it does not depend on the window, the transform length or the rate; a band
with no bin or no power reads `FLOOR_DBFS`, and a band reaching past Nyquist is refused. `rolloff_hz`, `dominant_hz`
and `spectral_entropy` read 0 where the window has no energy. The transform is a periodic Hann window
on reflect-padded frames, its power averaged over the window's frames; a window shorter than the transform is one
transform of its own length. The result is one `Intervals` of the windows. Its value columns are
`<channel>.<measure>` or `<channel>.band_power.<band>`, by channel, then measure in the order of `measures`, then
band, in dB, Hz or 1.

`senselab.signal.spectrum(...)` runs the task once. `senselab.signal.Spectrum(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "signal.spectrum", "inputs": {"series": "<path>", "spans": "<object>"}, "params": {}, "model": null, "backend_params": {}}`.

Inputs:

| Port | Type | Given as |
|---|---|---|
| `series` | `RegularSeries` | a path to a local file, read when the call runs, or the RegularSeries object |
| `spans` | `Intervals` | the Intervals object as its format schema gives it; a string is not read as a path |

Params. Params of `signal.spectrum`: the `representation`, the `measures` and, for `welch`, the `bands` of band power.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `representation` | `"welch"` or `"ltas"` or `"gammatone"` | `"welch"` | `welch`: band power over `bands`; `ltas`: over log-spaced bands from the type's low edge to Nyquist; `gammatone`: the mean level of each ERB-spaced filterbank channel. |
| `measures` | array of Measure | `["band_power"]` | `band_power` (dB per band), `rolloff_hz`, `spectral_entropy` (0 to 1), `dominant_hz` and `continuity` (mean frame-to-frame cosine similarity of the log spectrum, 0 to 1). `gammatone` has only `band_power`. |
| `bands` | object or null | `null` | Named bands `[low, high)` in Hz for `welch` band power; None takes the channel type's table in `data/spectrum.yaml`. |
| `frame_s` | number (exclusiveMinimum 0) or null | `null` | Transform length in seconds; None takes the channel type's. |
| `hop_s` | number (exclusiveMinimum 0) or null | `null` | Hop between transforms in seconds; None takes the channel type's. |

Constraints between inputs or params:

- `{"kind": "inputs_agree", "ports": ["series", "spans"], "property": "clock_id"}`

Backends in detail:

| Backend | Version | Code licence | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 3 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

Machine-readable: [signal.spectrum.json](signal.spectrum.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 3.
