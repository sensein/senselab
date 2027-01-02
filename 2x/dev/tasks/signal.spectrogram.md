# `signal.spectrogram`

Power per frame: bins (`linear`), mel bands (`mel`) or MFCC coefficients (`mfcc`).

**Helps answer:** [How does the voice sound: pitch, loudness, voice quality, breathiness?](../questions/how-the-voice-sounds/index.html), [How good is the recording?](../questions/recording-quality/index.html)

**Used for:** How a sound's power moves through frequency over time, and mel or MFCC features for a model.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-signal-spectrogram)

</div>

## What you get

### `spectrogram` (Intervals)

- **Units:** The samples' units squared for `linear` and `mel`; unitless for `mfcc`.
- **Time resolution:** One row per frame, a hop-wide cell centered on the frame's center, on the input's clock.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

## Example

```python
import senselab as sl

result = sl.signal.spectrogram("path/to/series")
spectrogram = result.outputs["spectrogram"]
```

## Limits and accuracy

- `linear` and `mel` power is in the samples' units, so it depends on recording gain.
- Frames at the ends are reflected, so they read the sound mirrored.
- A mel band holding no bin is zeros, as in torchaudio, and the result's notes count them; fewer `n_mels` or a longer `frame_s` fills them.
- All frames of all channels are held in memory, about 3 to 4 GiB for an hour of one channel at 16 kHz.
- `mfcc` floors mel power at 1e-10, then at 80 dB below the highest value in each channel.
- A series too short to reflect a window is refused.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: plain signal processing, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Power spectra of each centred frame of a regular series, as value columns of the frames.

Each frame is a periodic Hann window of `win_s` centred on a sample `hop_s` after the last, reflected at the
ends of the series, zero-padded to `frame_s` and transformed by a real FFT; the value is the power, `|X|^2`,
with no normalization. `linear` gives one column per bin, `mel` weights the bins into HTK mel bands from 0 Hz to
Nyquist with no band normalization (a band holding no bin is zeros, counted as `empty_mel_bands`), and `mfcc`
takes the mel power to decibels (`10 log10`, floored at 1e-10 and 80 dB below the highest mel power in its
channel) and a DCT-II with orthonormal scaling. Channels are not combined. Each row is a hop-wide cell centred
on its frame's centre, clipped to the series, on the input's clock; the window itself reaches half of `win_s` either
side of the centre. A series too short to reflect the window is refused.

`senselab.signal.spectrogram(...)` runs the task once. `senselab.signal.Spectrogram(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "signal.spectrogram", "inputs": {"series": "<path>"}, "params": {}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `series` | `RegularSeries` | The sound or other evenly sampled series to transform. Give a path to a local file, read when the call runs, or the Accelerometry, Audio or RegularRecording object. |

### Settings

Params of `signal.spectrogram`: `scale`, the frame in seconds, `n_mels` and `n_mfcc`.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `scale` | `"linear"` or `"mel"` or `"mfcc"` | `"linear"` | `linear`: power per FFT bin; `mel`: power per HTK mel band; `mfcc`: MFCC coefficients, in dB, from the mel bands. |
| `frame_s` | number (exclusiveMinimum 0) or null | `null` | FFT length in seconds, to the nearest sample and rounded up to even. None is 1024 samples, or 400 for `mfcc`. |
| `win_s` | number (exclusiveMinimum 0) or null | `null` | Window length in seconds, to the nearest sample; None is `frame_s`. It must not exceed `frame_s`: the window is zero-padded to the FFT length. |
| `hop_s` | number (exclusiveMinimum 0) or null | `null` | Seconds between frame centres, to the nearest sample; None is half of the window. |
| `n_mels` | integer (minimum 1) | `128` | Number of mel bands for `mel` and `mfcc`, below the number of FFT bins. A band that holds no bin is zeros; fewer bands or a longer `frame_s` fills it. |
| `n_mfcc` | integer (minimum 1) | `40` | Number of MFCC coefficients for `mfcc`; at most `n_mels`. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[signal.spectrogram.json](signal.spectrogram.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.

### What the record of a result counts

- The result's record, under `senselab:validation`, counts: `empty_mel_bands`, mel bands that hold no FFT bin and are zero in every frame.
