# `signal.mel_filter_bank`

The bins weighted into HTK mel bands, one column per band.

**Helps answer:** [How does the voice sound: pitch, loudness, voice quality, breathiness?](../questions/how-the-voice-sounds/index.html)

**Used for:** Making mel bands from a linear spectrogram already computed, without recomputing the frames.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-signal-mel-filter-bank)

</div>

## What you get

### `mel_spectrogram` (Intervals)

- **Units:** The input's unit, unchanged.
- **Time resolution:** One row per frame, as the input.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

## Example

```python
import senselab as sl

result = sl.signal.mel_filter_bank(spectrogram, rate=16000.0)  # spectrogram: values an earlier call returned
mel_spectrogram = result.outputs["mel_spectrogram"]
```

## Limits and accuracy

- `rate` must be the sampling rate the spectrogram was made at: its rows do not carry one.
- A mel band holding no bin is zeros, and the result's notes count them.
- A table without `bin` columns is refused.
- Bins must run `0, 1, 2, ...` in order, the same count in every channel.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: plain signal processing, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Mel bands of a linear spectrogram, one column per band, on the spectrogram's own frame cells.

The input is the `linear` output of `signal.spectrogram`: columns `<channel>.bin<k>`, in bin order, in one
unit per channel. The bands are HTK mel from 0 Hz to Nyquist, unnormalized, as `signal.spectrogram` with
`scale="mel"` makes them; `rate` is the rate the spectrogram was made at, which its rows do not carry. The
result keeps the input's times, labels, clock and time step, with one `<channel>.mel<k>` column per band in
the channel's unit. A band that holds no bin is zeros, counted as `empty_mel_bands`. A table without `bin`
columns, or with bins out of order, is refused.

`senselab.signal.mel_filter_bank(...)` runs the task once. `senselab.signal.MelFilterBank(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "signal.mel_filter_bank", "inputs": {"spectrogram": "<object>"}, "params": {"rate": 16000.0}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `spectrogram` | `Intervals` | A `linear` spectrogram from `signal.spectrogram`, one `bin` column per frequency. Give the Intervals object as its format schema gives it; a string is not read as a path. |

### Settings

Params of `signal.mel_filter_bank`: `n_mels`, and `rate`, the sampling rate the spectrogram was made at.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `n_mels` | integer (minimum 1) | `128` | Number of mel bands, below the number of bins. A band that holds no bin is zeros. |
| `rate` | number (exclusiveMinimum 0) | required | Sampling rate of the series the spectrogram was made from, in Hz: `Intervals` carries no rate, and the mel edges are frequencies. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[signal.mel_filter_bank.json](signal.mel_filter_bank.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.

### What the record of a result counts

- The result's record, under `senselab:validation`, counts: `empty_mel_bands`, mel bands that hold no FFT bin and are zero in every frame.
