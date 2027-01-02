# `audio.augment`

The recording with one change, named by `transform`, at its rate and length. Every channel gets the same change; `add_noise` draws its noise independently per channel.

**Helps answer:** [How do I prepare, cut and combine recordings for analysis?](../questions/preparing-recordings/index.html), [How well does a model do on my data?](../questions/evaluating-models/index.html)

**Used for:** Testing how robust a tool is, one change at a time: noise at a stated ratio, gain, polarity, clipping or timing. For reverberation, use `audio.reverberate`.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-audio-augment)

</div>

## What you get

### `audio` (Audio)

The recording with one change, named by `transform`, at its rate and length. Every channel gets the same change; `add_noise` draws its noise independently per channel.

- **Units:** Audio samples, in full scale, as the input.
- **Time resolution:** Sample by sample, on the input's clock.
- **Stored as:** `timestamps_ns` (ns), `mtime_ns` (ns), `absolute_start_ns` (ns)

### `applied` (Intervals)

One row over the whole result, labeled with the transform, with the values used: `gain_db`, `snr_db` (the ratio achieved), `clip_share` (the share clipped), `shift_samples` or `polarity`. NaN where a transform sets no such value.

- **Units:** `dB` for `gain_db` and `snr_db`, `1` for `clip_share` and `polarity`, `samples` for `shift_samples`.
- **Time resolution:** One row over the whole recording.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

## Example

```python
import senselab as sl

result = sl.audio.augment("path/to/audio", transform='polarity')
audio = result.outputs["audio"]
```

## Limits and accuracy

- `add_noise` refuses silence: a recording of all zeros has no signal-to-noise ratio.
- The noise of `add_noise` has nothing below `noise_low_hz`, 20 Hz by default, the lower limit of hearing.
- The same `seed` gives every recording of the same length and channels the same noise; give each recording its own seed where the noise must differ.
- A setting of another transform is refused, not ignored, and so is a call without the transform or its setting.
- `seed` affects `add_noise` only.
- The result is float and is never scaled down or cut off, so sound above full scale stays above full scale: `write_audio` refuses it until you say to scale it or to clip it.
- Time stretch, pitch shift and mixing two recordings at a stated ratio are not offered.
- `clip` holds the largest absolute values at one rail, a quantile of the whole recording, so the rail is not full scale and the share in `applied` is the share measured, not the one asked for. A rail of 0, which would silence the recording, is refused.
- `shift` by at least the recording's length gives only zeros.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: plain signal processing, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Change a recording one way, named by `transform`, keeping its channels, rate and clock.

`add_noise` adds independent noise of `color` to each channel, with nothing below `noise_low_hz`, scaled so the
signal-to-noise ratio over the whole recording is `snr_db`; silence, which has no ratio, is refused. `gain`
multiplies by `10 ** (gain_db / 20)`, `polarity` negates, `clip` holds the samples above one rail at the rail,
the rail a quantile of the whole recording (a rail of 0 is refused), and `shift` moves the content by `shift_s`
seconds with zeros filling the gap, the length unchanged. The result is float and is never scaled down or cut
off: sound above full scale stays so, and `write_audio` refuses it until told to scale or clip it. `applied`
has one row over the whole result, labeled with the transform, with the values used: the gain, the ratio
achieved, the share clipped, the shift in samples or the polarity; NaN where a transform sets no such value.
`seed` draws `add_noise` and changes nothing else.

`senselab.audio.augment(...)` runs the task once. `senselab.audio.Augment(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "audio.augment", "inputs": {"audio": "<path>"}, "params": {"transform": "polarity"}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `audio` | `Audio` | The recording to change, any number of channels. Give a path to a local file, read when the call runs, or the Audio object. |

### Settings

Params of `audio.augment`: the `transform` and only the settings it takes, plus the `seed` of its draws.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `transform` | `"add_noise"` or `"gain"` or `"polarity"` or `"clip"` or `"shift"` | required | The change to make: `add_noise`, `gain`, `polarity`, `clip` or `shift`. |
| `color` | `"white"` or `"pink"` or `"brown"` or `"blue"` or `"violet"` | `"white"` | The color of `add_noise`: `white`, `pink`, `brown`, `blue` or `violet`. |
| `snr_db` | number or null | `null` | Signal-to-noise ratio of `add_noise` in dB, over the whole recording. |
| `seed` | integer (minimum 0) | `0` | The seed of `add_noise`; the same seed gives the same noise on every computer. |
| `noise_low_hz` | number (minimum 0.0) | `20.0` | The lowest frequency of the noise of `add_noise`, in Hz; it has nothing below. Must be below half the rate. |
| `gain_db` | number or null | `null` | Gain of `gain` in dB; 0 leaves the samples as they are. |
| `clip_share` | number (minimum 0.0) or null | `null` | Share of samples `clip` moves to the rail, a quantile of the absolute values. |
| `shift_s` | number or null | `null` | Seconds `shift` moves the content by: positive later, negative earlier, zeros fill the gap. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[audio.augment.json](audio.augment.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
