# `signal.loudness`

The integrated loudness of the whole recording, K-weighted and gated as in ITU-R BS.1770-4.

**Helps answer:** [How does the voice sound: pitch, loudness, voice quality, breathiness?](../questions/how-the-voice-sounds/index.html), [How good is the recording?](../questions/recording-quality/index.html)

**Used for:** Comparing recordings by loudness, and checking one against a target such as -23 LUFS.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-signal-loudness)

</div>

## What you get

### `loudness` (Intervals)

- **Units:** LUFS; NaN when the recording has no loudness.
- **Time resolution:** One row over the whole recording.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

## Example

```python
import senselab as sl

result = sl.signal.loudness("path/to/audio")
loudness = result.outputs["loudness"]
```

## Limits and accuracy

- A recording shorter than 400 ms, silent, or with no block over -70 LUFS has no loudness: NaN.
- Loudness in LUFS is relative to full scale, not a sound pressure level.
- Channel order is not read from the file: up to three channels weigh 1 each, and more need `channel_weights`.
- It measures the whole recording, not momentary or short-term loudness, loudness range, or true peak.
- The sampling rate must be above 3364 Hz. The standard prints its filters at 48 kHz; the gain at lower rates is higher by up to 0.5 dB at 8 kHz and 0.15 dB at 16 kHz, so noise up to 3.6 kHz reads 0.2 to 0.3 LU high at 8 kHz and 0.1 LU at 16 kHz.
- The same sound in two channels reads 3 LU louder than in one: the standard sums the channels' power.
- The whole recording is held in memory: 10 minutes of 48 kHz stereo needs about 0.9 GB.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: plain signal processing, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

The integrated loudness of a whole recording in LUFS, after ITU-R BS.1770-4.

Every channel is K-weighted (a 4 dB shelf near 1.7 kHz, then a high-pass near 38 Hz), and the mean squares of
400 ms blocks every 100 ms are summed over channels with `channel_weights`. Blocks at or under -70 LUFS are left
out, and then blocks at or under 10 LU below the loudness of those that remain. `loudness` has one row over the
whole recording. A recording shorter than 400 ms, or with no block over -70 LUFS, such as silence, has no
loudness: the row reads NaN. Sound after the last whole block is not counted.

`senselab.signal.loudness(...)` runs the task once. `senselab.signal.Loudness(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "signal.loudness", "inputs": {"audio": "<path>"}, "params": {}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `audio` | `Audio` | The audio to measure, one or more channels. Give a path to a local file, read when the call runs, or the Audio object. |

### Settings

Params of `signal.loudness`: the weight of each channel.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `channel_weights` | array of number or null | `null` | The weight of each channel's power, in channel order. None weighs one to three channels 1 each; more channels need weights. BS.1770-4 weighs surrounds 1.41 and leaves out the LFE: for 5.1 in the order L, R, C, LFE, Ls, Rs give [1, 1, 1, 0, 1.41, 1.41]. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[signal.loudness.json](signal.loudness.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
