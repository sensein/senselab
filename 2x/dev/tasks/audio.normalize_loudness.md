# `audio.normalize_loudness`

The audio times one gain, in its rate, length, and clock.

**Helps answer:** [How do I prepare, cut and combine recordings for analysis?](../questions/preparing-recordings/index.html)

**Used for:** Bringing recordings to one loudness without changing their dynamic range.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-audio-normalize-loudness)

</div>

## What you get

### `audio` (Audio)

The audio times one gain, in its rate, length, and clock.

- **Units:** Audio samples, in full scale.
- **Time resolution:** Sample by sample, the timeline of the input.
- **Stored as:** `timestamps_ns` (ns), `mtime_ns` (ns), `absolute_start_ns` (ns)

### `report` (Intervals)

`measured_lufs` before the gain, the `gain_db` applied, `gain_lowered` (1 when the gain was lowered to keep the largest sample at full scale), and `peak_after`.

- **Units:** LUFS (NaN when the recording has no loudness), dB, 1 or 0, and full scale.
- **Time resolution:** One row over the whole recording.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

## Example

```python
import senselab as sl

result = sl.audio.normalize_loudness("path/to/audio", target_lufs=-23.0)
audio = result.outputs["audio"]
```

## Limits and accuracy

- One gain only: the dynamic range is unchanged, and 1.x's `dynamic_range_normalize` has no 2.x form.
- With the default `peak_action="lower_gain"` a recording with high peaks ends quieter than the target: read `gain_lowered`.
- The peak is the largest sample, not the true peak between samples, which can pass full scale.
- With `peak_action="allow"` samples can pass full scale, which `sl.write_audio` refuses until told how.
- A recording with no loudness is returned unchanged.
- Loudness in LUFS is relative to full scale, not a sound pressure level.
- More than three channels need `channel_weights`. The sampling rate must be above 3364 Hz.
- The same sound in two channels reads 3 LU louder than in one, so it gets 3 dB less gain.
- The whole recording is held in memory: 10 minutes of 48 kHz stereo needs about 1.7 GB.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: signal processing, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

The audio times one gain, to bring its integrated loudness to `target_lufs` LUFS.

The gain is `target_lufs` less the loudness that `signal.loudness` measures, the same for every sample and
channel, so the dynamic range does not change. With the default `peak_action="lower_gain"` a gain that would
take a sample past full scale (1.0) is lowered to put the largest sample at full scale, and the result is then
quieter than the target. `report` has one row over the whole recording: `measured_lufs` before the gain, the
`gain_db` applied, `gain_lowered` (1 or 0), and `peak_after` in full scale; the loudness reached is
`measured_lufs + gain_db`. A recording with no loudness, such as one shorter than 400 ms or silent, is returned
unchanged, with `measured_lufs` NaN and `gain_db` 0.

`senselab.audio.normalize_loudness(...)` runs the task once. `senselab.audio.NormalizeLoudness(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "audio.normalize_loudness", "inputs": {"audio": "<path>"}, "params": {"target_lufs": -23.0}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `audio` | `Audio` | The audio to bring to `target_lufs`, one or more channels. Give a path to a local file, read when the call runs, or the Audio object. |

### Settings

Params of `audio.normalize_loudness`: the `target_lufs`, the `peak_action`, and the channel weights.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `channel_weights` | array of number or null | `null` | The weight of each channel's power, in channel order. None weighs one to three channels 1 each; more channels need weights. BS.1770-4 weighs surrounds 1.41 and leaves out the LFE: for 5.1 in the order L, R, C, LFE, Ls, Rs give [1, 1, 1, 0, 1.41, 1.41]. |
| `target_lufs` | number (minimum -70.0, maximum 0.0) | required | The integrated loudness to reach, in LUFS. EBU R 128 sets -23 for broadcast. |
| `peak_action` | `"lower_gain"` or `"allow"` | `"lower_gain"` | What to do when the gain to the target would take a sample past full scale. `lower_gain`: lower the one gain until the largest sample is at full scale, so the result is quieter than the target; `allow`: apply the gain as asked, so samples pass full scale. No sample is clipped or limited either way. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[audio.normalize_loudness.json](audio.normalize_loudness.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
