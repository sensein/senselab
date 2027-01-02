# `audio.reverberate`

Each channel convolved with the impulse response, longer by the response's length less one sample.

**Helps answer:** [How do I prepare, cut and combine recordings for analysis?](../questions/preparing-recordings/index.html), [How well does a model do on my data?](../questions/evaluating-models/index.html)

**Used for:** Testing how robust a tool is to a room or a device, with an impulse response you give.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-audio-reverberate)

</div>

## What you get

### `audio` (Audio)

- **Units:** Audio samples, in full scale, as the input.
- **Time resolution:** Sample by sample, on the input's clock, the first sample at its time.
- **Stored as:** `timestamps_ns` (ns), `mtime_ns` (ns), `absolute_start_ns` (ns)

## Example

```python
import senselab as sl

result = sl.audio.reverberate("path/to/audio", "path/to/impulse_response")
audio = result.outputs["audio"]
```

## Limits and accuracy

- The impulse response is used as it is, not normalized, so it sets the level of the result.
- The result is float and is never scaled down or cut off: `write_audio` refuses sound above full scale until you say to scale it or to clip it.
- An impulse response at another rate, or with another number of channels than one or the recording's, is refused.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: plain signal processing, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Convolve each channel of a recording with an impulse response at the same rate.

A response of one channel is used for every channel, and one of as many channels as the recording channel by
channel.

The result is longer by the impulse response's length less one sample, its first sample at the input's time, on
the input's clock. It is float and is never scaled down or cut off: sound above full scale stays so. An impulse
response of one sample of 1 changes nothing.

`senselab.audio.reverberate(...)` runs the task once. `senselab.audio.Reverberate(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "audio.reverberate", "inputs": {"audio": "<path>", "impulse_response": "<path>"}, "params": {}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `audio` | `Audio` | The recording to reverberate, any number of channels. Give a path to a local file, read when the call runs, or the Audio object. |
| `impulse_response` | `Audio` | The impulse response of a room or device, at the recording's rate: one channel for every channel of the recording, or as many channels, each for its own. Give a path to a local file, read when the call runs, or the Audio object. |

### Settings

Params of `audio.reverberate`: none.

No params.

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[audio.reverberate.json](audio.reverberate.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
