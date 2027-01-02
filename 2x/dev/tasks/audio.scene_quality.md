# `audio.scene_quality`

Frame by frame: the probability that speech is present, the signal-to-noise ratio and the room's clarity (C50, how much reverberation blurs speech).

**Helps answer:** [How good is the recording?](../questions/recording-quality/index.html)

**Used for:** Screening recordings for noise and reverberation before analysis, and recording quality as a covariate.

<div class="glance" markdown="1">

- **Runs on:** CPU, NVIDIA GPU
- **Default model:** `pyannote/brouhaha`, LicenseRef-openrail, needs a sign-up; commercial use: unknown
- **Refused until you allow it:** `pyannote/brouhaha` ([why and how](../concepts.html#licenses))
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-audio-scene-quality)

</div>

## What you get

### `frames` (Intervals)

- **Units:** `vad` from 0 to 1; `snr` and `c50` in dB.
- **Time resolution:** One row per model frame; the step is recorded on the output.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

## Example

```python
from huggingface_hub import hf_hub_download

import senselab as sl

audio = hf_hub_download("sensein/senselab-examples", "audio/read_speech_noisy.flac", repo_type="dataset", revision="427e01a65937e8b0996a038afb9178a8ea3b8332")
result = sl.audio.scene_quality(audio)
frames = result.outputs["frames"]
```

## Limits and accuracy

- Takes mono 16 kHz audio; convert other recordings first with `signal.channels` and `signal.resample`.
- Estimates from a model trained on simulated rooms and noise, not measurements with a calibrated microphone.
- SNR and C50 are least reliable where no speech is present.

<a id="choosing-a-backend"></a>

## Choosing a model

**The default model.** A default model is chosen because most people can use it, not for best performance. This one is an exception: it needs a sign-up on Hugging Face, and a run refuses `pyannote/brouhaha` until you accept the terms. Why this one: Its license is OpenRAIL, which sets conditions on use; no other model here does this task. No more accurate model is recorded here. [How to choose another](../concepts.html#default-models).

Name a model as `model=sl.audio.scene_quality.models.<name>`, or give its id and commit as the last column of the table below writes it; `print(sl.audio.scene_quality.models)` shows the table in short. The model picks the backend: among backends that serve the model, the first listed runs, unless the execution profile's `stack_preferences` name another ([Concepts](../concepts.html#choosing-a-backend)).

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `brouhaha` | Brouhaha, in its own environment; the model is gated on the Hub. | own env `brouhaha` | cuda, cpu | not declared | yes | unknown |

Models:

| Name | Default | License | Commercial use | Runs by default | Sign-up | GPU | What it gives | Longest input | Backends | Model |
|---|---|---|---|---|---|---|---|---|---|---|
| `Brouhaha` | yes | LicenseRef-openrail | unknown | refused until you allow it | needed | optional | speech presence, signal-to-noise ratio, and room clarity, frame by frame | - | brouhaha | `pyannote/brouhaha@c93c9b537732dd50c28c0366c73f560c3a7aeb02` |

Refused until you allow it, for its license: `pyannote/brouhaha`. [Licenses](../concepts.html#licenses) says why and how.

<a id="api-details"></a>

## Settings and programming details

Estimate the speech activity, signal-to-noise ratio and room clarity of mono audio, frame by frame.

The `frames` are `Intervals`, a row per model frame and the columns `vad` (probability), `snr` (dB) and `c50` (dB).

`senselab.audio.scene_quality(...)` runs the task once. `senselab.audio.SceneQuality(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "audio.scene_quality", "inputs": {"audio": "<path>"}, "params": {}, "model": "pyannote/brouhaha@c93c9b537732dd50c28c0366c73f560c3a7aeb02", "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `audio` | `Audio` | The recording to judge, one channel. Give a path to a local file, read when the call runs, or the Audio object. |

### Settings

Base for a task's params.

No params.

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `brouhaha` | 2 | (Apache-2.0) AND (Apache-2.0 AND MIT) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-2-Clause) AND (BSD-3-Clause) AND (ISC) AND (MIT) AND (MIT-0) AND (MIT-CMU) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) AND (mit) | weak | every value |

### Machine-readable

[audio.scene_quality.json](audio.scene_quality.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
