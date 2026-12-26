# `audio.scene_quality`

Frame by frame: the probability that speech is present, the signal-to-noise ratio and the room's clarity (C50, how much reverberation blurs speech).

Helps answer: [How good is the recording?](../index.html#recording-quality)

## What you get

### `frames` (Intervals)

Frame by frame: the probability that speech is present, the signal-to-noise ratio and the room's clarity (C50, how much reverberation blurs speech).

- **Units:** `vad` from 0 to 1; `snr` and `c50` in dB.
- **Time resolution:** One row per model frame; the step is recorded on the output.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)



## What it is used for

Screening recordings for noise and reverberation before analysis, and recording quality as a covariate.

## Limits

- Estimates from a model trained on simulated rooms and noise, not measurements with a calibrated microphone.
- SNR and C50 are least reliable where no speech is present.

## Choosing a backend

The execution profile picks the backend: by default the first listed that serves the model.

| Backend | Pick it when | Runs in | Devices | GPU memory | Commercial use |
|---|---|---|---|---|---|
| `brouhaha` | Brouhaha, in its own environment; the model is gated on the Hub. | own env `brouhaha` | cuda, cpu | - | yes |

Models:

| Model | Backends | Licence | Commercial use | Gated | Longest input | Default |
|---|---|---|---|---|---|---|
| `pyannote/brouhaha` | brouhaha | LicenseRef-openrail | unknown | yes | - | yes |

## Example

```python
from huggingface_hub import hf_hub_download

import senselab as sl

audio = hf_hub_download("sensein/senselab-examples", "audio/read_speech_noisy.flac", repo_type="dataset", revision="427e01a65937e8b0996a038afb9178a8ea3b8332")
result = sl.audio.scene_quality(audio)
frames = result.outputs["frames"]
```

## API details

Estimate the speech activity, signal-to-noise ratio and room clarity of mono audio, frame by frame.

The `frames` are `Intervals`, a row per model frame and the columns `vad` (probability), `snr` (dB) and `c50` (dB).

`senselab.audio.scene_quality(...)` runs the task once. `senselab.audio.SceneQuality(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "audio.scene_quality", "inputs": {"audio": "<path>"}, "params": {}, "model": "pyannote/brouhaha@c93c9b537732dd50c28c0366c73f560c3a7aeb02", "backend_params": {}}`.

Inputs:

| Port | Type | Given as |
|---|---|---|
| `audio` | `Audio` | a path to a local file, read when the call runs, or the Audio object |

Params. Base for a task's params.

No params.

Backends in detail:

| Backend | Version | Code licence | Copyleft | Supports |
|---|---|---|---|---|
| `brouhaha` | 2 | (Apache-2.0) AND (Apache-2.0 AND MIT) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-2-Clause) AND (BSD-3-Clause) AND (ISC) AND (MIT) AND (MIT-0) AND (MIT-CMU) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) AND (mit) | weak | every value |

Machine-readable: [audio.scene_quality.json](audio.scene_quality.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
