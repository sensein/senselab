# `audio.classify`

A score per label of the model, window by window: sound events for AudioSet models, emotion categories for the emotion model. With the default `transformers` activation (softmax) the scores of a window are shares that sum to 1 across labels, so a small score can still rank high; `function_to_apply` selects `sigmoid` (each label from 0 to 1 on its own) or `none` (raw logits).

**Helps answer:** [What emotion or affect is expressed?](../questions/emotion-and-affect/index.html), [How good is the recording?](../questions/recording-quality/index.html), [What is in the video, and when do events happen?](../questions/events-in-video/index.html)

**Used for:** Finding music, laughter, crying or background events; screening recordings for non-speech content; categorical speech emotion scores as an exploratory measure.

<div class="glance" markdown="1">

- **Runs on:** CPU, NVIDIA GPU
- **Default model:** `MIT/ast-finetuned-audioset-10-10-0.4593`, BSD-3-Clause, no sign-up; commercial use: yes
- **Refused until you allow it:** `superb/wav2vec2-base-superb-er` ([why and how](../concepts.html#licenses))
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-audio-classify)

</div>

## What you get

### `scores` (Intervals)

- **Units:** Softmax shares or sigmoid scores from 0 to 1, or unbounded logits under `none`; one column per label. Windows are `start_ns`/`end_ns`, integer nanoseconds.
- **Time resolution:** One row per window. With `win_length_s`, windows of that length every `hop_length_s` (half the window when not given); without it, tiling windows of the model's longest input (about 10 s for AST), or one window over the recording for a model with no limit. YAMNet scores 0.96 s frames every 0.48 s.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

## Example

```python
from huggingface_hub import hf_hub_download

import senselab as sl

audio = hf_hub_download("sensein/senselab-examples", "audio/read_speech_noisy.flac", repo_type="dataset", revision="427e01a65937e8b0996a038afb9178a8ea3b8332")
result = sl.audio.classify(audio)
scores = result.outputs["scores"]
```

## Limits and accuracy

- Takes mono 16 kHz audio; convert other recordings first with `signal.channels` and `signal.resample`.
- The emotion model is trained on acted English speech in a few categories; its scores are not validated as measures of a person's mood or of any clinical state.
- Scores are model outputs, not calibrated probabilities across models.
- The AudioSet model takes at most about 10 s per window.

<a id="choosing-a-backend"></a>

## Choosing a model

**The default model.** A default model is chosen because most people can use it, not for best performance. Why this one: Its license is BSD-3-Clause, it needs no sign-up, and it runs on a CPU or an NVIDIA GPU. No more accurate model is recorded here. [How to choose another](../concepts.html#default-models).

Name a model as `model=sl.audio.classify.models.<name>`, or give its id and commit as the last column of the table below writes it; `print(sl.audio.classify.models)` shows the table in short. The model picks the backend: among backends that serve the model, the first listed runs, unless the execution profile's `stack_preferences` name another ([Concepts](../concepts.html#choosing-a-backend)).

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `transformers` | AST over the 527 AudioSet labels, the default; also the wav2vec 2.0 emotion model (neutral, happy, angry, sad). | this Python | cuda, cpu | not declared | yes | yes |
| `yamnet` (stack `tensorflow`) | Google's YAMNet over the 521 AudioSet labels, in its own TensorFlow environment; CPU only. | own env `yamnet` | cpu | - | yes | yes |

Models:

| Name | Default | License | Commercial use | Runs by default | Sign-up | GPU | What it gives | Longest input | Backends | Model |
|---|---|---|---|---|---|---|---|---|---|---|
| `AST` | yes | BSD-3-Clause | yes | yes | no | optional | scores of the 527 sound labels of AudioSet | 10.255 s | transformers | `MIT/ast-finetuned-audioset-10-10-0.4593@f826b80d28226b62986cc218e5cec390b1096902` |
| `Wav2Vec2Emotion` |  | Apache-2.0; its card names the training data IEMOCAP, whose release form allows internal research only and no commercial use (https://sail.usc.edu/iemocap/Data_Release_Form_IEMOCAP.pdf) | yes | refused until you allow it | no | optional | scores of four emotions in a voice (neutral, happy, angry, sad) | - | transformers | `superb/wav2vec2-base-superb-er@441a7599c3b22107314dcbd9166621c5c83f2cc5` |
| `YAMNet` |  | Apache-2.0 | yes | yes | no | not used | scores of 521 sound labels of AudioSet | - | yamnet | `jh4574/yamnet@da4cc123b28e38ceaf2e23d645d8c77bb3e29ff7` |

Refused until you allow it, for its license: `superb/wav2vec2-base-superb-er`. [Licenses](../concepts.html#licenses) says why and how.

<a id="api-details"></a>

## Settings and programming details

Score mono speech against a model's labels: one `Intervals` row per window, a column per label.

`senselab.audio.classify(...)` runs the task once. `senselab.audio.Classify(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "audio.classify", "inputs": {"audio": "<path>"}, "params": {}, "model": "MIT/ast-finetuned-audioset-10-10-0.4593@f826b80d28226b62986cc218e5cec390b1096902", "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `audio` | `Audio` | The recording to score, one channel. Give a path to a local file, read when the call runs, or the Audio object. |

### Settings

Params of `audio.classify`: windows of `win_length_s` every `hop_length_s`; none scores the whole audio.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `win_length_s` | number (exclusiveMinimum 0) or null | `null` | Window length in seconds, at most the model's maximum input (10.255 s for the default AST model). None: windows of the model's maximum input, tiling the audio, or the whole audio as one window for a model with no limit. |
| `hop_length_s` | number (exclusiveMinimum 0) or null | `null` | Seconds between window starts; None is half of `win_length_s`. |

### Settings of one backend

Params of the `transformers` backend, given as `backend_params={"transformers": {...}}`:

| Param | Type | Default | Meaning |
|---|---|---|---|
| `function_to_apply` | `"softmax"` or `"sigmoid"` or `"none"` | `"softmax"` | How the model's numbers become scores: `softmax` (they sum to 1 over the labels), `sigmoid` (each label on its own, 0 to 1), or `none` (as the model gives them). |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `transformers` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |
| `yamnet` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | `win_length_s`: None; `hop_length_s`: None |

### Machine-readable

[audio.classify.json](audio.classify.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
