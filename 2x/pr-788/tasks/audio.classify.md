# `audio.classify`

A score per label of the model, window by window: sound events for AudioSet models, emotion categories for the emotion model. With the default `transformers` activation (softmax) the scores of a window are shares that sum to 1 across labels, so a small score can still rank high; `function_to_apply` selects `sigmoid` (each label from 0 to 1 on its own) or `none` (raw logits).

Helps answer: [What emotion or affect is expressed?](../index.html#emotion-and-affect), [How good is the recording?](../index.html#recording-quality), [What is in the video, and when do events happen?](../index.html#events-in-video)

## What you get

### `scores` (Intervals)

A score per label of the model, window by window: sound events for AudioSet models, emotion categories for the emotion model. With the default `transformers` activation (softmax) the scores of a window are shares that sum to 1 across labels, so a small score can still rank high; `function_to_apply` selects `sigmoid` (each label from 0 to 1 on its own) or `none` (raw logits).

- **Units:** Softmax shares or sigmoid scores from 0 to 1, or unbounded logits under `none`; one column per label. Windows are `start_ns`/`end_ns`, integer nanoseconds.
- **Time resolution:** One row per window. With `win_length_s`, windows of that length every `hop_length_s` (half the window when not given); without it, tiling windows of the model's longest input (about 10 s for AST), or one window over the recording for a model with no limit. YAMNet scores 0.96 s frames every 0.48 s.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)



## What it is used for

Finding music, laughter, crying or background events; screening recordings for non-speech content; categorical speech emotion scores as an exploratory measure.

## Limits

- Emotion models are trained on acted speech in a few categories; their scores are not validated as measures of a person's mood or of any clinical state.
- Scores are model outputs, not calibrated probabilities across models.
- The AudioSet model takes at most about 10 s per window.

## Choosing a backend

The execution profile picks the backend: by default the first listed that serves the model.

| Backend | Pick it when | Runs in | Devices | GPU memory | Commercial use |
|---|---|---|---|---|---|
| `transformers` | AST over the 527 AudioSet labels, the default; also the wav2vec 2.0 emotion model (neutral, happy, angry, sad). | this Python | cuda, cpu | - | yes |
| `yamnet` | Google's YAMNet over the 521 AudioSet labels, in its own TensorFlow environment; CPU only. | own env `yamnet` | cpu | - | yes |

Models:

| Model | Backends | Licence | Commercial use | Gated | Longest input | Default |
|---|---|---|---|---|---|---|
| `MIT/ast-finetuned-audioset-10-10-0.4593` | transformers | BSD-3-Clause | yes | no | 10.255 s | yes |
| `superb/wav2vec2-base-superb-er` | transformers | Apache-2.0 | yes | no | - |  |
| `jh4574/yamnet` | yamnet | Apache-2.0 | yes | no | - |  |

## Example

```python
from huggingface_hub import hf_hub_download

import senselab as sl

audio = hf_hub_download("sensein/senselab-examples", "audio/read_speech_noisy.flac", repo_type="dataset", revision="427e01a65937e8b0996a038afb9178a8ea3b8332")
result = sl.audio.classify(audio)
scores = result.outputs["scores"]
```

## API details

Score mono speech against a model's labels: one `Intervals` row per window, a column per label.

`senselab.audio.classify(...)` runs the task once. `senselab.audio.Classify(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "audio.classify", "inputs": {"audio": "<path>"}, "params": {}, "model": "MIT/ast-finetuned-audioset-10-10-0.4593@f826b80d28226b62986cc218e5cec390b1096902", "backend_params": {}}`.

Inputs:

| Port | Type | Given as |
|---|---|---|
| `audio` | `Audio` | a path to a local file, read when the call runs, or the Audio object |

Params. Params of `audio.classify`: windows of `win_length_s` every `hop_length_s`; none scores the whole audio.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `win_length_s` | number (exclusiveMinimum 0) or null | `null` | Window length in seconds, at most the model's maximum input (10.255 s for the default AST model). None: windows of the model's maximum input, tiling the audio, or the whole audio as one window for a model with no limit. |
| `hop_length_s` | number (exclusiveMinimum 0) or null | `null` | Seconds between window starts; None is half of `win_length_s`. |

Backends in detail:

| Backend | Version | Code licence | Copyleft | Supports |
|---|---|---|---|---|
| `transformers` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |
| `yamnet` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | `win_length_s`: None; `hop_length_s`: None |

Params of the `transformers` backend, given as `backend_params={"transformers": {...}}`:

| Param | Type | Default | Meaning |
|---|---|---|---|
| `function_to_apply` | `"softmax"` or `"sigmoid"` or `"none"` | `"softmax"` |  |

Machine-readable: [audio.classify.json](audio.classify.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
