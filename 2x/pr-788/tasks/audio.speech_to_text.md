# `audio.speech_to_text`

What was said: the text, divided into segments and, by default, words, each with its start and end time. Some backends add a per-word confidence.

Helps answer: [What was said, and when?](../index.html#what-was-said), [How is the speech produced: rate, pauses, articulation?](../index.html#speech-rate-and-pauses)

## What you get

### `transcript` (Transcript)

What was said: the text, divided into segments and, by default, words, each with its start and end time. Some backends add a per-word confidence.

- **Units:** Text; each segment and word has a span, `start_ns`/`end_ns`, integer nanoseconds from the start of the recording.
- **Time resolution:** Word times on the model's timestamp grid (20 ms for Whisper models); the grid is recorded on the output.
- **Stored as:** `time_step_ns` (ns), `start_ns` (ns), `end_ns` (ns)



## What it is used for

Transcripts feed language measures (word counts, vocabulary, content), word-level timing for speaking and pause measures, and the private-information pipeline.

## Limits

- Accuracy falls with noise, overlapping talkers, distant microphones and accents or ages unlike the model's training data; check a sample by hand before relying on it.
- Most models tidy speech: they drop fillers, repetitions and false starts. Use `crisperwhisper` when disfluencies matter.
- Disordered, child or very slow speech is transcribed less accurately.
- Whisper models can produce fluent text during silence or noise; check transcripts of quiet stretches.

## Choosing a backend

The execution profile picks the backend: by default the first listed that serves the model.

| Backend | Pick it when | Runs in | Devices | GPU memory | Commercial use |
|---|---|---|---|---|---|
| `transformers` | Whisper large-v3 turbo, the default: many languages, runs in your own Python. | this Python | cuda, cpu | - | yes |
| `crisperwhisper` | Verbatim transcription that keeps fillers (um, uh) and repetitions, with word times. | own env `crisperwhisper` | cuda, mps, cpu | - | unknown |
| `qwen-asr` | Qwen3-ASR, multilingual, with word times from the Qwen3 aligner; also serves a child-speech fine-tune. | own env `qwen-asr` | cuda, cpu | - | yes |
| `canary-qwen` | NVIDIA Canary-Qwen 2.5B: English only, inputs up to 40 s, text without word times. | own env `nemo` | cuda, cpu | - | yes |

Models:

| Model | Backends | Licence | Commercial use | Gated | Longest input | Default |
|---|---|---|---|---|---|---|
| `openai/whisper-large-v3-turbo` | transformers | MIT | yes | no | - | yes |
| `nyralabs/CrisperWhisper2.0_turbo` | crisperwhisper | LicenseRef-nyra-health-non-commercial-research | no | no | - |  |
| `nvidia/canary-qwen-2.5b` | canary-qwen | CC-BY-4.0 AND Apache-2.0 | yes | no | 40 s |  |
| `Qwen/Qwen3-ASR-1.7B` | qwen-asr | Apache-2.0 | yes | no | 120 s |  |
| `drivendata/pasketti-word` | qwen-asr | LicenseRef-bigcode-openrail-m | unknown | no | 120 s |  |

## Example

```python
from huggingface_hub import hf_hub_download

import senselab as sl

audio = hf_hub_download("sensein/senselab-examples", "audio/read_speech.flac", repo_type="dataset", revision="427e01a65937e8b0996a038afb9178a8ea3b8332")
result = sl.audio.speech_to_text(audio)
transcript = result.outputs["transcript"]
```

## API details

Transcribe mono speech to a `Transcript`: segments, each dividing into words when `timestamps` is `word`.

`senselab.audio.speech_to_text(...)` runs the task once. `senselab.audio.SpeechToText(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "audio.speech_to_text", "inputs": {"audio": "<path>"}, "params": {}, "model": "openai/whisper-large-v3-turbo@41f01f3fe87f28c78e2fbf8b568835947dd65ed9", "backend_params": {}}`.

Inputs:

| Port | Type | Given as |
|---|---|---|
| `audio` | `Audio` | a path to a local file, read when the call runs, or the Audio object |

Params. Params of `audio.speech_to_text`: `language` an ISO 639-1 code (None: detect), `timestamps` the finest level.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `language` | string or null | `null` |  |
| `timestamps` | `"word"` or `"segment"` or `"none"` | `"word"` |  |

Backends in detail:

| Backend | Version | Code licence | Copyleft | Supports |
|---|---|---|---|---|
| `transformers` | 7 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |
| `crisperwhisper` | 3 | (Apache-2.0) AND (Apache-2.0 AND CNRI-Python) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (ISC) AND (LGPL-2.1-or-later) AND (LicenseRef-NVIDIA-Proprietary) AND (MIT) AND (MIT-0) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |
| `qwen-asr` | 4 | (Apache-2.0) AND (Apache-2.0 AND CNRI-Python) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-2-Clause) AND (BSD-2-Clause AND Apache-2.0 WITH LLVM-exception) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (GPL-3.0-only) AND (ISC) AND (LGPL-2.1-or-later) AND (MIT) AND (MIT-0) AND (MIT-CMU) AND (MPL-2.0) AND (MPL-2.0 AND (Apache-2.0 OR MIT)) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | strong | `language`: None, 'zh', 'en', 'ar', 'de', 'fr', 'es', 'pt', 'id', 'it', 'ko', 'ru', 'th', 'vi', 'ja', 'tr', 'hi', 'ms', 'nl', 'sv', 'da', 'fi', 'pl', 'cs', 'fa', 'el', 'ro', 'hu', 'mk' |
| `canary-qwen` | 1 | (Apache-2.0) AND (Apache-2.0 AND CNRI-Python) AND (Apache-2.0 AND MIT) AND (BSD-2-Clause) AND (BSD-2-Clause AND Apache-2.0 WITH LLVM-exception) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (GPL-2.0-or-later OR LicenseRef-Artistic-1.0) AND (ISC) AND (LGPL-2.1-or-later) AND (LicenseRef-public-domain) AND (MIT) AND (MIT-0) AND (MIT-CMU) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | `language`: None, 'en' |

Params of the `transformers` backend, given as `backend_params={"transformers": {...}}`:

| Param | Type | Default | Meaning |
|---|---|---|---|
| `max_new_tokens` | integer (minimum 1) | `128` |  |
| `chunk_length_s` | integer (minimum 1) | `30` |  |
| `batch_size` | integer (minimum 1) or null | `null` |  |

Params of the `crisperwhisper` backend, given as `backend_params={"crisperwhisper": {...}}`:

| Param | Type | Default | Meaning |
|---|---|---|---|
| `engine` | `"ct2"` or `"transformers"` | `"transformers"` |  |
| `max_new_tokens` | integer (minimum 1) | `256` |  |
| `confidence` | boolean | `true` |  |

Params of the `qwen-asr` backend, given as `backend_params={"qwen-asr": {...}}`:

| Param | Type | Default | Meaning |
|---|---|---|---|
| `max_new_tokens` | integer (minimum 1) | `512` |  |

Params of the `canary-qwen` backend, given as `backend_params={"canary-qwen": {...}}`:

| Param | Type | Default | Meaning |
|---|---|---|---|
| `max_new_tokens` | integer (minimum 1) | `512` |  |

Machine-readable: [audio.speech_to_text.json](audio.speech_to_text.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
