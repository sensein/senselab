# `audio.speech_to_text`

What was said: the text, divided into segments and, by default, words, each with its start and end time. `transformers` and `crisperwhisper` add a confidence to the words, the probability that the model gave the text. It is missing where a word cannot be matched to it; with `transformers` the result counts those. With `transformers`, a transcript of one segment also carries `no_speech_prob` and `token_entropy` on that segment. `no_speech_prob` is the model's probability that the segment holds no speech: the share of the no-speech token right after the start token, before the first word, the least over the pieces of a longer recording. `openai/whisper-large-v3-turbo` gave 0 for silence and for noise too, so with it the number says nothing; `openai/whisper-tiny` gave 0.94 for silence, 0.68 for noise, and 0.06 for speech. `token_entropy` is the mean, over the text tokens, without time or other control tokens, of all pieces, of each token's entropy in nats. Neither is given per word, nor on any segment of a transcript with several, nor by other backends: it is missing, not guessed. Empty text has no segment, so no `no_speech_prob`.

**Helps answer:** [What was said, and when?](../questions/what-was-said/index.html), [How is the speech produced: rate, pauses, articulation?](../questions/speech-rate-and-pauses/index.html)

**Used for:** Transcripts feed language measures (word counts, vocabulary, content), word-level timing for speaking and pause measures, and the private-information pipeline.

<div class="glance" markdown="1">

- **Runs on:** CPU, NVIDIA GPU, Apple GPU
- **Default model:** `openai/whisper-large-v3-turbo`, MIT, no sign-up; commercial use: yes
- **Refused until you allow it:** `nyralabs/CrisperWhisper2.0_turbo`, `drivendata/pasketti-word` ([why and how](../concepts.html#licenses))
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-audio-speech-to-text)

</div>

## What you get

### `transcript` (Transcript)

- **Units:** Text; each segment and word has a span, `start_ns`/`end_ns`, integer nanoseconds from the start of the recording.
- **Time resolution:** Word times on the model's timestamp grid (20 ms for Whisper models); the grid is recorded on the output.
- **Stored as:** `time_step_ns` (ns), `start_ns` (ns), `end_ns` (ns)

## Example

```python
from huggingface_hub import hf_hub_download

import senselab as sl

audio = hf_hub_download("sensein/senselab-examples", "audio/read_speech.flac", repo_type="dataset", revision="427e01a65937e8b0996a038afb9178a8ea3b8332")
result = sl.audio.speech_to_text(audio)
transcript = result.outputs["transcript"]
```

## Limits and accuracy

- `qwen-asr` keeps what it writes, repeats that the model made up too. Its backend param `cut_repeats=True` cuts 20 or more copies on end to one, which also shortens real repeats, as in stuttering and syllable tasks. `crisperwhisper` cuts only where its text would otherwise run into `max_new_tokens`, from 40 copies on (`copies_to_cut`); a text that ends by itself keeps all of them. Its `cut_repeats=False` turns the cut off: a recording on which it writes one syllable on and on until the limit is then refused, unless `accept_cut_off=True`. `crisperwhisper` also decodes slow speech a second time, unless `decode_again=False`. The run counts the repeats removed and the windows decoded again, and says where, in the provenance (`senselab:validation`). A model can also leave out repeats by itself, which nothing counts. Children and people who stutter were not tested.
- Takes mono 16 kHz audio; convert other recordings first with `signal.channels` and `signal.resample`.
- Accuracy falls with noise, overlapping talkers, distant microphones and accents or ages unlike the model's training data; check a sample by hand before relying on it.
- Most models tidy speech: they drop fillers, repetitions and false starts. Use `crisperwhisper` when disfluencies matter.
- Disordered, child or very slow speech is transcribed less accurately.
- Whisper models can produce fluent text during silence or noise; check transcripts of quiet stretches.
- `transformers` hears 30 seconds at once. It cuts a longer recording into pieces that do not overlap, each at the quietest place of its last `cut_within_s` seconds (5 when not given). Where nobody pauses in them, a word can be cut in two and heard wrongly. Each piece has one language: where a recording changes from one language to another inside a piece, one of the two can be missing.
- With `transformers` the run warns when times cannot be right: a segment too short for its text or out of order with the one beside it, or more than 5 seconds as loud as speech in no segment. It names the recordings, and `senselab.doubtful.doubtful_times(results)` gives the places. The other backends do not check this.
- With `transformers` and `crisperwhisper` a recording fails when 30 seconds of it need more text than the model may write (`max_new_tokens`), as the rest would be missing. It happens in languages with many tokens a word, such as Hindi and Telugu, and when the model repeats a phrase. The backend param `accept_cut_off` returns the transcript as it is, and `results.reply_notes` counts the windows that were cut off.
- With `transformers` at `word` and `segment`, and with `crisperwhisper` at `word`, a start or end the model did not report is filled in by senselab. `results.reply_notes` counts how many starts and ends were filled in, as `filled_in_starts` and `filled_in_ends`; the times themselves do not change.
- With no `language` the model detects it and the transcript holds it; `und` means it could not be told, or more than one was heard. Give `language` for recordings of a few words, for children and for disordered speech, and when a recording is cut into short pieces: one piece heard in another language makes the joined transcript `und`. `canary-qwen` cannot detect: the run says it took English.
- Measured with Whisper on English sentences of 2 to 10 seconds read by children, native speakers of Mandarin: the language was left open in 219 of 832 and wrong in 21; with a child's sentences joined to 1 to 2 minutes it was left open in 1 of 104 and never wrong. Disordered speech and children who are native speakers of English were not tried, so give `language` when you know it.
- On cuda, `transformers`, `qwen-asr` and `canary-qwen` may not be reproducible: another run may answer the same input differently, by how much is not known.
- On mps, `crisperwhisper` may not be reproducible: another run may answer the same input differently, by how much is not known.
- `results.reply_notes` counts what was left out of the model's replies, or changed in them: `cut_off_windows`, windows whose text ended at `max_new_tokens`, so the rest is missing; `filled_in_starts`, starts the model did not report, filled in by senselab; `filled_in_ends`, ends the model did not report, filled in by senselab.

<a id="choosing-a-backend"></a>

## Choosing a model

**The default model.** A default model is chosen because most people can use it, not for best performance. Why this one: Its license is MIT, it needs no sign-up, and it runs on a CPU or an NVIDIA GPU. No more accurate model is recorded here. [How to choose another](../concepts.html#default-models).

Name a model as `model=sl.audio.speech_to_text.models.<name>`, or give its id and commit as the last column of the table below writes it; `print(sl.audio.speech_to_text.models)` shows the table in short. The model picks the backend: among backends that serve the model, the first listed runs, unless the execution profile's `stack_preferences` name another ([Concepts](../concepts.html#choosing-a-backend)).

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `transformers` | Whisper large-v3 turbo, the default: many languages, runs in your own Python. | this Python | cuda, cpu | not declared | yes | yes |
| `crisperwhisper` | Verbatim transcription that keeps fillers (um, uh) and repetitions, with word times; its model is not for commercial use. | own env `crisperwhisper` | cuda, mps, cpu | not declared | unknown | no |
| `qwen-asr` | Qwen3-ASR, multilingual, with word times from the Qwen3 aligner; also serves a child-speech fine-tune for English. | own env `qwen-asr` | cuda, cpu | not declared | yes | unknown, yes |
| `canary-qwen` (stack `nemo`) | NVIDIA Canary-Qwen 2.5B: English only, inputs up to 40 s, text without word times. | own env `nemo` | cuda, cpu | not declared | yes | yes |

Models:

| Name | Default | License | Commercial use | Runs by default | Sign-up | GPU | What it gives | Longest input | Backends | Model |
|---|---|---|---|---|---|---|---|---|---|---|
| `WhisperLargeV3Turbo` | yes | MIT | yes | yes | no | optional | text in many languages, with times | - | transformers | `openai/whisper-large-v3-turbo@41f01f3fe87f28c78e2fbf8b568835947dd65ed9` |
| `CrisperWhisper2Turbo` |  | LicenseRef-nyra-health-non-commercial-research | no | refused until you allow it | no | optional | verbatim text that keeps fillers and repetitions, with word times | - | crisperwhisper | `nyralabs/CrisperWhisper2.0_turbo@de0369c8a68025b7f6e86387b6eb5a3b369787c8` |
| `CanaryQwen` |  | CC-BY-4.0 AND Apache-2.0 | yes | yes | no | optional | English text without word times, from at most 40 s | 40 s | canary-qwen | `nvidia/canary-qwen-2.5b@b1469e1bba1cfe140205529c79c434ca47180960` |
| `Qwen3ASR` |  | Apache-2.0 | yes | yes | no | optional | text in many languages, with word times | 120 s | qwen-asr | `Qwen/Qwen3-ASR-1.7B@7278e1e70fe206f11671096ffdd38061171dd6e5` |
| `PaskettiWord` |  | LicenseRef-bigcode-openrail-m | unknown | refused until you allow it | no | optional | English text of children's speech, with word times | 120 s | qwen-asr | `drivendata/pasketti-word@7756647568342982e5f9777f1c34fdcd5fa59866` |

Models a backend loads by itself, which a call does not name:

| Model | Backend | Role | Loaded for | License | Commercial use |
|---|---|---|---|---|---|
| `Qwen/Qwen3-ForcedAligner-0.6B@c7cbfc2048c462b0d63a45797104fc9db3ad62b7` | qwen-asr | aligner | `timestamps`: 'word', 'segment' | Apache-2.0 | yes |
| `package:nagisa==0.2.11/nagisa/data/nagisa_v001.model#sha256=9db9abc06a927c56e18af8d485e20a14908138752be459a83f0dc7ac85368c1b` | qwen-asr | japanese_splitter | every call | MIT | yes |
| `Qwen/Qwen3-1.7B@70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` | canary-qwen | tokenizer | every call | Apache-2.0 | yes |

Refused until you allow it, for its license: `nyralabs/CrisperWhisper2.0_turbo`, `drivendata/pasketti-word`. [Licenses](../concepts.html#licenses) says why and how.

<a id="api-details"></a>

## Settings and programming details

Transcribe mono speech to a `Transcript`: segments, each dividing into words when `timestamps` is `word`.

`senselab.audio.speech_to_text(...)` runs the task once. `senselab.audio.SpeechToText(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "audio.speech_to_text", "inputs": {"audio": "<path>"}, "params": {}, "model": "openai/whisper-large-v3-turbo@41f01f3fe87f28c78e2fbf8b568835947dd65ed9", "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `audio` | `Audio` | The speech to transcribe, one channel. Give a path to a local file, read when the call runs, or the Audio object. |

### Settings

Params of `audio.speech_to_text`.

The transcript holds the language, given or detected, or `und` when it could not be told or parts of the recording
are in different ones.
A model that cannot detect one leaves it out.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `language` | string or null | `null` | The language spoken: a code such as `en`, or its English name; of `en-US` only `en` counts. None: the model detects it; `canary-qwen` assumes English. |
| `timestamps` | `"word"` or `"segment"` or `"none"` | `"word"` | The finest level that has times: each word, each segment, or none. `canary-qwen` gives no times. |

### Settings of one backend

Params of the `transformers` backend, given as `backend_params={"transformers": {...}}`:

| Param | Type | Default | Meaning |
|---|---|---|---|
| `max_new_tokens` | integer (minimum 1, maximum 444) | `444` | The most tokens generated for a piece. |
| `accept_cut_off` | boolean | `false` | Whether to return a transcript that lost text at `max_new_tokens`, which is refused otherwise. The run records how many windows were cut off, and where. Do not mask private speech from such a transcript. |
| `cut_within_s` | number (minimum 0, maximum 15.0) | `5.0` | How much of the end of 30 s, in seconds, is searched for the quietest place to cut a recording that is longer than the model hears at once. 0 cuts every 30 s, also inside a word. |
| `batch_size` | integer (minimum 1) or null | `null` | The pieces run at once. None: as many as the request has recordings. |
| `min_language_probability` | number (minimum 0, maximum 1) | `0.8` | Least probability at which the language detected in 30 s of a recording counts, when the call gives no `language`. A recording is `und` when none counts, or when they differ. |

Params of the `crisperwhisper` backend, given as `backend_params={"crisperwhisper": {...}}`:

| Param | Type | Default | Meaning |
|---|---|---|---|
| `engine` | `"ct2"` or `"transformers"` | `"transformers"` | What runs the model: `transformers`, or `ct2` (CTranslate2). |
| `max_new_tokens` | integer (minimum 1, maximum 439) | `256` | The most tokens generated for a window of 30 s. |
| `accept_cut_off` | boolean | `false` | Whether to return a transcript that lost text at `max_new_tokens`, which is refused otherwise. The run records how many windows were cut off, and where. Do not mask private speech from such a transcript. |
| `confidence` | boolean | `true` | Give each word a confidence. False saves the time that takes and gives none. |
| `cut_repeats` | boolean | `true` | Whether a text that reaches `max_new_tokens` by repeating one piece is cut to one copy of it, and what follows in the window of 30 s written anew. A text that ends by itself is never cut. False refuses such a recording, as any that reaches the limit, unless `accept_cut_off` is True. The run counts the copies removed, and where. After a cut the model can write parts of words that nobody said. |
| `copies_to_cut` | integer (minimum 2) | `40` | How many copies of a piece on end start the cut of `cut_repeats`. |
| `decode_again` | boolean | `true` | Whether a window of 30 s is decoded again when its text seems too short: under 0.5 words per second of at least 5 s of speech, or an end before the speech ends. The first case draws words at random, from a fixed seed. False keeps the first text. The run counts the windows whose text is from a second decode. |
| `min_language_probability` | number (minimum 0, maximum 1) | `0.8` | Least probability at which the language detected in 30 s of a recording counts, when the call gives no `language`. A recording is `und` when none counts, or when they differ. |

Params of the `qwen-asr` backend, given as `backend_params={"qwen-asr": {...}}`:

| Param | Type | Default | Meaning |
|---|---|---|---|
| `max_new_tokens` | integer (minimum 1) | `512` | The most tokens generated. A recording that needs more is refused. |
| `cut_repeats` | boolean | `false` | Whether text the model writes 20 times or more on end, a piece of up to 20 characters, is cut to one copy. False keeps every repeat, those a speaker said and those the model made up. With True, the run counts the copies removed, and where. |

Params of the `canary-qwen` backend, given as `backend_params={"canary-qwen": {...}}`:

| Param | Type | Default | Meaning |
|---|---|---|---|
| `max_new_tokens` | integer (minimum 1) | `512` | The most tokens generated. A recording that needs more is refused. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `transformers` | 14 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |
| `crisperwhisper` | 7 | (Apache-2.0) AND (Apache-2.0 AND CNRI-Python) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (ISC) AND (LGPL-2.1-or-later) AND (LicenseRef-NVIDIA-Proprietary) AND (MIT) AND (MIT-0) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |
| `qwen-asr` | 7 | (Apache-2.0) AND (Apache-2.0 AND CNRI-Python) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-2-Clause) AND (BSD-2-Clause AND Apache-2.0 WITH LLVM-exception) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (GPL-3.0-only) AND (ISC) AND (LGPL-2.1-or-later) AND (MIT) AND (MIT-0) AND (MIT-CMU) AND (MPL-2.0) AND (MPL-2.0 AND (Apache-2.0 OR MIT)) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | strong | `language`: None, 'zh', 'en', 'ar', 'de', 'fr', 'es', 'pt', 'id', 'it', 'ko', 'ru', 'th', 'vi', 'ja', 'tr', 'hi', 'ms', 'nl', 'sv', 'da', 'fi', 'pl', 'cs', 'fa', 'el', 'ro', 'hu', 'mk' |
| `canary-qwen` | 2 | (Apache-2.0) AND (Apache-2.0 AND CNRI-Python) AND (Apache-2.0 AND MIT) AND (BSD-2-Clause) AND (BSD-2-Clause AND Apache-2.0 WITH LLVM-exception) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (GPL-2.0-or-later OR LicenseRef-Artistic-1.0) AND (ISC) AND (LGPL-2.1-or-later) AND (LicenseRef-public-domain) AND (MIT) AND (MIT-0) AND (MIT-CMU) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | `language`: None, 'en' |

### Machine-readable

[audio.speech_to_text.json](audio.speech_to_text.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.

### What the record of a result counts

- The result's record, under `senselab:validation`, counts: `doubtful_times`, places where a time cannot be right, of the three kinds that follow; `crowded_segments`, segments too short for their text; `unordered_segments`, segments out of order with the one beside them; `speech_outside_segments`, stretches of speech that are in no segment.
