# `audio.align`

The same words, each placed where it is spoken in the audio.

**Helps answer:** [What was said, and when?](../questions/what-was-said/index.html), [How is the speech produced: rate, pauses, articulation?](../questions/speech-rate-and-pauses/index.html)

**Used for:** Word times precise enough for pause and speaking-rate measures, for cutting words out of a recording and for word-precise redaction.

<div class="glance" markdown="1">

- **Runs on:** CPU, NVIDIA GPU
- **Default model:** none, so name one
- **Refused until you allow it:** `facebook/mms-1b-all`, `drivendata/pasketti-phonetic` ([why and how](../concepts.html#licenses))
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-audio-align)

</div>

## What you get

### `transcript` (Transcript)

- **Units:** Text; each word has a span, `start_ns`/`end_ns`, integer nanoseconds on the audio's clock.
- **Time resolution:** The aligner's grid: 80 ms for `qwen-aligner`, one CTC frame (20 ms) for `mms`.
- **Stored as:** `time_step_ns` (ns), `start_ns` (ns), `end_ns` (ns)

## Example

```python
import senselab as sl

result = sl.audio.align("path/to/audio", transcript)  # transcript: values an earlier call returned
transcript = result.outputs["transcript"]
```

## Limits and accuracy

- Takes mono 16 kHz audio; convert other recordings first with `signal.channels` and `signal.resample`.
- The transcript must match what was said; words that were not spoken are placed anyway.
- Each segment is placed within its own span, so a wrong segment span gives wrong word times.
- With no `language` the transcript's is used, and English, which the run says, when it names none. A transcript with words whose language is `und` is refused until `language` is given, and one with words in a language the backend does not take always is.
- A transcript without words (no segment or, for `qwen-aligner` and `mms`, only segments without a word) gives an empty transcript, whatever its language, and a note that says so.
- `qwen-aligner` can give words times that are out of order. Those are changed to fit the words around them and can be wrong: in meetings at a table microphone 4 % of the words had such a time, and 15 % of these were wholly outside it by more than 0.3 seconds. A note of the run, `changed_times`, counts them and says where they are. Another 14 % of the words were left with no length and so have no time (0.2 % in read English).
- `qwen-aligner` gave no time to 34 % of the words of those meetings, and to 2 % of read English: those of no length, some words beside them, and those across the edge of their segment.
- `pasketti-phonetic` listens inside segments: with no segment at all it hears nothing, even when there is speech.
- Words of `mms` start late and end early. In read English the start is 60 ms late at the median and more than 180 ms in 1 % of words; the end is 40 ms early, and more than 210 ms in 1 %. Before a pause of half a second or more the end is 90 ms early at the median, more than 180 ms in 5 % and 220 ms in 1 %. Leave padding when you cut words out; for redaction, see the limits of `audio.redact`.
- In meetings, 18 % of the words of `mms` end more than 0.2 seconds from the reference with a headset and 19 % with a table microphone; in version 5 it was 5 and 11 %. The reference partly explains this: it has no gap between words shorter than 0.4 seconds.
- Pauses from `mms` are 0.18 seconds too long at the median in read English, 1.0 to 1.3 times their length for pauses of half a second or more. Shorter gaps can thus count as pauses: at 0.2 seconds, the default of `pause_s` in `text.turns` and `silent_pause_s` in `text.disfluencies`, twice as many as there are. Raise these limits, or measure pauses from the sound.
- A word that is not in the sound gets a time all the same. A `confidence` near 0 marks words that may not have been said or are in the wrong place; no limit is set, as none was found that holds for all recordings.
- With several people speaking at once into a distant microphone, about one word in six of `mms` starts more than 0.2 seconds off. Speech that the transcript leaves out also moves the words around it.
- In very quiet recordings the word times of `mms` still depend a little on the level.
- `pasketti-phonetic` returns the phones it hears, not the given text: a search for names does not find them there, so `speech_pii` refuses it.

<a id="choosing-a-backend"></a>

## Choosing a model

Name a model as `model=sl.audio.align.models.<name>`, or give its id and commit as the last column of the table below writes it; `print(sl.audio.align.models)` shows the table in short. The model picks the backend: among backends that serve the model, the first listed runs, unless the execution profile's `stack_preferences` name another ([Concepts](../concepts.html#choosing-a-backend)).

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `qwen-aligner` (stack `qwen-asr`) | Qwen3 forced aligner: many languages, segments up to 180 s. | own env `qwen-asr` | cuda, cpu | not declared | yes | yes |
| `mms` (stack `transformers`) | MMS-1B-All with a per-language adapter: 28 languages, listed under Supports; its model is not for commercial use. | this Python | cuda, cpu | not declared | yes | no |
| `pasketti-phonetic` (stack `transformers`) | A child-speech phone recognizer: IPA phones and word boundaries of what was said. | this Python | cuda, cpu | not declared | yes | unknown |

Models:

| Name | Default | License | Commercial use | Runs by default | Sign-up | GPU | What it gives | Longest input | Backends | Model |
|---|---|---|---|---|---|---|---|---|---|---|
| `Qwen3ForcedAligner` |  | Apache-2.0 | yes | yes | no | optional | times of the words in many languages, in segments of at most 180 s | 180 s | qwen-aligner | `Qwen/Qwen3-ForcedAligner-0.6B@c7cbfc2048c462b0d63a45797104fc9db3ad62b7` |
| `MMS` |  | CC-BY-NC-4.0 | no | refused until you allow it | no | optional | times of the words in 28 languages | 60 s | mms | `facebook/mms-1b-all@3d33597edbdaaba14a8e858e2c8caa76e3cec0cd` |
| `PaskettiPhonetic` |  | LicenseRef-bigcode-openrail-m | unknown | refused until you allow it | no | optional | phones of children's speech as they were said, with word boundaries | 30 s | pasketti-phonetic | `drivendata/pasketti-phonetic@675dfe392a2af7050f1374eeab4458cb1f003b3e` |

Models a backend loads by itself, which a call does not name:

| Model | Backend | Role | Loaded for | License | Commercial use |
|---|---|---|---|---|---|
| `package:nagisa==0.2.11/nagisa/data/nagisa_v001.model#sha256=9db9abc06a927c56e18af8d485e20a14908138752be459a83f0dc7ac85368c1b` | qwen-aligner | japanese_splitter | every call | MIT | yes |

Refused until you allow it, for its license: `facebook/mms-1b-all`, `drivendata/pasketti-phonetic`. [Licenses](../concepts.html#licenses) says why and how.

<a id="api-details"></a>

## Settings and programming details

Place the words of a `Transcript` on its audio: each segment divides into words with spans on the model's grid.

A segment is placed within its own span, read as time from the start of the audio and clipped to it, or within all
the audio when it has none; the output is on the audio's clock. A transcript without words gives an empty one and a
note. `pasketti-phonetic` listens inside segments, so with no segment it hears nothing, even when there is speech.

`senselab.audio.align(...)` runs the task once. `senselab.audio.Align(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "audio.align", "inputs": {"audio": "<path>", "transcript": "<object>"}, "params": {}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `audio` | `Audio` | The recording in which the words are spoken, one channel. Give a path to a local file, read when the call runs, or the Audio object. |
| `transcript` | `Transcript` | The words to place, on the clock of the audio. Times of its segments, when it has them, say where to look. Give the Transcript object as its format schema gives it; a string is not read as a path. |

### Settings

Params of `audio.align`.

When neither names one, English is assumed, which the run says. A transcript with words that is in another language
than the one given, undetermined, or in one the backend does not take, is refused.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `language` | string or null | `null` | The language of the words: a code such as `en`, or its English name; of `en-US` only `en` counts. None: the transcript's, or English when it names none. |

Constraints between inputs or settings:

- `{"kind": "inputs_agree", "ports": ["audio", "transcript"], "property": "clock_id"}`

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `qwen-aligner` | 6 | (Apache-2.0) AND (Apache-2.0 AND CNRI-Python) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-2-Clause) AND (BSD-2-Clause AND Apache-2.0 WITH LLVM-exception) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (GPL-3.0-only) AND (ISC) AND (LGPL-2.1-or-later) AND (MIT) AND (MIT-0) AND (MIT-CMU) AND (MPL-2.0) AND (MPL-2.0 AND (Apache-2.0 OR MIT)) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | strong | `language`: None, 'zh', 'en', 'de', 'es', 'fr', 'it', 'pt', 'ru', 'ko', 'ja' |
| `mms` | 7 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | `language`: None, 'en', 'fr', 'de', 'es', 'it', 'pt', 'nl', 'uk', 'ar', 'cs', 'ru', 'pl', 'hu', 'fi', 'fa', 'el', 'tr', 'da', 'he', 'vi', 'ko', 'ur', 'te', 'hi', 'ca', 'ml', 'no', 'nn' |
| `pasketti-phonetic` | 6 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | `language`: None, 'en' |

### Machine-readable

[audio.align.json](audio.align.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.

### What the record of a result counts

- The result's record, under `senselab:validation`, counts: `changed_times`, words with a time that is not the model's own.
