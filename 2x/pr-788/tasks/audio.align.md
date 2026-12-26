# `audio.align`

The same words, each placed where it is spoken in the audio.

Helps answer: [What was said, and when?](../index.html#what-was-said), [How is the speech produced: rate, pauses, articulation?](../index.html#speech-rate-and-pauses)

## What you get

### `transcript` (Transcript)

The same words, each placed where it is spoken in the audio.

- **Units:** Text; each word has a span, `start_ns`/`end_ns`, integer nanoseconds on the audio's clock.
- **Time resolution:** The aligner's grid: 80 ms for `qwen-aligner`, one CTC frame (20 ms) for `mms`.
- **Stored as:** `time_step_ns` (ns), `start_ns` (ns), `end_ns` (ns)



## What it is used for

Word times precise enough for pause and speaking-rate measures, for cutting words out of a recording and for word-precise redaction.

## Limits

- The transcript must match what was said; words that were not spoken are placed anyway.
- Each segment is placed within its own span, so a wrong segment span gives wrong word times.
- `pasketti-phonetic` returns the phones it hears, not the given text.

## Choosing a backend

The execution profile picks the backend: by default the first listed that serves the model.

| Backend | Pick it when | Runs in | Devices | GPU memory | Commercial use |
|---|---|---|---|---|---|
| `qwen-aligner` | Qwen3 forced aligner: many languages, segments up to 180 s. | own env `qwen-asr` | cuda, cpu | - | yes |
| `mms` | MMS-1B-All with a per-language adapter: over 1,000 languages; not for commercial use. | this Python | cuda, cpu | - | yes |
| `pasketti-phonetic` | A child-speech phone recogniser: IPA phones and word boundaries of what was said. | this Python | cuda, cpu | - | yes |

Models:

| Model | Backends | Licence | Commercial use | Gated | Longest input | Default |
|---|---|---|---|---|---|---|
| `Qwen/Qwen3-ForcedAligner-0.6B` | qwen-aligner | Apache-2.0 | yes | no | 180 s |  |
| `facebook/mms-1b-all` | mms | CC-BY-NC-4.0 | no | no | 60 s |  |
| `drivendata/pasketti-phonetic` | pasketti-phonetic | LicenseRef-bigcode-openrail-m | unknown | no | 30 s |  |

## Example

```python
import senselab as sl

result = sl.audio.align("path/to/audio", transcript)  # transcript: values an earlier call returned
transcript = result.outputs["transcript"]
```

## API details

Place the words of a `Transcript` on its audio: each segment divides into words with spans on the model's grid.

A segment is placed within its own span, read as time from the start of the audio and clipped to it, or within all
the audio when it has none; the output is on the audio's clock.

`senselab.audio.align(...)` runs the task once. `senselab.audio.Align(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "audio.align", "inputs": {"audio": "<path>", "transcript": "<object>"}, "params": {}, "model": null, "backend_params": {}}`.

Inputs:

| Port | Type | Given as |
|---|---|---|
| `audio` | `Audio` | a path to a local file, read when the call runs, or the Audio object |
| `transcript` | `Transcript` | the Transcript object as its format schema gives it; a string is not read as a path |

Params. Params of `audio.align`: `language`, an ISO 639-1 code; none is English.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `language` | string or null | `null` |  |

Constraints between inputs or params:

- `{"kind": "inputs_agree", "ports": ["audio", "transcript"], "property": "clock_id"}`

Backends in detail:

| Backend | Version | Code licence | Copyleft | Supports |
|---|---|---|---|---|
| `qwen-aligner` | 3 | (Apache-2.0) AND (Apache-2.0 AND CNRI-Python) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-2-Clause) AND (BSD-2-Clause AND Apache-2.0 WITH LLVM-exception) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (GPL-3.0-only) AND (ISC) AND (LGPL-2.1-or-later) AND (MIT) AND (MIT-0) AND (MIT-CMU) AND (MPL-2.0) AND (MPL-2.0 AND (Apache-2.0 OR MIT)) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | strong | `language`: None, 'zh', 'en', 'de', 'es', 'fr', 'it', 'pt', 'ru', 'ko', 'ja' |
| `mms` | 3 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | `language`: None, 'en', 'fr', 'de', 'es', 'it', 'pt', 'nl', 'uk', 'ar', 'cs', 'ru', 'pl', 'hu', 'fi', 'fa', 'el', 'tr', 'da', 'he', 'vi', 'ko', 'ur', 'te', 'hi', 'ca', 'ml', 'no', 'nn' |
| `pasketti-phonetic` | 3 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | `language`: None, 'en' |

Params of the `pasketti-phonetic` backend, given as `backend_params={"pasketti-phonetic": {...}}`:

| Param | Type | Default | Meaning |
|---|---|---|---|
| `dtype` | string | `"float32"` |  |

Machine-readable: [audio.align.json](audio.align.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
