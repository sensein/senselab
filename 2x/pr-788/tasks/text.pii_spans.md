# `text.pii_spans`

The stretches of a text that identify a person (names, places, dates, contact details, ID numbers, organisations, rare conditions), each with its category and a score.

Helps answer: [What private information is present, and how is it removed?](../index.html#private-information)

## What you get

### `spans` (TextSpans)

The stretches of a text that identify a person (names, places, dates, contact details, ID numbers, organisations, rare conditions), each with its category and a score.

- **Units:** Character offsets into the text; categories such as PERSON or LOCATION.
- **Time resolution:** Character-exact.




## What it is used for

Finding identifiers in transcripts before sharing them, and choosing what `audio.redact` removes.

## Limits

- A language model finds most but not all identifiers; review before releasing data.
- The packaged guidance is written for English and for the speech tasks it names.
- Needs a GPU with about 43 GB (vLLM) or 77 GB (transformers) of memory.

## Choosing a backend

The execution profile picks the backend: by default the first listed that serves the model.

| Backend | Pick it when | Runs in | Devices | GPU memory | Commercial use |
|---|---|---|---|---|---|
| `vllm` | Gemma 4 31B served by vLLM, the faster choice when the GPU has room. | server env `vllm-server` | cuda | 42.6 GB | unknown |
| `transformers` | The same model through transformers, without a server. | own env `pii-spans` | cuda | 76.6 GB | yes |

Models:

| Model | Backends | Licence | Commercial use | Gated | Longest input | Default |
|---|---|---|---|---|---|---|
| `google/gemma-4-31B-it-qat-w4a16-ct` | transformers, vllm | Apache-2.0 | yes | no | - | yes |

## Example

```python
import senselab as sl

result = sl.text.pii_spans("text text")
spans = result.outputs["spans"]
```

## API details

Find the spans of a text that identify a person: `TextSpans` labelled by category, each with a score.

`senselab.text.pii_spans(...)` runs the task once. `senselab.text.PiiSpans(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "text.pii_spans", "inputs": {"text": "<text>"}, "params": {}, "model": "google/gemma-4-31B-it-qat-w4a16-ct@52f3f65bc7a02d555763bc923bd1d9094898219d", "backend_params": {}}`.

Inputs:

| Port | Type | Given as |
|---|---|---|
| `text` | `Text` | the text itself as a string (not a path), or a PlainText |

Params. Params of `text.pii_spans`: the `profile` slice the prompt is built from, the `family` selecting guidance.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `profile` | PiiProfile | `{"instruction": "Mark every span of the text that identifies a person, the speaker or anyone named, under the HIPAA Safe Harbor standard: names; places smaller than a state; dates and ages over 89; telephone and fax numbers; email addresses; web addresses; IP addresses; account, record, licence, vehicle and device numbers; and anything else that, with the rest of the text, could single a person out, such as a rare role, a family detail or a rare condition. A state or a country alone, a year alone and an age of 89 or under identify nobody. Quote each span exactly as it appears in the text, once per distinct string, as short as it can be while holding the identifying words.", "categories": [{"name": "PERSON", "description": "A name of a person, the speaker or anyone else."}, {"name": "LOCATION", "description": "A place smaller than a state: address, city, county, ZIP code."}, {"name": "DATE_TIME", "description": "A date element related to a person, or an age over 89."}, {"name": "CONTACT", "description": "A telephone or fax number, an email address, a web address or an IP address."}, {"name": "ID", "description": "An account, record, licence, vehicle, device or other identifying number."}, {"name": "ORGANIZATION", "description": "A named employer, school or institution that could single a person out."}, {"name": "CONDITION", "description": "A health condition rare enough to single a person out."}, {"name": "OTHER", "description": "Any other unique identifying characteristic or code."}], "families": [{"names": ["productive-vocabulary"], "guidance": "The speaker is given a target word and says what it means. The target word, its inflections and everything that explains its meaning are the task's own content and identify nobody: do not mark them. An anecdote of the speaker's own inside the answer is marked as it would be anywhere."}, {"names": ["picture-description"], "guidance": "The speaker describes a picture. People, animals and objects in the picture, and any name given to a figure in it, are the task's own content: do not mark them. What the speaker says about their own life is marked as usual."}, {"names": ["cinderella-story", "story-recall"], "guidance": "The speaker retells a story they were given. The story's characters, places, ages, dates and events are the task's own content, told exactly or not: do not mark them. What the speaker adds about their own life is marked as usual."}, {"names": ["rainbow-passage", "caterpillar-passage", "harvard-sentences", "cape-v-sentences"], "guidance": "The speaker reads a given text aloud. Every word of that text, said correctly or not, is the task's own content: do not mark it. Only what the speaker adds of their own is marked."}, {"names": ["open-response-questions"], "guidance": "The speaker answers an open question about their own life. The question's own words are the task's content; the answer is about the speaker and is marked as usual, places, people and dates included."}]}` | The slice the prompt is built from: an `instruction`, the `categories` a span may carry (each a `name` in capitals and a `description`) and optional `families` of guidance. Omitted, the packaged one. |
| `family` | string or null | `null` | The task family selecting guidance from the profile. |

Backends in detail:

| Backend | Version | Code licence | Copyleft | Supports |
|---|---|---|---|---|
| `vllm` | 1 | (0BSD) AND (Apache-2.0) AND (Apache-2.0 AND BSD-2-Clause) AND (Apache-2.0 AND CNRI-Python) AND (Apache-2.0 AND MIT) AND (Apache-2.0 OR BSD-2-Clause) AND (Apache-2.0 OR BSD-3-Clause) AND (Apache-2.0 WITH LLVM-exception) AND (BSD-2-Clause) AND (BSD-2-Clause AND Apache-2.0 WITH LLVM-exception) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (BSD-3-Clause AND ISC) AND (CC0-1.0 OR Apache-2.0) AND (ISC) AND (LGPL-2.1-only) AND (LicenseRef-NVIDIA-Proprietary) AND (LicenseRef-NVIDIA-Software-License-Agreement) AND (LicenseRef-repoze-bsd-derived) AND (MIT) AND (MIT OR Apache-2.0) AND (MIT-0) AND (MIT-CMU) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) AND (Unlicense) | weak | every value |
| `transformers` | 1 | (Apache-2.0) AND (Apache-2.0 AND CNRI-Python) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (ISC) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

Machine-readable: [text.pii_spans.json](text.pii_spans.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
