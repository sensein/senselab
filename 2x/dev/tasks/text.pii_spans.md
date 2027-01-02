# `text.pii_spans`

The stretches of a text that identify a person (names, places, dates, contact details, ID numbers, organizations, rare conditions), each with its category and a score.

**Helps answer:** [What private information is present, and how is it removed?](../questions/private-information/index.html)

**Used for:** Finding identifiers in transcripts before sharing them, and choosing what `audio.redact` removes.

<div class="glance" markdown="1">

- **Runs on:** CPU, NVIDIA GPU
- **Default model:** `google/gemma-4-31B-it-qat-w4a16-ct`, Apache-2.0, no sign-up; commercial use: yes
- **Refused until you allow it:** `nvidia/gliner-PII` ([why and how](../concepts.html#licenses))
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-text-pii-spans)

</div>

## What you get

### `spans` (TextSpans)

- **Units:** Character offsets into the text; categories such as PERSON or LOCATION.
- **Time resolution:** Character-exact.

## Example

```python
import senselab as sl

result = sl.text.pii_spans("text text")
spans = result.outputs["spans"]
```

## Limits and accuracy

- A language model finds most but not all identifiers; review before releasing data.
- On 1,690 public texts (pieces of 38 meetings and made-up documents), Gemma 4 marked 88 to 93 % of the names, Clairic 79 to 82 %, and Clairic Flash 50 to 81 %; of the other details, such as dates and places, 20 to 48, 20 to 37, and 12 to 30 %. Of what they marked in the meetings, 31 to 38, 5 to 6, and 23 to 26 % was no labeled detail. Marking every capitalized word and number finds 97 to 100 % of the names in written text, with 82 to 97 % marked wrongly, and none in lower case.
- The packaged guidance is written for English and for the speech tasks it names.
- Needs a GPU with about 43 GB (vLLM) or 77 GB (transformers) of memory.
- The clairic backends need about 71 GB (`clairic`) or 28 GB (`clairic-flash`) of GPU memory, and `nvcc` of a CUDA 13 toolkit named by `CUDA_HOME`; they were run on an H100.
- Only text written the same way is marked again: "MARIA" is not marked where only "Maria" is found. Names that are not English are untested, and text that holds instructions to the model can change what it finds.
- The clairic backends take up to 32 values of a category from a text, repeats included; more than 32 names, or other values of one category, fail it. Raise the limit with `backend_params={"clairic": {"max_items": 100}}` (`"clairic-flash"` for the other). Every query holds the whole text, so time and memory grow with its length and with `max_items`; long texts are not measured.
- The `gliner` backend finds no organizations or health conditions, and it is not asked for ages, so an age over 89 is not found as one. A span of more than 12 words and punctuation marks, such as a long web address, is not found. It reads a long text in overlapping windows of the model's own length.
- `gliner` refuses a `profile` with a category outside the packaged one's, or with none that it finds. It takes no guidance from it.
- The accuracy of the `gliner` backend is not evaluated.
- Positions count the characters of the text in the Unicode form NFC, where a letter and its accent are one character. To cut your own text by them, first use `unicodedata.normalize("NFC", text)`.
- On cuda, `clairic`, `clairic-flash` and `gliner` may not be reproducible: another run may answer the same input differently, by how much is not known.

<a id="choosing-a-backend"></a>

## Choosing a model

**The default model.** A default model is chosen because most people can use it, not for best performance. This one is an exception: it needs an NVIDIA GPU. Why this one: Its license is Apache-2.0 and it needs no sign-up; no other model here runs without an NVIDIA GPU. No more accurate model is recorded here. [How to choose another](../concepts.html#default-models).

Name a model as `model=sl.text.pii_spans.models.<name>`, or give its id and commit as the last column of the table below writes it; `print(sl.text.pii_spans.models)` shows the table in short. The model picks the backend: among backends that serve the model, the first listed runs, unless the execution profile's `stack_preferences` name another ([Concepts](../concepts.html#choosing-a-backend)).

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `vllm` | Gemma 4 31B served by vLLM, the faster choice when the GPU has room. | server env `vllm-server` | cuda | 42.6 GB | unknown | yes |
| `transformers` | The same model through transformers, without a server. | own env `pii-spans` | cuda | 76.6 GB | yes | yes |
| `clairic` (stack `transformers`) | Cloudflare's Clairic (27B), an extraction model asked for a list of values per category. It runs the code of its own repository at the pinned commit. | own env `clairic` | cuda | 70.7 GB | unknown | yes |
| `clairic-flash` (stack `transformers`) | Cloudflare's Clairic Flash (9B), asked the same way, in less memory. | own env `clairic` | cuda | 27.5 GB | unknown | yes |
| `gliner` | NVIDIA's GLiNER PII model (`nvidia/gliner-PII`), asked the HIPAA-18 labels of 1.x, on a CPU or an NVIDIA GPU. Its license sets conditions on use, so a run refuses it until you accept it. | own env `gliner` | cuda, cpu | 2.6 GB | yes | yes |

Models:

| Name | Default | License | Commercial use | Runs by default | Sign-up | GPU | What it gives | Longest input | Backends | Model |
|---|---|---|---|---|---|---|---|---|---|---|
| `Gemma4_31B` | yes | Apache-2.0 | yes | yes | no | needed | names, places, dates, and the other categories asked for, found by a general language model (31B) | - | transformers, vllm | `google/gemma-4-31B-it-qat-w4a16-ct@52f3f65bc7a02d555763bc923bd1d9094898219d` |
| `Clairic` |  | Apache-2.0 | yes | yes | no | needed | values found in the text for each category asked for (27B) | - | clairic | `Cloudflare/clairic@2c161be5cc71bacd6605b99a8c07547e58cfa434` |
| `ClairicFlash` |  | Apache-2.0 | yes | yes | no | needed | as Clairic, in less memory (9B) | - | clairic-flash | `Cloudflare/clairic-flash@36ad68b999560f56b57ef16a22180f8cb83c6d77` |
| `GLiNERPII` |  | LicenseRef-NVIDIA-Open-Model-License | yes | refused until you allow it | no | optional | names, places, dates, contact details, and identifying numbers marked by a small PII model (0.6B) | - | gliner | `nvidia/gliner-PII@bd23e8ef4425fd04e34c5204ab49ffaa706eae79` |

Refused until you allow it, for its license: `nvidia/gliner-PII`. [Licenses](../concepts.html#licenses) says why and how.

<a id="api-details"></a>

## Settings and programming details

Find the spans of a text that identify a person: `TextSpans` labeled by category, each with a score.

`senselab.text.pii_spans(...)` runs the task once. `senselab.text.PiiSpans(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "text.pii_spans", "inputs": {"text": "<text>"}, "params": {}, "model": "google/gemma-4-31B-it-qat-w4a16-ct@52f3f65bc7a02d555763bc923bd1d9094898219d", "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `text` | `Text` | The text to search, such as the text of a transcript. Give the text itself as a string (not a path), or a PlainText. |

### Settings

Params of `text.pii_spans`: the `profile` slice the prompt is built from, the `family` selecting guidance.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `profile` | PiiProfile | `{"instruction": "Mark every span of the text that identifies a person, the speaker or anyone named, under the HIPAA Safe Harbor standard: names; places smaller than a state; dates and ages over 89; telephone and fax numbers; email addresses; web addresses; IP addresses; account, record, licence, vehicle and device numbers; and anything else that, with the rest of the text, could single a person out, such as a rare role, a family detail or a rare condition. A state or a country alone, a year alone and an age of 89 or under identify nobody. Quote each span exactly as it appears in the text, once per distinct string, as short as it can be while holding the identifying words.", "categories": [{"name": "PERSON", "description": "A name of a person, the speaker or anyone else."}, {"name": "LOCATION", "description": "A place smaller than a state: address, city, county, ZIP code."}, {"name": "DATE_TIME", "description": "A date element related to a person, or an age over 89."}, {"name": "CONTACT", "description": "A telephone or fax number, an email address, a web address or an IP address."}, {"name": "ID", "description": "An account, record, licence, vehicle, device or other identifying number."}, {"name": "ORGANIZATION", "description": "A named employer, school or institution that could single a person out."}, {"name": "CONDITION", "description": "A health condition rare enough to single a person out."}, {"name": "OTHER", "description": "Any other unique identifying characteristic or code."}], "families": [{"names": ["productive-vocabulary"], "guidance": "The speaker is given a target word and says what it means. The target word, its inflections and everything that explains its meaning are the task's own content and identify nobody: do not mark them. An anecdote of the speaker's own inside the answer is marked as it would be anywhere."}, {"names": ["picture-description"], "guidance": "The speaker describes a picture. People, animals and objects in the picture, and any name given to a figure in it, are the task's own content: do not mark them. What the speaker says about their own life is marked as usual."}, {"names": ["cinderella-story", "story-recall"], "guidance": "The speaker retells a story they were given. The story's characters, places, ages, dates and events are the task's own content, told exactly or not: do not mark them. What the speaker adds about their own life is marked as usual."}, {"names": ["rainbow-passage", "caterpillar-passage", "harvard-sentences", "cape-v-sentences"], "guidance": "The speaker reads a given text aloud. Every word of that text, said correctly or not, is the task's own content: do not mark it. Only what the speaker adds of their own is marked."}, {"names": ["open-response-questions"], "guidance": "The speaker answers an open question about their own life. The question's own words are the task's content; the answer is about the speaker and is marked as usual, places, people and dates included."}]}` | The slice the prompt is built from: an `instruction`, the `categories` a span may carry (each a `name` in capitals and a `description`) and optional `families` of guidance (none if left out). It is given whole; omitted, the packaged one. |
| `family` | string or null | `null` | The task family selecting guidance from the profile. |

### Settings of one backend

Params of the `clairic` backend, given as `backend_params={"clairic": {...}}`:

| Param | Type | Default | Meaning |
|---|---|---|---|
| `max_items` | integer (minimum 1) | `32` | The most values of one category asked of a text, repeats included. A text with as many fails; raise it then. Each category costs one query more than this, each holding the whole text. |

Params of the `clairic-flash` backend, given as `backend_params={"clairic-flash": {...}}`:

| Param | Type | Default | Meaning |
|---|---|---|---|
| `max_items` | integer (minimum 1) | `32` | The most values of one category asked of a text, repeats included. A text with as many fails; raise it then. Each category costs one query more than this, each holding the whole text. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `vllm` | 3 | (0BSD) AND (Apache-2.0) AND (Apache-2.0 AND BSD-2-Clause) AND (Apache-2.0 AND CNRI-Python) AND (Apache-2.0 AND MIT) AND (Apache-2.0 OR BSD-2-Clause) AND (Apache-2.0 OR BSD-3-Clause) AND (Apache-2.0 WITH LLVM-exception) AND (BSD-2-Clause) AND (BSD-2-Clause AND Apache-2.0 WITH LLVM-exception) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (BSD-3-Clause AND ISC) AND (CC0-1.0 OR Apache-2.0) AND (ISC) AND (LGPL-2.1-only) AND (LicenseRef-NVIDIA-Proprietary) AND (LicenseRef-NVIDIA-Software-License-Agreement) AND (LicenseRef-repoze-bsd-derived) AND (MIT) AND (MIT OR Apache-2.0) AND (MIT-0) AND (MIT-CMU) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) AND (Unlicense) | weak | every value |
| `transformers` | 3 | (Apache-2.0) AND (Apache-2.0 AND CNRI-Python) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (ISC) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |
| `clairic` | 2 | (Apache-2.0) AND (Apache-2.0 AND CNRI-Python) AND (Apache-2.0 AND MIT) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (BSD-3-Clause AND Apache-2.0) AND (ISC) AND (LicenseRef-NVIDIA-Proprietary) AND (LicenseRef-NVIDIA-Software-License-Agreement) AND (MIT) AND (MIT-CMU) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |
| `clairic-flash` | 2 | (Apache-2.0) AND (Apache-2.0 AND CNRI-Python) AND (Apache-2.0 AND MIT) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (BSD-3-Clause AND Apache-2.0) AND (ISC) AND (LicenseRef-NVIDIA-Proprietary) AND (LicenseRef-NVIDIA-Software-License-Agreement) AND (MIT) AND (MIT-CMU) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |
| `gliner` | 1 | (Apache-2.0) AND (Apache-2.0 AND CNRI-Python) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (ISC) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[text.pii_spans.json](text.pii_spans.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.

### What the record of a result counts

- The result's record, under `senselab:validation`, counts: `two_categories`, spans joined to an overlapping span of another category, which names both; `ORGANIZATION_not_looked_for`, 1 when the backend finds no organizations; `CONDITION_not_looked_for`, 1 when the backend finds no health conditions.
