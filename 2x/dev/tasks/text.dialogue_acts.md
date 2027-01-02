# `text.dialogue_acts`

What each utterance does: asks, states, directs, agrees, thanks and so on, with a confidence.

**Helps answer:** [What was said, and when?](../questions/what-was-said/index.html)

**Used for:** Counting questions, directives and agreements in interviews and clinical conversations.

<div class="glance" markdown="1">

- **Runs on:** CPU, NVIDIA GPU
- **Default model:** none; without one, `rules` runs, which needs no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-text-dialogue-acts)

</div>

## What you get

### `acts` (Intervals)

What each utterance does: asks, states, directs, agrees, thanks and so on, with a confidence.

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the recording's clock; act labels and a confidence from 0 to 1.
- **Time resolution:** One row per utterance.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

### `turn_acts` (Intervals)

The act of each turn.

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the recording's clock; act labels.
- **Time resolution:** One row per turn.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

### `turns` (Intervals)

The turns, with whether each ends in a question.

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the recording's clock; flags of 1 or 0.
- **Time resolution:** One row per turn.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

### `by_speaker` (Intervals)

How often each speaker performs each act.

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the recording's clock; counts.
- **Time resolution:** One row per speaker.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

## Example

```python
import senselab as sl

result = sl.text.dialogue_acts(transcript, speakers)  # transcript, speakers: values an earlier call returned
acts = result.outputs["acts"]
```

## Limits and accuracy

- The whole transcript is held in memory, so memory use grows with its length.
- On 1,594 human-tagged utterances of American English telephone conversations, `rules` matches the human's act for 88.5% and `vllm` for 90.7%; `statement` for every utterance would match 60.7%. Expect less on recognized speech.
- Agreements are often taken for backchannels, mostly by `rules`.
- In a transcript without punctuation a whole turn is one utterance, and with `vllm` a turn too long for the model fails the whole conversation.
- The test corpus is public and the `vllm` model may have seen it, so its figure may be too high.
- The rules, word lists and sentence-final marks are for English. A transcript that names no language is read as English, which the run says; `rules` refuses one in another language, and `vllm` until `lexicon` gives its lists.
- On cuda, `vllm` may not be reproducible: another run may answer the same input differently, by how much is not known.
- `results.reply_notes` counts what was left out of the model's replies, or changed in them: `invalid_replies`, replies that were not the answer asked for, whose utterances have no act; `cut_off`, those of them that ended at the token limit.

<a id="choosing-a-backend"></a>

## Choosing a model

Name a model as `model=sl.text.dialogue_acts.models.<name>`, or give its id and commit as the last column of the table below writes it; `print(sl.text.dialogue_acts.models)` shows the table in short. The model picks the backend: among backends that serve the model, the first listed runs, unless the execution profile's `stack_preferences` name another ([Concepts](../concepts.html#choosing-a-backend)).

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `rules` (stack `dsp`) | An English lexicon and punctuation, on a CPU; the default, for most work. Its confidence is the strength of the rule, not a probability. | this Python | cpu | - | yes | - |
| `vllm` | A language model on a server, on an NVIDIA GPU under Linux; runs when `model` names one. | server env `vllm-server` | cuda | 42.6 GB | unknown | yes |

Models:

| Name | Default | License | Commercial use | Runs by default | Sign-up | GPU | What it gives | Longest input | Backends | Model |
|---|---|---|---|---|---|---|---|---|---|---|
| `Gemma4_31B` |  | Apache-2.0 | yes | yes | no | needed | the act of each turn, chosen by a general language model (31B) | - | transformers, vllm | `google/gemma-4-31B-it-qat-w4a16-ct@52f3f65bc7a02d555763bc923bd1d9094898219d` |

<a id="api-details"></a>

## Settings and programming details

Label what each utterance of a conversation does: ask, state, direct, agree, thank and so on.

A segment of `transcript` is what one speaker said in one turn, and `speakers` says who: `text.turns` writes both.
Its utterances end at sentence-final marks. `acts` has one row per utterance, in start order, labeled with its
act, with its `turn` (segment) and `confidence`. `turn_acts` has one row per segment, labeled with the act of
the utterance that says most, a question before a directive before a response before a statement. `turns` is the
speaker rows with a column `ends_in_question`, which `labels.floor_transfers` reads. `by_speaker` counts the acts
of each speaker.

The backend `rules` reads an English lexicon and punctuation; its confidence is the strength of the rule, not a
probability. The backend `vllm` asks a language model, and runs when `model` names one. No act is taken from a
reply of the model that is cut off at the token limit or is not the answer asked for, and it is not asked again:
each utterance asked for is labeled `content:invalid-reply`, its `confidence` NaN, and so is its turn in
`turn_acts`. `ends_in_question` is NaN when the turn's last utterance is one, and so are all of its speaker's
counts. The other utterances keep their acts. Invalid and cut-off replies are counted in
`results.reply_notes`.

The rules need no GPU and take well under a second a conversation: use them for most work. The model needs a GPU
of the size its server declares and several seconds a conversation: use it when agreements have to be told from
backchannels, or questions found that no question mark or opening word shows.

Limits: both were compared with human tags on 1 594 utterances of 100 telephone conversations in American English
(Switchboard Dialog Act Corpus). `rules` gives the human's act to 1 411 (88.5%), `vllm` to 1 446 (90.7%), and
`statement` for every utterance to 968 (60.7%). Of 111 agreements `rules` finds 18, taking most for backchannels,
and `vllm` 66, but `vllm` calls 129 utterances agreements and finds 352 of 411 backchannels where `rules` finds 383.
Of 12 declarative questions they find 4 and 6. Greetings, thanks, apologies and directives were too few to judge.
The corpus has human punctuation, which the rules read, so expect less on recognized speech. It is public: the model
may have seen it in training, and its agreement may be too high. In a transcript without punctuation a whole turn is
one utterance, and with `vllm` a turn too long for the served model's context makes its conversation fail with a
content fault. The whole transcript is held in memory, so memory use grows with its length. The packaged word lists,
the rules and the sentence-final marks are for English. A transcript that names no language is read as English,
which the run says. `rules` refuses one in another language, and `vllm` until the param `lexicon` gives the lists of
function words and filled pauses, by which it tells what a turn says most. `vllm` runs on Linux only, and a plan for
another system is accepted and fails later.

`senselab.text.dialogue_acts(...)` runs the task once. `senselab.text.DialogueActs(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "text.dialogue_acts", "inputs": {"transcript": "<object>", "speakers": "<object>"}, "params": {}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `transcript` | `Transcript` | The transcript with one segment per turn, as `text.turns` gives it. Give the Transcript object as its format schema gives it; a string is not read as a path. |
| `speakers` | `Intervals` | Who said each segment: the `turns` of `text.turns`. Give the Intervals object as its format schema gives it; a string is not read as a path. |

### Settings

Params of `text.dialogue_acts`: when a turn says more than a response.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `lexicon` | object | `{}` | Word lists that replace the packaged English ones, by name: each a list of words or phrases. A list left out is the packaged one. |
| `substantive_min_words` | integer (minimum 0) | `2` | A turn with a question, directive or statement of at least this many content words takes no response (agreement, backchannel) as its act. |

Constraints between inputs or settings:

- `{"kind": "inputs_agree", "ports": ["transcript", "speakers"], "property": "clock_id"}`

### Settings of one backend

Params of the `vllm` backend, given as `backend_params={"vllm": {...}}`:

| Param | Type | Default | Meaning |
|---|---|---|---|
| `utterances_per_request` | integer (minimum 1) | `20` | Utterances labeled in one request. |
| `context_utterances` | integer (minimum 0) | `10` | Earlier utterances shown before them. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `rules` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |
| `vllm` | 2 | (0BSD) AND (Apache-2.0) AND (Apache-2.0 AND BSD-2-Clause) AND (Apache-2.0 AND CNRI-Python) AND (Apache-2.0 AND MIT) AND (Apache-2.0 OR BSD-2-Clause) AND (Apache-2.0 OR BSD-3-Clause) AND (Apache-2.0 WITH LLVM-exception) AND (BSD-2-Clause) AND (BSD-2-Clause AND Apache-2.0 WITH LLVM-exception) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (BSD-3-Clause AND ISC) AND (CC0-1.0 OR Apache-2.0) AND (ISC) AND (LGPL-2.1-only) AND (LicenseRef-NVIDIA-Proprietary) AND (LicenseRef-NVIDIA-Software-License-Agreement) AND (LicenseRef-repoze-bsd-derived) AND (MIT) AND (MIT OR Apache-2.0) AND (MIT-0) AND (MIT-CMU) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) AND (Unlicense) | weak | every value |

### Machine-readable

[text.dialogue_acts.json](text.dialogue_acts.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
