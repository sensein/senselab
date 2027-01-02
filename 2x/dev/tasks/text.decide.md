# `text.decide`

How probable each option is as the answer to its question. Those of a question sum to 1.

**Helps answer:** [What private information is present, and how is it removed?](../questions/private-information/index.html), [What was said, and when?](../questions/what-was-said/index.html)

**Used for:** Asking closed questions about a transcript: whether something personal is left in it, which topic it is about, how severe a complaint is. The threshold and what follows from it are yours.

<div class="glance" markdown="1">

- **Runs on:** NVIDIA GPU
- **Default model:** `Cloudflare/clef`, Apache-2.0, no sign-up; commercial use: yes
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-text-decide)

</div>

## What you get

### `probabilities` (OptionProbabilities)

How probable each option is as the answer to its question. Those of a question sum to 1.

- **Units:** Probabilities from 0 to 1, as the model gives them. Whether they are calibrated for your questions is not known.
- **Time resolution:** One row per question and option.

### `answers` (OptionProbabilities)

The most probable option of each question. Options that share the highest probability are a row each, so a question with two rows has no single answer.

- **Units:** Probabilities from 0 to 1.
- **Time resolution:** One row per question, more on a tie.

### `levels` (Intervals)

The `expected_level` of each `score`: the mean of its levels weighted by their probabilities. Without a `score` there are no rows.

- **Units:** Levels, counted from 0 for the first one given. The rows are about no time.
- **Time resolution:** One row per question of the type `score`.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

### `size` (Intervals)

The tokens of the texts, the tokens of the whole input, and the most that are taken.

- **Units:** Tokens of the model. The row is about no time.
- **Time resolution:** One row.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

## Example

```python
import senselab as sl

given = sl.text.decide(
    ["Our checkout returns errors since this morning and orders are blocked."],
    questions=[
        {"name": "outage", "type": "noul", "instructions": "Is a service down?"},
        {
            "name": "team",
            "type": "choice",
            "instructions": "Which team should handle the message?",
            "criteria": {"billing": "Payments or invoices", "technical": "Bugs or outages"},
        },
        {"name": "urgency", "type": "score", "criteria": ["Can wait", "This week", "Today"]},
    ],
).outputs
all_of_them = given["probabilities"]
for question, option, probability in zip(all_of_them.question, all_of_them.option, all_of_them.probability):
    print(question, option, round(float(probability), 3))
print(dict(zip(given["levels"].label, given["levels"].values[:, 0])))
```

## Limits and accuracy

- Nothing is decided and no reason is given: the model writes no text.
- The probabilities were not measured on speech transcripts. Measure them on texts whose answers you know before a rule reads them.
- All questions are answered together: another question, or another order, can change the probabilities.
- An input over 16,384 tokens, texts and questions together, is refused and never cut. To take more, give `backend_params={"clef": {"max_input_tokens": 32768}}` (`"clef-flash"` for the other); how well a longer text is answered is not known.
- The wording of a question matters. Asked whether a text holds a name, address, or phone number, both models said yes to a text where each was replaced by a placeholder such as `[NAME]`. Told that placeholders do not count, they said no, but also when the name was left in beside the other placeholders. This was one short text: do not take a low probability as a sign that nothing personal is left.
- Needs a GPU with about 62 GB (`clef`) or 23 GB (`clef-flash`) of memory; they were run on an H100. A higher `max_input_tokens` needs more.
- A text asked again mostly gets the same numbers. Clef gave the same ones for five texts in two runs, and Clef Flash in three; in another run of Clef Flash they moved by up to 0.0009.
- The model cards state no languages, so none is refused. How well a text that is not English is answered was not measured: single texts in Spanish, Chinese, and Icelandic got an answer, and nobody checked it.
- Text that holds instructions to the model can change its answers. A text with one of the model's control tokens, such as `<|im_end|>`, is refused.
- On cuda, `clef-flash` is not reproducible: probabilities up to 0.0009 apart in one of several runs.
- On cuda, `clef` may not be reproducible: another run may answer the same input differently, by how much is not known.

<a id="choosing-a-backend"></a>

## Choosing a model

**The default model.** A default model is chosen because most people can use it, not for best performance. This one is an exception: it needs an NVIDIA GPU. Why this one: Its license is Apache-2.0 and it needs no sign-up; `Cloudflare/clef-flash` needs an NVIDIA GPU too, so no other model here runs without one. No more accurate model is recorded here. [How to choose another](../concepts.html#default-models).

Name a model as `model=sl.text.decide.models.<name>`, or give its id and commit as the last column of the table below writes it; `print(sl.text.decide.models)` shows the table in short. The model picks the backend: among backends that serve the model, the first listed runs, unless the execution profile's `stack_preferences` name another ([Concepts](../concepts.html#choosing-a-backend)).

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `clef` (stack `transformers`) | Clef (27B), the default. | own env `clairic` | cuda | 62.0 GB | unknown | yes |
| `clef-flash` (stack `transformers`) | Clef Flash (9B): faster, and less memory. | own env `clairic` | cuda | 23.4 GB | unknown | yes |

Models:

| Name | Default | License | Commercial use | Runs by default | Sign-up | GPU | What it gives | Longest input | Backends | Model |
|---|---|---|---|---|---|---|---|---|---|---|
| `Clef` | yes | Apache-2.0 | yes | yes | no | needed | probabilities of the answers you offer to a question (27B) | - | clef | `Cloudflare/clef@171287b2571042abec9e7b99752aee58216b0ed0` |
| `ClefFlash` |  | Apache-2.0 | yes | yes | no | needed | as Clef, faster and in less memory (9B) | - | clef-flash | `Cloudflare/clef-flash@22b75507981345858dd152fbd9a6f8c0c4068b0a` |

<a id="api-details"></a>

## Settings and programming details

Answer typed questions about a text, or about several named texts, with a probability for each answer.

`probabilities` is a row per option of each question, and those of a question sum to 1. `answers` is the most
probable option of each question; options that share the highest probability are a row each. `levels` is, for each
`score`, the `expected_level`: the mean of its levels, counted from 0, weighted by their probabilities. No
threshold is applied and nothing is decided. `size` is the tokens of the texts, those of the whole input, and the
most that are taken: an input over that is refused, never cut. Text without a word is refused.

`senselab.text.decide(...)` runs the task once. `senselab.text.Decide(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `texts` | `list[Text]` | The text the questions are about, in a list of one; or several texts, such as an original and its masked copy, with a name for each in `names`. Give a list of PlainText or Transcript, at least one. |

### Settings

Params of `text.decide`: the `questions`, and the `names` of the texts when there are several.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `questions` | array of Question | required | The questions, all answered in one pass over the texts. The model reads them in this order, and each can change the answers to the others. |
| `names` | array of string or null | `null` | A name for each of `texts`, in order, which the model reads with it; it reads them sorted by name. Left out, there is one text, and it is read as it is. |

### Settings of one backend

Params of the `clef` backend, given as `backend_params={"clef": {...}}`:

| Param | Type | Default | Meaning |
|---|---|---|---|
| `max_input_tokens` | integer (minimum 1) | `16384` | The most tokens the texts and the questions may have together. An input with more is refused, never cut. The default is the length the model's own code takes; a longer input needs more memory, and how well it is answered is not known. |

Params of the `clef-flash` backend, given as `backend_params={"clef-flash": {...}}`:

| Param | Type | Default | Meaning |
|---|---|---|---|
| `max_input_tokens` | integer (minimum 1) | `16384` | The most tokens the texts and the questions may have together. An input with more is refused, never cut. The default is the length the model's own code takes; a longer input needs more memory, and how well it is answered is not known. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `clef` | 1 | (Apache-2.0) AND (Apache-2.0 AND CNRI-Python) AND (Apache-2.0 AND MIT) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (BSD-3-Clause AND Apache-2.0) AND (ISC) AND (LicenseRef-NVIDIA-Proprietary) AND (LicenseRef-NVIDIA-Software-License-Agreement) AND (MIT) AND (MIT-CMU) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |
| `clef-flash` | 1 | (Apache-2.0) AND (Apache-2.0 AND CNRI-Python) AND (Apache-2.0 AND MIT) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (BSD-3-Clause AND Apache-2.0) AND (ISC) AND (LicenseRef-NVIDIA-Proprietary) AND (LicenseRef-NVIDIA-Software-License-Agreement) AND (MIT) AND (MIT-CMU) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[text.decide.json](text.decide.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
