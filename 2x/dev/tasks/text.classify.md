# `text.classify`

A probability for each of the model's labels (sentiment or emotion) over the text, summing to one.

**Helps answer:** [What emotion or affect is expressed?](../questions/emotion-and-affect/index.html)

**Used for:** Scoring the sentiment or emotion expressed in the words of a transcript.

<div class="glance" markdown="1">

- **Runs on:** CPU, NVIDIA GPU
- **Default model:** `cardiffnlp/twitter-roberta-base-sentiment-latest`, CC-BY-4.0, no sign-up; commercial use: yes
- **Refused until you allow it:** `j-hartmann/emotion-english-distilroberta-base` ([why and how](../concepts.html#licenses))
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-text-classify)

</div>

## What you get

### `scores` (TextSpans)

A probability for each of the model's labels (sentiment or emotion) over the text, summing to one.

- **Units:** Probabilities from 0 to 1; `start`/`end` are character offsets into the text.
- **Time resolution:** One row per label for the text scored.

### `windows` (TextSpans)

The same probabilities for each window of a long text.

- **Units:** As `scores`.
- **Time resolution:** One row per window and label; a window is at most the text the model reads at once.

## Example

```python
import senselab as sl

result = sl.text.classify("text text")
scores = result.outputs["scores"]
```

## Limits and accuracy

- Scores the words only, not how they sound.
- The default model gives sentiment; for emotion, pick `j-hartmann/emotion-english-distilroberta-base`, which states no license.
- A text longer than the model takes (512 tokens for both packaged models) is scored in windows, or on the first alone with `long_text="truncate"`.
- Both packaged models are for English. A text in another language is refused: one with that `language`, or a transcript that names it. With no language known the result records that English was assumed; with a model of your own, that its languages are not known to senselab.
- A model whose labels do not exclude each other is refused.

<a id="choosing-a-backend"></a>

## Choosing a model

**The default model.** A default model is chosen because most people can use it, not for best performance. Why this one: Its license, CC-BY-4.0, asks you to name the source, it needs no sign-up, and it reads English on a CPU or an NVIDIA GPU. No more accurate model is recorded here. [How to choose another](../concepts.html#default-models).

Name a model as `model=sl.text.classify.models.<name>`, or give its id and commit as the last column of the table below writes it; `print(sl.text.classify.models)` shows the table in short. The model picks the backend: among backends that serve the model, the first listed runs, unless the execution profile's `stack_preferences` name another ([Concepts](../concepts.html#choosing-a-backend)).

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `transformers` | Hugging Face sequence classifiers, on a CPU or a GPU. | this Python | cuda, cpu | not declared | yes | unknown, yes |

Models:

| Name | Default | License | Commercial use | Runs by default | Sign-up | GPU | What it gives | Longest input | Backends | Model |
|---|---|---|---|---|---|---|---|---|---|---|
| `TwitterRoBERTaSentiment` | yes | CC-BY-4.0 | yes | yes | no | optional | scores of negative, neutral, and positive sentiment | - | transformers | `cardiffnlp/twitter-roberta-base-sentiment-latest@3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7` |
| `EmotionDistilRoBERTa` |  | LicenseRef-none-stated | unknown | refused until you allow it | no | optional | scores of emotions in English text | - | transformers | `j-hartmann/emotion-english-distilroberta-base@0e1cd914e3d46199ed785853e12b57304e04178b` |

Refused until you allow it, for its license: `j-hartmann/emotion-english-distilroberta-base`. [Licenses](../concepts.html#licenses) says why and how.

<a id="api-details"></a>

## Settings and programming details

Score a text against a model's labels (sentiment or emotion): a probability per label, summing to one.

`scores` is a row per label over the characters scored, in the model's label order: the mean over the windows,
weighted by their tokens. `windows` is a row per window and label. A blank text has no rows.

`senselab.text.classify(...)` runs the task once. `senselab.text.Classify(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "text.classify", "inputs": {"text": "<text>"}, "params": {}, "model": "cardiffnlp/twitter-roberta-base-sentiment-latest@3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7", "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `text` | `Text` | The text to score, such as an utterance. Give the text itself as a string (not a path), or a PlainText. |

### Settings

Params of `text.classify`: the `language`, and how a text longer than the model takes is read.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `long_text` | `"window"` or `"truncate"` | `"window"` | A text longer than the model takes is scored in windows that cover it (`window`), or on its first window alone (`truncate`), when the span of `scores` ends before the text does. |
| `overlap_tokens` | integer (minimum 0) or null | `null` | Tokens each window shares with the one before it, 64 when none are given; under the tokens the model takes. Not taken with `truncate`. |
| `language` | string or null | `null` | The language of the text: a code such as `en`, or its English name; of `en-US` only `en` counts. Left out, it is that of a transcript that names it. A language the model is not for is refused; with none known, the result says which was assumed. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `transformers` | 2 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[text.classify.json](text.classify.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
