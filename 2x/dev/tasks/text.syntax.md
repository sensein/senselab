# `text.syntax`

One row for the text: `words` and `sentences`, `mean_words_per_sentence`, a count of the tokens of each universal part of speech (`pos_*`, punctuation and symbols included), `clauses` and `clauses_per_sentence`, and `mattr`, the moving-average type-token ratio over `mattr_window` words, with `mattr_too_short`. Punctuation and symbols are not words, and a contraction counts as the parts the parser splits it into, such as `do` and `n't` for `don't`.

**Helps answer:** [What was said, and when?](../questions/what-was-said/index.html)

**Used for:** Describing the length, parts of speech, clause structure, and word variety of a text or of each turn.

<div class="glance" markdown="1">

- **Runs on:** CPU, NVIDIA GPU
- **Default model:** `https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl`, MIT, no sign-up; commercial use: yes
- **Refused until you allow it:** `stanfordnlp/stanza-en` ([why and how](../concepts.html#licenses))
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-text-syntax)

</div>

## What you get

### `measures` (Intervals)

- **Units:** Counts, means, and `mattr` as a fraction
- **Time resolution:** One row for the whole text given.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

## Example

```python
import senselab as sl

found = sl.text.syntax("I saw the dog that barked. Then we went home.", language="en").outputs["measures"]
for name, value in zip(found.value_names, found.values[0]):
    print(name, value)
```

## Limits and accuracy

- Its accuracy is not evaluated.
- Only English (`en`) is supported; the language is given, never guessed.
- The two backends are different parsers and give different counts: one analysis must stay with one of them.
- A clause is each sentence, plus each word whose Universal Dependencies relation is in `clause_deps` (by default `acl`, `advcl`, `ccomp`, `conj`, `csubj`, and `parataxis`, with their subtypes). A `conj` counts only when it is a verb or has its own subject, so `cats and dogs` adds no clause, and `xcomp` is not counted, so `I want to go` is one clause. The clauses follow the parser: finite and non-finite ones count alike.
- A text without punctuation, as a recognizer may give it, is in practice read as one sentence, so `sentences` is 1 and the means and `clauses_per_sentence` are those of the whole text.
- With `stanza`, memory grows steeply with the length of a sentence: 5,000 words without punctuation need several times the memory of the same words in sentences.
- `spacy` parses at most 1,000,000 characters: a longer text is a fault of its item, never cut.
- A text with fewer than `mattr_window` words has no `mattr` (NaN, with `mattr_too_short` 1).

<a id="choosing-a-backend"></a>

## Choosing a model

**The default model.** A default model is chosen because most people can use it, not for best performance. Why this one: Its license is MIT, it needs no sign-up, and it runs on a CPU; the other model here has training data for non-commercial use only. No more accurate model is recorded here. [How to choose another](../concepts.html#default-models).

Name a model as `model=sl.text.syntax.models.<name>`, or give its id and commit as the last column of the table below writes it; `print(sl.text.syntax.models)` shows the table in short. The model picks the backend: among backends that serve the model, the first listed runs, unless the execution profile's `stack_preferences` name another ([Concepts](../concepts.html#choosing-a-backend)).

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `spacy` | spaCy's small English pipeline (`en_core_web_sm`, MIT), on the CPU. The default. | own env `spacy` | cpu | - | yes | yes |
| `stanza` | Stanza's English parser, on a CPU or an NVIDIA GPU. Parts of the data it was trained on are for non-commercial use only, so its model is refused until you allow it. | own env `stanza` | cuda, cpu | not declared | yes | yes |

Models:

| Name | Default | License | Commercial use | Runs by default | Sign-up | GPU | What it gives | Longest input | Backends | Model |
|---|---|---|---|---|---|---|---|---|---|---|
| `SpacyEnglish` | yes | MIT | yes | yes | no | not used | words of English text with their parts of speech and dependency relations, and sentence boundaries | - | spacy | `url:https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl#sha256=1932429db727d4bff3deed6b34cfc05df17794f4a52eeb26cf8928f7c1a0fb85` |
| `StanzaEnglish` |  | Apache-2.0; its training data has non-commercial terms. Stanza's combined English models are trained on the UD treebanks EWT (CC BY-SA 4.0), GUM (CC BY-NC-SA 4.0), GUMReddit (CC BY 4.0), PUD (CC BY-SA 3.0), and Pronouns (CC BY-SA 4.0) (https://stanfordnlp.github.io/stanza/combined_models.html), and its word vectors, `pretrain/conll17.pt`, are those of the CoNLL 2017 shared task, released under CC BY-NC-SA 4.0 (http://hdl.handle.net/11234/1-1989) | yes | refused until you allow it | no | optional | words of English text with their parts of speech, lemmas, and dependency relations | - | stanza | `stanfordnlp/stanza-en@3485d1dd01841c4cace1834d8078395a6f5e4520` |

Refused until you allow it, for its license: `stanfordnlp/stanza-en`. [Licenses](../concepts.html#licenses) says why and how.

<a id="api-details"></a>

## Settings and programming details

Measure the words, sentences, parts of speech, clauses and word variety of a text.

`measures` has one row for the text: `words` and `sentences`, a count for each universal part of speech
(`pos_*`, which include punctuation and symbols), the mean words per sentence, `clauses` and the mean clauses
per sentence, and `mattr`, the moving-average type-token ratio over `mattr_window` words. Punctuation is not a
word; a contraction split by the parser, such as `don't` into `do` and `n't`, counts as its parts. A clause is
each sentence, plus each word with a `clause_deps` relation. Run the task once on each turn's text for the
measures of each turn.

Limits: the language is a setting with no guess, and only `en` is supported. Its accuracy is not evaluated. The
backends are different parsers and give different counts, so one analysis must stay with one of them.

`senselab.text.syntax(...)` runs the task once. `senselab.text.Syntax(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "text.syntax", "inputs": {"text": "<text>"}, "params": {"language": "en"}, "model": "url:https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl#sha256=1932429db727d4bff3deed6b34cfc05df17794f4a52eeb26cf8928f7c1a0fb85", "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `text` | `Text` | English text to measure, such as the text of one turn; run it once per turn. Give the text itself as a string (not a path), or a PlainText. |

### Settings

Params of `text.syntax`: the language, and how clauses and word variety are counted.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `language` | string | required | The language of the text: a code such as `en`, or its English name; of `en-US` only `en` counts. It is given, never guessed: only `en` is supported, and another language is refused, naming the supported ones. |
| `mattr_window` | integer (minimum 2) | `50` | The window of the moving-average type-token ratio, in words. A text with fewer words has no `mattr` (NaN, with `mattr_too_short` 1), never a value from a shorter window. |
| `clause_deps` | array of string | `["acl", "advcl", "ccomp", "conj", "csubj", "parataxis"]` | Universal Dependencies relations that head a clause besides the root of each sentence, counted in `clauses`. A label stands for its subtypes too (`acl` takes `acl:relcl`), and `conj` counts only a verb or a word with its own subject. `xcomp` is not in the default, so `I want to go` is one clause. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `spacy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (ISC) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | `language`: 'en' |
| `stanza` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | `language`: 'en' |

### Machine-readable

[text.syntax.json](text.syntax.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
