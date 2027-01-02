# `metrics.expected_words`

What was said of each expected word (`status`): it was said `as_expected`, `replaced` by another word, or `left_out`. A said word that stands for no expected one is `added`. `expected` and `said` are the two words, and `span` is when the word was said.

**Helps answer:** [What was said, and when?](../questions/what-was-said/index.html), [How well does a model do on my data?](../questions/evaluating-models/index.html)

**Used for:** Checking a reading passage or a sentence to repeat, word by word: which words to listen to, and where in the recording they are. The counts of `status` give the share of the text that was said and the word error rate, as in the example.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-metrics-expected-words)

</div>

## What you get

### `words` (WordComparison)

- **Units:** Words as written. `span` has `start_ns` and `end_ns` in integer nanoseconds, on the clock of the transcript, and is None for a word left out and for one without a time in the transcript.
- **Time resolution:** One row per expected word and one per added word, in the order of the texts.
- **Stored as:** `start_ns` (ns), `end_ns` (ns)

## Example

```python
import senselab as sl

said = sl.audio.speech_to_text("reading.wav").outputs["transcript"]
words = sl.metrics.expected_words(said, "The train to the coast was late again.").outputs["words"]
for status, expected, heard, span in zip(words.status, words.expected, words.said, words.span):
    print(status, expected, heard, span)

# Your rules, from the counts: the share of the text that was said, and the word error rate.
expected_count = len(words.status) - words.status.count("added")
share_said = words.status.count("as_expected") / expected_count
error_rate = (len(words.status) - words.status.count("as_expected")) / expected_count
```

## Limits and accuracy

- The table compares the transcript, not the speech: a mistake of the recognizer looks like one of the reader, and a recognizer that tidies speech hides repetitions.
- The words of all speakers count, an examiner's too, so give the transcript of one speaker.
- Only the words are compared. Their times decide nothing, so a pause does not change which word counts.
- The words are matched with the fewest edits (words replaced, left out, or added), and of these matches with the most words as expected. If the whole text was said in order, every word is `as_expected`, each the first time it can be, and all else is `added`: of `I went, I went home` for `I went home` the first `I went` counts. Of one word said several times in a row the first counts. Of two words that changed places the one said first is `as_expected`, and the other is both `left_out` and `added`.
- A text read twice therefore shows the first reading, and the second as `added`. If the second reading has no mistake, a word that was wrong in the first is taken from the next place it is said, and the words after it from there on; the wrong word is then `added`, not `replaced`. With mistakes in both, the words shown can come from either. To judge each reading, cut the recording between them.
- Of a text read in part the rest is `left_out`. Whether enough was read is your rule, from the counts.
- Fillers such as `um`, words broken off, and what a recognizer writes in brackets are words like any other: most are `added`, but one said where an expected word is missing stands as its replacement. Of several words said at one place the first is shown as the replacement: of `the um dog sat` for `the cat sat`, `cat` is `replaced` by `um`, with its time, and `dog` is `added`.
- A number written `20` and `twenty`, or two spellings of a word, are different words, and so are `cowshed` and `cow shed`, `dont` and `don't`, and `cafe` and `café`. Case and punctuation do not count.
- Signs are ignored: `-5` and `5%` are the word `5`, so of `5 percent off`, said as `5% off`, `percent` is `left_out`.
- In scripts written without spaces each letter is a word, with the time of the transcript's word it is part of. So are the parts of a compound such as `ice-cream`.
- The rate from the counts can differ from that of `metrics.wer`, which always takes `cowshed` and `cow shed` as equal. By default it also rewrites English numbers and spellings and leaves out fillers; with `normalise="none"` it counts a difference in case or punctuation as an error.
- An hour of speech, 9,000 words, takes about 5 seconds and 0.1 GB of memory; both grow with the square of the length.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: an alignment of the words, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Compare a `said` transcript with an `expected` text, word by word.

`words` has a row for each expected word: said `as_expected`, `replaced` by another, or `left_out`. A said word that
stands for none has a row too, `added`. The rows are those with the fewest edits, that is words replaced, left out,
or added, and of these those with the most words `as_expected`. `span` is the time of the said word, None where the
transcript gives none.

Only the words are compared: their times decide nothing, and are passed on.

Words are compared without case and punctuation. Fillers, repeated words and what stands in brackets count. In
scripts written without spaces, such as Chinese, Japanese and Thai, each letter is a word. When a word of the
transcript is several here, such as `ice-cream`, each has the time of the whole.

With no word said every expected word is `left_out`, and with an empty expected text every said word is `added`.

Where several alignments are equally good, the one shown is found from the end of both texts: at each step a said
word is `added` if it can be, else an expected word is `left_out` if it can be, else the two stand together.

`senselab.metrics.expected_words(...)` runs the task once. `senselab.metrics.ExpectedWords(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "metrics.expected_words", "inputs": {"said": "<object>", "expected": "<text>"}, "params": {}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `said` | `Transcript` | The transcript of what was said. Give the Transcript object as its format schema gives it; a string is not read as a path. |
| `expected` | `Text` | The text that should have been said, such as a reading passage. Give the text itself as a string (not a path), or a PlainText. |

### Settings

Base for a task's params.

No params.

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[metrics.expected_words.json](metrics.expected_words.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
