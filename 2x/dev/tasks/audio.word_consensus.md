# `audio.word_consensus`

One transcript of the recording, with every word that any recognizer read. Where they read different words at one place it has the one that most read, and of equally many that of the transcript you list first.

**Helps answer:** [What was said, and when?](../questions/what-was-said/index.html), [How well does a model do on my data?](../questions/evaluating-models/index.html)

**Used for:** One transcript to work with where no single recognizer is good enough, and the words to check by hand: those that few recognizers read, or that they place at different times. Which agreement is enough and whose times to use are your choice, made from `agreement` as in the example, without running a recognizer again.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-audio-word-consensus)

</div>

## What you get

### `transcript` (Transcript)

One transcript of the recording, with every word that any recognizer read. Where they read different words at one place it has the one that most read, and of equally many that of the transcript you list first.

- **Units:** Text; each word has a span, `start_ns`/`end_ns`, the medians of the recognizers' starts and ends in integer nanoseconds, and none where no recognizer gave a time. Where the medians run against the order of the words, neighbors share one.
- **Time resolution:** One segment. The grid of the times is the coarsest of the transcripts.
- **Stored as:** `time_step_ns` (ns), `start_ns` (ns), `end_ns` (ns)

### `agreement` (WordAgreement)

Per word of `transcript`: the share of the recognizers that read it (`agreement`), how many read any word at that place (`read_by`) and how many of them timed it (`timed_by`), and how far their starts and ends lie apart, and how far the word was moved from their median to keep the words in order (`moved_s`). Then per word and recognizer what it read there: `text`, `span`, `confidence`, and whether it is the word of `transcript` (`agrees`).

- **Units:** `agreement` is a fraction, from 0 to 1, of the recognizers whose transcript was not absent, one that heard nothing included. `start_spread_s` and `end_spread_s` are in s, the latest less the earliest, NaN where fewer than two gave a time. `moved_s` is in s, 0 for a word that was not moved and NaN for one without a time. `span` is in integer nanoseconds.
- **Time resolution:** One row per word, the same rows as the words of `transcript`, and one per word and recognizer: `word` is the row of the word and `recognizer` the place, from 0, of the transcript in your list.
- **Stored as:** `start_ns` (ns), `end_ns` (ns)

## Example

```python
import numpy
import senselab as sl

whisper = sl.audio.speech_to_text("interview.wav").outputs["transcript"]
model = "Qwen/Qwen3-ASR-1.7B@7278e1e70fe206f11671096ffdd38061171dd6e5"
qwen = sl.audio.speech_to_text("interview.wav", model=model).outputs["transcript"]
outputs = sl.audio.word_consensus([whisper, qwen]).outputs
agreement = outputs["agreement"]
words = [word for segment in outputs["transcript"].segments for word in segment.children]

# Your rules: the words both read, each at the time the second recognizer gave it.
times = {word: span for word, who, span in zip(agreement.word, agreement.recognizer, agreement.span) if who == 1}
for i in numpy.flatnonzero(agreement.agreement == 1):
    print(words[i].text, times[i], agreement.start_spread_s[i])
```

## Limits and accuracy

- Agreement is not accuracy: recognizers trained on similar data make the same mistakes.
- A word that one recognizer made up is in `transcript` too, with a low `agreement`; no word is left out for you, but one that is only a symbol, such as `&` or `♪`, leaves no reading.
- All transcripts must be of one recording, as made by `audio.speech_to_text` from the same file. Recognizers that tidy speech lower the agreement on fillers and repetitions that were said.
- Where people speak at once and the recognizers write one after the other, the times run against the order of the words. They are then put in order, which can move a word by many seconds though all agree on it: `moved_s` says how far. The recognizers' own times are in `span`.
- What a recognizer writes in brackets, such as `[laughter]` or `<unk>`, is a word like any other, since a name can stand there too.
- A number written `20` and `twenty`, or two spellings of a word, are different words.
- In scripts written without spaces each letter is a word, with the time of the recognizer's word it is part of. So are the parts of a compound such as `ice-cream`. A compound in one word, such as `cowshed`, does not agree with `cow shed`: one of these two words then stands alone, with a low `agreement`.
- An hour of speech from three recognizers, 10,000 words each, takes about 25 seconds; time grows with the square of the length. Cut longer recordings into parts first.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: an alignment of the words, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Make one transcript of several recognizers' `transcripts` of one recording, and say how far they agree.

The transcripts are aligned as sequences of words, and times only decide between alignments that are equally good.
`transcript` has every word that any recognizer read, in one segment. Where they read different words at one place
it has the one that most read, written as most wrote it, and of equally many that of the transcript listed first.
`agreement` has a row for each word of `transcript`: which share of the recognizers read it, how many timed it and
how far these times lie apart. It also has what each recognizer read there, and when. No word is left out for a low
agreement: choose the words, or a recognizer whose times to use, from `agreement`.

A word starts at the median of the recognizers' starts and ends at the median of their ends. Where these run against
the order of the words, neighbors share one median, and `moved_s` of `agreement` says how far each was moved. A word
nobody timed has no time.

Words are compared without case and punctuation. Fillers, repeated words and what stands in brackets count. In
scripts written without spaces, such as Chinese, Japanese and Thai, each letter is a word. When a recognizer's word
is several here, such as `ice-cream`, each has the time of the whole.

A transcript without words counts as a recognizer that heard nothing. An `Absent` one is named in `absent_source`
and does not count; with every one absent, or one whose cause is the environment's, both outputs are that absence.

`language` is the one the transcripts name, and `und` when they name several. Time grows with the product of the
lengths of the transcripts, and memory with a quarter of a byte for each such product.

`senselab.audio.word_consensus(...)` runs the task once. `senselab.audio.WordConsensus(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `transcripts` | `list[Transcript]` | The transcripts of one recording by several recognizers. Give a list of Transcript, at least one. |

### Settings

Params of `audio.word_consensus`: how long a word is that a recognizer gave as one instant.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `point_width_s` | number (minimum 0) | `0.0` | Seconds a word lasts, centered, where a recognizer gave its start and end as one instant. With 0 it stays an instant. It changes the times and spreads of the result, but not `span` of the agreement. |

Constraints between inputs or settings:

- `{"kind": "inputs_agree", "ports": ["transcripts", "transcripts"], "property": "clock_id"}`

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[audio.word_consensus.json](audio.word_consensus.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
