# `text.disfluencies`

Each filled pause, repetition, cut-off word and prolongation, with the silence around filled pauses.

**Helps answer:** [How is the speech produced: rate, pauses, articulation?](../questions/speech-rate-and-pauses/index.html)

**Used for:** Measuring fluency in conversational speech.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-text-disfluencies)

</div>

## What you get

### `disfluencies` (Intervals)

Each filled pause, repetition, cut-off word and prolongation, with the silence around filled pauses.

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the recording's clock; event labels, times in `s` and counts of words.
- **Time resolution:** One row per event, from word times.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

### `by_speaker` (Intervals)

Each speaker's counts of disfluencies and their rates per 100 words and per minute spoken.

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the recording's clock; counts and rates.
- **Time resolution:** One row per speaker.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

## Example

```python
import senselab as sl

result = sl.text.disfluencies(transcript, speakers)  # transcript, speakers: values an earlier call returned
disfluencies = result.outputs["disfluencies"]
```

## Limits and accuracy

- The whole transcript is held in memory, so memory use grows with its length.
- Finds only what the transcript holds: a recognizer that drops filled pauses leaves them uncounted.
- The packaged word lists are for English. A transcript that names no language is read as English, which the run says; one in another language is refused until `lexicon` gives the lists.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: counts and arithmetic, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Find the disfluencies in what each speaker said, over the times of their words.

A segment of `transcript` is what one speaker said in one turn, and `speakers` says who: `text.turns` writes both.
Backchannels are left out. `disfluencies` has one row per event, in start order, labeled `filled_pause_uh`,
`filled_pause_um`, `filled_pause_other`, `repetition` (words said again at once, filled pauses between them
skipped), `cutoff` (a word that breaks off) or `prolongation`. Its `turn` is the segment, `word` the place of its
first word there and `words` how many it spans; a filled pause has the silence `pause_before_s` and
`pause_after_s` it, NaN at the turn's edge, and `speaker_follows`, 1 when another speaker is heard after it; a
prolongation has its `zscore`. `by_speaker` has the counts, their rates per 100 words and per minute spoken, and
the filled pauses by place in the turn and by what follows.

Limits: the whole transcript is held in memory, so memory use grows with its length. The packaged word lists, of
filled pauses above all, are for English. A transcript that names no language is read as English, which the run
says; one in another language is refused until the param `lexicon` gives the lists.

`senselab.text.disfluencies(...)` runs the task once. `senselab.text.Disfluencies(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "text.disfluencies", "inputs": {"transcript": "<object>", "speakers": "<object>"}, "params": {}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `transcript` | `Transcript` | The transcript with one segment per turn, as `text.turns` gives it. Give the Transcript object as its format schema gives it; a string is not read as a path. |
| `speakers` | `Intervals` | Who said each segment: the `turns` of `text.turns`. Give the Intervals object as its format schema gives it; a string is not read as a path. |

### Settings

Params of `text.disfluencies`: the repeats and prolongations looked for, and the pause beside a filled pause.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `lexicon` | object | `{}` | Word lists that replace the packaged English ones, by name: each a list of words or phrases. A list left out is the packaged one. |
| `repetition_max_words` | integer (minimum 0) | `3` | The longest immediate repeat looked for, in words; 0 finds none. |
| `prolongation_z` | number (exclusiveMinimum 0) | `2.0` | A word is prolonged when its duration per letter is over this many standard deviations above the mean of its speaker. |
| `prolongation_min_words` | integer (minimum 2) | `10` | The fewest words of a speaker prolongations are looked for in. |
| `silent_pause_s` | number (minimum 0) | `0.2` | A silence of at least this many seconds beside a filled pause is a pause, in `by_speaker`. |

Constraints between inputs or settings:

- `{"kind": "inputs_agree", "ports": ["transcript", "speakers"], "property": "clock_id"}`

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[text.disfluencies.json](text.disfluencies.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
