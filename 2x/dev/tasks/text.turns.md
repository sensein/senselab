# `text.turns`

The transcript divided into one segment per turn or backchannel, in start order.

**Helps answer:** [Who is speaking, and when?](../questions/who-is-speaking-and-when/index.html), [How is the speech produced: rate, pauses, articulation?](../questions/speech-rate-and-pauses/index.html)

**Used for:** Turning a timed transcript and a diarization into turns, for talk time and other conversation measures.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-text-turns)

</div>

## What you get

### `transcript` (Transcript)

The transcript divided into one segment per turn or backchannel, in start order.

- **Units:** Text; each word has a span, `start_ns`/`end_ns`, integer nanoseconds.
- **Time resolution:** Word by word.
- **Stored as:** `time_step_ns` (ns), `start_ns` (ns), `end_ns` (ns)

### `turns` (Intervals)

Who holds each turn or backchannel.

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the recording's clock; speaker labels and flags.
- **Time resolution:** One row per segment.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

### `units` (Intervals)

Each speaker's inter-pausal units: words less than `pause_s` apart.

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the recording's clock; speaker labels and flags.
- **Time resolution:** One row per unit.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

### `by_speaker` (Intervals)

Each speaker's turns and backchannels: counts, rates per minute, seconds spoken and their share.

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the recording's clock; counts, times in `s` and fractions.
- **Time resolution:** One row per speaker.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

## Example

```python
import senselab as sl

result = sl.text.turns(transcript, speakers)  # transcript, speakers: values an earlier call returned
transcript = result.outputs["transcript"]
```

## Limits and accuracy

- The whole transcript is held in memory, so memory use grows with its length.
- Needs a transcript with word times, and speaker spans on the same clock.
- The packaged backchannel words are for English. A transcript that names no language is read as English, which the run says; one in another language is refused until `lexicon` gives the list.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: counts and arithmetic, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Divide a transcript of timed words into the turns and backchannels of its speakers.

`speakers` says who spoke when: one row per word of the transcript, or longer spans such as a diarization's, of
which a word takes the one it overlaps most. Words of a speaker less than `pause_s` apart are an inter-pausal unit
(`units`). A short unit is a `backchannel` when it is made of the lexicon's `backchannel` words or lies wholly
inside others' speech, does not answer a question, and leaves another speaker talking. A question whose speaker has
since gone on to another unit is not one it answers. The other units make turns: a turn lasts until another
speaker's unit outlasts it, and one wholly inside it is an `embedded` turn.

`transcript` has one segment per turn or backchannel, in start order, and `turns` its row for row speaker: the
other `text.*` conversation tasks take the two together. `by_speaker` has one row per speaker, over the turns
and backchannels: counts, rates per minute of the conversation, seconds spoken and their share, and `labelled_s`,
the seconds `speakers` gives them.

Limits: the whole transcript is held in memory, so memory use grows with its length. The packaged `backchannel`
words are for English. A transcript that names no language is read as English, which the run says; one in another
language is refused until the param `lexicon` gives the list.

`senselab.text.turns(...)` runs the task once. `senselab.text.Turns(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "text.turns", "inputs": {"transcript": "<object>", "speakers": "<object>"}, "params": {}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `transcript` | `Transcript` | The transcript of the conversation, with the time of each word. Give the Transcript object as its format schema gives it; a string is not read as a path. |
| `speakers` | `Intervals` | Who spoke when: a row per word, or spans such as the speaker turns of `audio.diarize`. Give the Intervals object as its format schema gives it; a string is not read as a path. |

### Settings

Params of `text.turns`: the pause that ends an inter-pausal unit, and what counts as a backchannel.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `lexicon` | object | `{}` | Word lists that replace the packaged English ones, by name: each a list of words or phrases. A list left out is the packaged one. |
| `pause_s` | number (exclusiveMinimum 0) | `0.2` | Silence of at least this many seconds between two words of a speaker ends an inter-pausal unit. |
| `backchannel_max_s` | number (minimum 0) | `1.0` | The longest backchannel, in seconds. |
| `backchannel_max_words` | integer (minimum 0) | `3` | The longest backchannel, in words; 0 finds none. |
| `backchannel_window_s` | number (minimum 0) | `1.0` | After a backchannel another speaker is talking, or starts within this many seconds. |

Constraints between inputs or settings:

- `{"kind": "inputs_agree", "ports": ["transcript", "speakers"], "property": "clock_id"}`

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[text.turns.json](text.turns.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
