# `text.turn_markers`

Per turn: discourse markers, hedges, pronouns, politeness strategies and the share of content words taken up from the other speaker.

**Helps answer:** [What was said, and when?](../questions/what-was-said/index.html)

**Used for:** Describing how each speaker manages a conversation in words.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-text-turn-markers)

</div>

## What you get

### `markers` (Intervals)

Per turn: discourse markers, hedges, pronouns, politeness strategies and the share of content words taken up from the other speaker.

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the recording's clock; counts and a fraction.
- **Time resolution:** One row per turn.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

### `by_speaker` (Intervals)

Each speaker's rates per 100 words, politeness counts and mean lexical alignment.

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the recording's clock; rates, counts and a fraction.
- **Time resolution:** One row per speaker.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

## Example

```python
import senselab as sl

result = sl.text.turn_markers(transcript, speakers)  # transcript, speakers: values an earlier call returned
markers = result.outputs["markers"]
```

## Limits and accuracy

- The whole transcript is held in memory, so memory use grows with its length.
- Counts come from word lists, which do not read meaning or context.
- The packaged word lists are for English. A transcript that names no language is read as English, which the run says; one in another language is refused until `lexicon` gives the lists.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: counts and arithmetic, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Count the words of each turn that manage the conversation, and those taken up from the other speaker.

A segment of `transcript` is what one speaker said in one turn, and `speakers` says who: `text.turns` writes both.
`markers` has one row per turn, labeled with its speaker, backchannels left out: `turn` (the segment), `words`,
and counts of discourse markers, hedges, pronouns and each politeness strategy of Danescu-Niculescu-Mizil et al.
(2013) that a word list finds. `content_words` counts the turn's distinct words that are neither function words
nor filled pauses, and `lexical_alignment` is the share of them in the latest earlier turn of another speaker, NaN
without one. `by_speaker` has the rates per 100 words, the politeness counts and the mean alignment.

Limits: the whole transcript is held in memory, so memory use grows with its length. The packaged word lists are for
English. A transcript that names no language is read as English, which the run says; one in another language is
refused until the param `lexicon` gives the lists.

`senselab.text.turn_markers(...)` runs the task once. `senselab.text.TurnMarkers(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "text.turn_markers", "inputs": {"transcript": "<object>", "speakers": "<object>"}, "params": {}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `transcript` | `Transcript` | The transcript with one segment per turn, as `text.turns` gives it. Give the Transcript object as its format schema gives it; a string is not read as a path. |
| `speakers` | `Intervals` | Who said each segment: the `turns` of `text.turns`. Give the Intervals object as its format schema gives it; a string is not read as a path. |

### Settings

Params of `text.turn_markers`: the `lexicon` lists that replace the packaged English ones.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `lexicon` | object | `{}` | Word lists that replace the packaged English ones, by name: each a list of words or phrases. A list left out is the packaged one. |

Constraints between inputs or settings:

- `{"kind": "inputs_agree", "ports": ["transcript", "speakers"], "property": "clock_id"}`

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[text.turn_markers.json](text.turn_markers.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
