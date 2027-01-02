# `audio.unwritten_speech`

Where someone speaks and no word is written near (`UNRECOGNIZED_SPEECH`).

**Helps answer:** [What private information is present, and how is it removed?](../questions/private-information/index.html), [What was said, and when?](../questions/what-was-said/index.html)

**Used for:** Finding what a transcript lacks before you rely on it: which parts to listen to, or to silence before sharing.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-audio-unwritten-speech)

</div>

## What you get

### `gaps` (Intervals)

Where someone speaks and no word is written near (`UNRECOGNIZED_SPEECH`).

- **Units:** `start_ns`/`end_ns`, integer nanoseconds; `duration_s` in s.
- **Time resolution:** The coarser grid of the two inputs.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

### `overlaps` (Intervals)

Where two or more people speak at once (`OVERLAPPED_SPEECH`), whether or not words are written there.

- **Units:** `start_ns`/`end_ns`, integer nanoseconds; `duration_s` in s.
- **Time resolution:** The coarser grid of the two inputs.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

## Example

```python
import senselab as sl

result = sl.audio.unwritten_speech(turns, transcript, margin_s=0.3)  # turns, transcript: values an earlier call returned
gaps = result.outputs["gaps"]
```

## Limits and accuracy

- It finds a minority of the words that are missing. In three meetings, each recorded in two ways, 2,959 of 14,236 words were not written. With `margin_s` at 0.3, at least half of a missing word was in a gap for 14 %, in an overlap for 28 %, and in either for 40 %. Most of the others are at the time of a word that was written.
- A smaller margin finds more and takes in more written words: at 0.1 s 24 % of the missing words were in gaps, with 6 % of the written ones; at 0.3 s 14 and 1.6 %; at 0.5 s 10 and 0.8 %.
- It is as good as the turns. In those meetings `audio.diarize` found half of the time in which people spoke at once, and 78 % of what it gave as such was right.
- Two empty lists do not say that nothing is missing: speech that neither the recognizer nor the diarizer heard is in neither. With words and no turns at all, a run warns that nothing was compared.
- Do not add the seconds of the two lists: people who speak at once where no word is written are in both.
- An overlap says that words may be missing, not that they are. A sound that the diarizer takes for speech counts as unwritten too.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

List where someone speaks and the transcript has no word, and where two or more people speak at once.

`turns` says who speaks when, labeled by speaker, as `audio.diarize` gives it. `gaps` holds the stretches of the
turns farther than `margin_s` from every word, labeled `UNRECOGNIZED_SPEECH`. A word without a time counts from the
end of the timed word before it to the start of the one after it, or to the edge of its segment, and as nowhere
when these have no time; a segment without words counts whole. `overlaps` holds the stretches in which turns of two
or more speakers overlap, labeled `OVERLAPPED_SPEECH`, whether or not a word is written there: a transcript of one
line of words may lack those of the others. The rows of each are apart and in time order, but a time can be in a gap
and in an overlap. `duration_s` is how long each lasts. With words and no turns both are empty, and a note counts
the words (`words_without_speech`): there was no speech to compare.

`senselab.audio.unwritten_speech(...)` runs the task once. `senselab.audio.UnwrittenSpeech(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "audio.unwritten_speech", "inputs": {"turns": "<object>", "transcript": "<object>"}, "params": {"margin_s": 0.3}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `turns` | `Intervals` | Who speaks when, labeled by speaker, as `audio.diarize` gives it. Keep the overlaps: Sortformer gives them without a setting, and pyannote with `backend_params={"pyannote": {"exclusive": False}}`. Give the Intervals object as its format schema gives it; a string is not read as a path. |
| `transcript` | `Transcript` | The transcript of the recording, with the times of its words. Give the Transcript object as its format schema gives it; a string is not read as a path. |

### Settings

Params of `audio.unwritten_speech`: how far from a word speech still counts as written.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `margin_s` | number (minimum 0) | required | Seconds before and after each word in which speech counts as written, as the times of words are not exact. |

Constraints between inputs or settings:

- `{"kind": "inputs_agree", "ports": ["turns", "transcript"], "property": "clock_id"}`

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[audio.unwritten_speech.json](audio.unwritten_speech.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.

### What the record of a result counts

- The result's record, under `senselab:validation`, counts: `words_without_speech`, words of a transcript whose turns have nobody speaking: none was compared.
