# `audio.redact`

The recording with the identifying words silenced or replaced by a tone.

**Helps answer:** [What private information is present, and how is it removed?](../questions/private-information/index.html)

**Used for:** Sharing recordings with names, places and other identifiers removed.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-audio-redact)

</div>

## What you get

### `audio` (Audio)

The recording with the identifying words silenced or replaced by a tone.

- **Units:** Audio samples, at the input's sampling rate.
- **Time resolution:** Masks start and end at the word times of the transcript, widened by `pad_s`; with `expand_to_neighbors`, from the end of the word before to the start of the word after in time.
- **Stored as:** `timestamps_ns` (ns), `mtime_ns` (ns), `absolute_start_ns` (ns)

### `masked` (Intervals)

Where the audio was masked, labeled by the category of what was removed.

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the audio's clock.
- **Time resolution:** Sample-exact edges.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

## Example

```python
import senselab as sl

result = sl.audio.redact("path/to/audio", spans, transcript, pad_s=0.1, fill='silence')  # spans, transcript: values an earlier call returned
audio = result.outputs["audio"]
```

## Limits and accuracy

- It removes only what the spans name, at the precision of the transcript's word times; align the transcript first for word-precise masks.
- The times of an aligned word can miss its first and last sounds, which then stay audible unless `pad_s` covers them. With `mms`, 0.3 covers 99.7 % of words of read English to within 5 ms, but only 85 to 86 % in meetings, and 79 to 85 % when people talk at once. With `qwen-aligner`, the words of all speakers of meetings in one transcript, and a table microphone, 0.3 left 10.5 % of words audible in part and 1.6 % wholly outside the mask; with `expand_to_neighbors` it was 2.4 and 0.7 %.
- With `expand_to_neighbors`, a mask runs from the end of the word before to the start of the word after, in time and whoever speaks, widened by `pad_s`. The first and the last word are masked to the start and the end of the recording. It leaves less of a name audible than `pad_s` alone, but it is no guarantee. With word times of `mms` and `pad_s` at 0.3, more than 5 ms of a word stayed outside the mask for none of 9,467 words of read English. In meetings it was 0.6 % of words at a headset and 2.1 % at a table microphone, and when people talked at once 0.7 and 9.2 %.
- Where the time of the word or of one near it is wrong, a whole word can stay audible: at the table microphone, when people talked at once, 82 of 2,252 words were wholly outside the mask, the longest of 3.5 s. Listen to the result before you share it. With `mms` and the words of all speakers in one transcript, 8.8 % of words were audible in part there, and 3.0 % were wholly outside the mask.
- For more safety, let the span take in the words before and after too, with `expand_to_neighbors` on. In the same meetings this left 0 and 0.4 %, and when people talked at once 0.1 and 3.6 %; it hides those words too.
- A segment can have a wrong time, and a name in it is then masked at the wrong place. `mask_doubtful_times` finds segments too short for their text, two neighbors out of order, and speech in no segment, and masks more there. A segment with a wrong time that is long enough is not found, nor is the first of two in a row that were both put too late.
- It also masks the silence beside a word, however long, and speech there that has no word times. A transcript without word times is masked whole, so align it first.
- The voice itself still identifies the speaker.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Mask the audio where the words that `spans` touch are spoken, and return where.

`spans` are character spans over the transcript's text, its segments' texts joined by one space. Masking is at
the resolution of the transcript: letters and digits are compared casefolded under NFKC, punctuation and spaces
ignored. Where a segment's words spell the same as its text, each letter is spoken where its word is; otherwise
(a segment with no words, or words that spell something else), and for a word with no time, a letter is spoken
within the segment's span joined with the times of all its words. So a segment span must cover all of the
segment's speech; for word-precise masks, align the transcript first. A span's mask runs from the earliest start
to the latest end of the places it touches, grown by the transcript's `time_step_ns` (when coarser than a sample;
that is the grid of the times, and a model's timing error is what `pad_s` covers) and by `pad_s`, and clamped to
the recording. Masks that overlap or touch merge, their labels joined by `+`. A mask starts at the sample holding
its start and ends after the sample holding its end, in every channel.

With `expand_to_neighbors` a span's mask runs instead from the last word that ends before those places to the first
word that starts after them, in time and whoever speaks, grown in the same way. A silence there is masked, however
long. A word that overlaps the places, has no time, no duration or no letter is passed over, and so is a segment
without words; when no word is left, the mask goes to the start or the end of the recording. So masked words in a
row are one mask, and a transcript without words is masked whole.

With `mask_doubtful_times` the times of the segments are checked against the text and the sound (`segment_times`).
A span that touches a segment whose time cannot be right is masked from the last segment before it that has a right
one to the first after it, or the edge of the recording. A stretch outside every segment that is as loud as speech
is masked whole, labeled `UNRECOGNIZED_SPEECH`.

A span that cannot be placed fails its item with no audio: one that touches no letter, a touched place with no
time, no duration or outside the audio, words whose times do not follow the text, and spans over another text.
The error names offsets, never text. A transcript on another clock than the audio's is refused before the item
runs. `masked` has one interval per merged mask, on the audio's clock.

`senselab.audio.redact(...)` runs the task once. `senselab.audio.Redact(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "audio.redact", "inputs": {"audio": "<path>", "spans": "<object>", "transcript": "<object>"}, "params": {"pad_s": 0.1, "fill": "silence"}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `audio` | `Audio` | The recording to mask. Give a path to a local file, read when the call runs, or the Audio object. |
| `spans` | `TextSpans` | The parts of the text to mask, as `text.pii_spans` gives them: positions in the transcript's text, its segments joined by one space. Give the TextSpans object as its format schema gives it; a string is not read as a path. |
| `transcript` | `Transcript` | The transcript of the recording, with the times of its words or segments. Give the Transcript object as its format schema gives it; a string is not read as a path. |

### Settings

Params of `audio.redact`: how far a mask reaches, its `fill`, and whether doubtful times widen it.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `pad_s` | number (minimum 0) | required | Seconds each mask grows by on both sides; masks that then overlap or touch are one. |
| `fill` | `"silence"` or `"bleep"` | required | `silence` writes zeros; `bleep` writes a sine at `bleep_hz` scaled to the peak of the samples it replaces. |
| `bleep_hz` | number (exclusiveMinimum 0) or null | `null` | The bleep's frequency in Hz, given with `fill` `bleep` and only then. |
| `expand_to_neighbors` | boolean | `false` | Mask from the end of the word before to the start of the word after in time, whoever speaks them, widened by `pad_s`. With no such word, the mask goes to the start or the end of the recording. |
| `mask_doubtful_times` | boolean | `false` | Mask more where the times of the segments cannot be right. A span in a segment too short for its text, or out of order with a neighbor, is masked from the end of the last right segment before to the start of the first right one after; speech outside every segment is masked whole, as no span can be in it. |

Constraints between inputs or settings:

- `{"kind": "inputs_agree", "ports": ["audio", "transcript"], "property": "clock_id"}`

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 3 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[audio.redact.json](audio.redact.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 3.
