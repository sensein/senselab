# `audio.redact`

The recording with the identifying words silenced or replaced by a tone.

Helps answer: [What private information is present, and how is it removed?](../index.html#private-information)

## What you get

### `audio` (Audio)

The recording with the identifying words silenced or replaced by a tone.

- **Units:** Audio samples, at the input's sampling rate.
- **Time resolution:** Masks start and end at the word times of the transcript, widened by `pad_s`.
- **Stored as:** `timestamps_ns` (ns), `mtime_ns` (ns), `absolute_start_ns` (ns)



### `masked` (Intervals)

Where the audio was masked, labelled by the category of what was removed.

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the audio's clock.
- **Time resolution:** Sample-exact edges.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)



## What it is used for

Sharing recordings with names, places and other identifiers removed.

## Limits

- It removes only what the spans name, at the precision of the transcript's word times; align the transcript first for word-precise masks.
- The voice itself still identifies the speaker.

## Choosing a backend

The execution profile picks the backend: by default the first listed that serves the model.

| Backend | Pick it when | Runs in | Devices | GPU memory | Commercial use |
|---|---|---|---|---|---|
| `numpy` | The only backend: no model. | this Python | cpu | - | yes |

This task loads no model.

## Example

```python
import senselab as sl

result = sl.audio.redact("path/to/audio", spans, transcript, pad_s=0.1, fill='silence')  # spans, transcript: values an earlier call returned
audio = result.outputs["audio"]
```

## API details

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

A span that cannot be placed fails its item with no audio: one that touches no letter, a touched place with no
time, no duration or outside the audio, words whose times do not follow the text, and spans over another text.
The error names offsets, never text. A transcript on another clock than the audio's is refused before the item
runs. `masked` has one interval per merged mask, on the audio's clock.

`senselab.audio.redact(...)` runs the task once. `senselab.audio.Redact(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "audio.redact", "inputs": {"audio": "<path>", "spans": "<object>", "transcript": "<object>"}, "params": {"pad_s": 0.1, "fill": "silence"}, "model": null, "backend_params": {}}`.

Inputs:

| Port | Type | Given as |
|---|---|---|
| `audio` | `Audio` | a path to a local file, read when the call runs, or the Audio object |
| `spans` | `TextSpans` | the TextSpans object as its format schema gives it; a string is not read as a path |
| `transcript` | `Transcript` | the Transcript object as its format schema gives it; a string is not read as a path |

Params. Params of `audio.redact`: the `pad_s` each mask grows by, the `fill` and for a bleep its `bleep_hz`.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `pad_s` | number (minimum 0) | required | Seconds each mask grows by on both sides; masks that then overlap or touch are one. |
| `fill` | `"silence"` or `"bleep"` | required | `silence` writes zeros; `bleep` writes a sine at `bleep_hz` scaled to the peak of the samples it replaces. |
| `bleep_hz` | number (exclusiveMinimum 0) or null | `null` | The bleep's frequency in Hz, given with `fill` `bleep` and only then. |

Constraints between inputs or params:

- `{"kind": "inputs_agree", "ports": ["audio", "transcript"], "property": "clock_id"}`

Backends in detail:

| Backend | Version | Code licence | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 2 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

Machine-readable: [audio.redact.json](audio.redact.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 2.
