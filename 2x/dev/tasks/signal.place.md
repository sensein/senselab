# `signal.place`

Results computed on clips, joined back on the original recording's timeline.

**Helps answer:** [How do I prepare, cut and combine recordings for analysis?](../questions/preparing-recordings/index.html)

**Used for:** Analyzing pieces separately and reporting times in the whole recording.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-signal-place)

</div>

## What you get

### `placed` (Timed)

Results computed on clips, joined back on the original recording's timeline.

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the original clock.
- **Time resolution:** The coarsest grid of the joined results.

### `absent` (Intervals)

The spans whose clip gave no result, each labeled with why; empty when every clip did.

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the original clock.
- **Time resolution:** The spans as given.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

## Example

```python
import senselab as sl

pipeline = sl.Pipeline("transcribe_clips")
audio = pipeline.map(pipeline.input("audio", "list[Audio]"))
windows = pipeline.add(sl.signal.Windows(length_s=20.0), series=audio)
clips = pipeline.add(sl.signal.Crop(), series=audio, spans=windows.out.windows)
asr = pipeline.add(sl.audio.SpeechToText(), audio=pipeline.map(clips.out.clips))
placed = pipeline.add(sl.signal.Place(), elements=pipeline.gather(asr.out.transcript), spans=clips.out.extents)
pipeline.output(placed=placed.out.placed)
results = sl.run(pipeline, sl.Dataset.from_records([{"id": "rec", "inputs": {"audio": "rec.wav"}}]))
```

## Limits and accuracy

- Takes the `extents` of `signal.crop`, in order.
- Transcripts whose languages differ join to one whose language is `und`, which `audio.align` refuses. A short clip is easily heard in a wrong language, so give `language` to `audio.speech_to_text`.
- A clip without a result adds nothing to `placed`; read `absent` to tell it from a clip where nothing was found.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: plain signal processing, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Join timed results, one per span of `spans`, with each result's times moved by its span's start.

`spans` are the `extents` of `signal.crop`. The `i`th element is placed at the start of the `i`th span and its times
become times on the spans' clock. The joined result `placed` is on the coarsest `time_step_ns` of its elements, of
the elements' type: `Intervals`, `Events` or `Transcript`, whose extent covers every element's, and whose language
is the one its elements with text agree on, or `und`. A result with no times is joined as it is. An `Absent` element
adds nothing to `placed`, as an element that found nothing adds nothing: `absent` tells them apart. It holds the
spans whose element is absent, each labeled `<class>:<cause>` (`content:not-measured`), and is empty when none is.
With every element absent `placed` is the first's absence.

`senselab.signal.place(...)` runs the task once. `senselab.signal.Place(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `elements` | `list[Timed]` | The results of the parts, one per span, with times from the start of each part. Give a list of Events, Intervals, LayerEmbeddings or Transcript, at least one. |
| `spans` | `Intervals` | Where each part starts in the recording: the `extents` of `signal.crop`. Give the Intervals object as its format schema gives it; a string is not read as a path. |

### Settings

Params of `signal.place`: none.

No params.

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 3 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[signal.place.json](signal.place.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 3.
