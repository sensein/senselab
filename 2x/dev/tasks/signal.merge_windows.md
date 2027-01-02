# `signal.merge_windows`

Intervals or events found in overlapping windows, joined into one result on the whole recording's timeline. Spans of one label that overlap or lie at most `gap_s` apart are chained into one; a chain of events is one event at its first time; a chain shorter than `min_duration_s` is dropped. With `score`, each has a score: `agreement` is the number of windows that hold a piece of it, divided by the number of windows with a result that cover its middle, at most 1; `max` and `mean` join the scores of its pieces, however long each is.

**Helps answer:** [What is in the video, and when do events happen?](../questions/events-in-video/index.html), [How do I prepare, cut and combine recordings for analysis?](../questions/preparing-recordings/index.html)

**Used for:** Combining event detections made clip by clip on a long recording into one list.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-signal-merge-windows)

</div>

## What you get

### `merged` (Timed)

Intervals or events found in overlapping windows, joined into one result on the whole recording's timeline. Spans of one label that overlap or lie at most `gap_s` apart are chained into one; a chain of events is one event at its first time; a chain shorter than `min_duration_s` is dropped. With `score`, each has a score: `agreement` is the number of windows that hold a piece of it, divided by the number of windows with a result that cover its middle, at most 1; `max` and `mean` join the scores of its pieces, however long each is.

- **Units:** `Intervals` with `start_ns`/`end_ns`, or `Events` with `time_ns` when the elements are events; integer nanoseconds on the windows' clock. With `score`, a column `score` (of events, their `value`): from 0 to 1 for `agreement`, else in the unit of the pieces' scores.
- **Time resolution:** The elements' own time step, unchanged (for example the model's grid in the `localize_events` pipeline).

### `absent` (Intervals)

The windows without a result, each labeled with why; empty when every window has one.

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the windows' clock.
- **Time resolution:** The windows as given.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

## Example

```python
import senselab as sl

pipeline = sl.Pipeline("dropouts_over_clips")
audio = pipeline.map(pipeline.input("audio", "list[Audio]"))
windows = pipeline.add(sl.signal.Windows(length_s=60.0), series=audio)
clips = pipeline.add(sl.signal.Crop(), series=audio, spans=windows.out.windows)
checked = pipeline.add(sl.signal.Qc(), series=pipeline.map(clips.out.clips))
merged = pipeline.add(  # a dropout cut by a clip boundary becomes one again
    sl.signal.MergeWindows(gap_s=0.001), elements=pipeline.gather(checked.out.gaps), windows=clips.out.extents
)
pipeline.output(merged=merged.out.merged)
results = sl.run(pipeline, sl.Dataset.from_records([{"id": "rec", "inputs": {"audio": "rec.wav"}}]))
```

## Limits and accuracy

- Spans or instants of one label closer than `gap_s` are merged, so two nearby events may become one.
- `agreement` says how far the windows agree, and is no confidence of a model. It is 1 where one window alone covers an event, so it means little where windows do not overlap. A long event can score 1 although windows over it found nothing, so compare the scores of events no longer than a window.
- Without `score`, scores of the pieces are left out.
- A window without a result adds nothing to `merged`; read `absent` to tell it from a window where nothing was found.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: plain signal processing, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Join the intervals or the events found in overlapping windows into one result on the windows' clock.

`elements` holds one `Intervals` or `Events` per row of `windows` (the `extents` of `signal.crop`), its times from
that window's start. An `Absent` element adds nothing to `merged`, as an element that found nothing adds nothing:
`absent` tells them apart, as that of `signal.place` does. It holds the windows whose element is absent, each
labeled `<class>:<cause>` (`content:too-long`), and is empty when none is. With every element absent `merged` is the
first's absence. Each element is placed at its window's start (as `signal.place` places it); then the spans of each
label that overlap or lie at most `gap_s` apart are chained into one (an event is a span of no length, and a chain
of events is one event at its first time), and a chain shorter than `min_duration_s` is dropped. `merged` is ordered
by time and label, and is on the elements' `time_step_ns`; elements of two kinds, on two steps, or events with
values are refused.

`merged` has no value columns, unless `score` asks for one, `score` (of events, their `value`). `agreement` is the
number of windows that hold a piece of the span, divided by the number of windows with a result that cover its
middle, or by the first number if that is larger. It says how far the windows agree, and is no confidence of a
model: it is 1 where one window alone covers the span, so it means little where windows do not overlap. A long span
can score 1 although windows over it found nothing, so compare the scores of spans no longer than a window.
`max` and `mean` join the `score` of the pieces in its unit, each piece counted once, however long it is; a span
with a piece without score (NaN) has none, and pieces without the column are refused.

`senselab.signal.merge_windows(...)` runs the task once. `senselab.signal.MergeWindows(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `elements` | `list[Timed]` | The intervals or events found in each window, with times from its start. Give a list of Events, Intervals, LayerEmbeddings or Transcript, at least one. |
| `windows` | `Intervals` | The windows, one per element: the `extents` of `signal.crop`. Give the Intervals object as its format schema gives it; a string is not read as a path. |

### Settings

Params of `signal.merge_windows`: the widest gap chained, the shortest span kept, and the score of a span.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `gap_s` | number (minimum 0) | required | The widest gap between two spans of one label that are chained into one, in seconds. |
| `min_duration_s` | number (minimum 0) | `0.0` | The shortest chained span kept, in seconds; 0 keeps every span, points included. |
| `score` | `"agreement"` or `"max"` or `"mean"` or null | `null` | The score of a merged span. `agreement`: the number of windows that hold a piece of it, divided by the number of windows with a result that cover its middle, at most 1. `max` or `mean`: the largest or the mean of the `score` of its pieces, however long each is. None: no score, and those of the pieces are left out. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 2 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[signal.merge_windows.json](signal.merge_windows.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 2.
