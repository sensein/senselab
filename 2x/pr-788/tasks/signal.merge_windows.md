# `signal.merge_windows`

Intervals or events found in overlapping windows, joined into one result on the whole recording's timeline. Spans of one label that overlap or lie at most `gap_s` apart are chained into one; a chain of events is one event at its first time; a chain shorter than `min_duration_s` is dropped.

Helps answer: [What is in the video, and when do events happen?](../index.html#events-in-video), [How do I prepare, cut and combine recordings for analysis?](../index.html#preparing-recordings)

## What you get

### `merged` (Timed)

Intervals or events found in overlapping windows, joined into one result on the whole recording's timeline. Spans of one label that overlap or lie at most `gap_s` apart are chained into one; a chain of events is one event at its first time; a chain shorter than `min_duration_s` is dropped.

- **Units:** `Intervals` with `start_ns`/`end_ns`, or `Events` with `time_ns` when the elements are events; integer nanoseconds on the windows' clock.
- **Time resolution:** The elements' own time step, unchanged (for example the model's grid in the `localize_events` pipeline).




## What it is used for

Combining event detections made clip by clip on a long recording into one list.

## Limits

- Spans or instants of one label closer than `gap_s` are merged, so two nearby events may become one.

## Choosing a backend

The execution profile picks the backend: by default the first listed that serves the model.

| Backend | Pick it when | Runs in | Devices | GPU memory | Commercial use |
|---|---|---|---|---|---|
| `numpy` | The only backend: plain signal processing, no model. | this Python | cpu | - | yes |

This task loads no model.

## Example

```python
import senselab as sl

result = sl.signal.merge_windows(elements, windows, gap_s=1.0)  # elements, windows: values an earlier call returned
merged = result.outputs["merged"]
```

## API details

Join the intervals or the events found in overlapping windows into one result on the windows' clock.

`elements` holds one `Intervals` or `Events` per row of `windows` (the `extents` of `signal.crop`), its times from
that window's start; an `Absent` element adds nothing, and with every element absent the result is the first's
absence. Each element is placed at its window's start (as `signal.place` places it); then the spans of each label
that overlap or lie at most `gap_s` apart are chained into one (an event is a span of no length, and a chain of
events is one event at its first time), and a chain shorter than `min_duration_s` is dropped. The result has no
value columns, is ordered by time and label, and is on the elements' `time_step_ns`; elements of two kinds, on two
steps, or events with values are refused.

`senselab.signal.merge_windows(...)` runs the task once. `senselab.signal.MergeWindows(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "signal.merge_windows", "inputs": {"elements": "<object>", "windows": "<object>"}, "params": {"gap_s": 1.0}, "model": null, "backend_params": {}}`.

Inputs:

| Port | Type | Given as |
|---|---|---|
| `elements` | `list[Timed]` | a JSON value |
| `windows` | `Intervals` | the Intervals object as its format schema gives it; a string is not read as a path |

Params. Params of `signal.merge_windows`: the widest gap chained, `gap_s`, and the shortest span kept.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `gap_s` | number (minimum 0) | required | The widest gap between two spans of one label that are chained into one, in seconds. |
| `min_duration_s` | number (minimum 0) | `0.0` | The shortest chained span kept, in seconds; 0 keeps every span, points included. |

Backends in detail:

| Backend | Version | Code licence | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

Machine-readable: [signal.merge_windows.json](signal.merge_windows.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
