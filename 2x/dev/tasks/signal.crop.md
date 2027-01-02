# `signal.crop`

One piece of the recording or video per interval, each on its own timeline from zero.

**Helps answer:** [How do I prepare, cut and combine recordings for analysis?](../questions/preparing-recordings/index.html), [What is in the video, and when do events happen?](../questions/events-in-video/index.html)

**Used for:** Measuring only the participant's turns, a task segment or the windows of interest.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-signal-crop)

</div>

## What you get

### `clips` (list[Sequenced])

One piece of the recording or video per interval, each on its own timeline from zero.

- **Units:** As the input.
- **Time resolution:** Sample- or frame-exact.
- **Stored as:** `timestamps_ns` (ns), `mtime_ns` (ns), `absolute_start_ns` (ns)

### `extents` (Intervals)

The intervals actually cut, to put results back in place with `signal.place`.

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the input's clock.
- **Time resolution:** Sample-exact edges.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

## Example

```python
import senselab as sl

result = sl.signal.crop("path/to/series", spans)  # spans: values an earlier call returned
clips = result.outputs["clips"]
```

## Limits and accuracy

- An interval outside the recording is refused.
- A clip of a damaged video file can show wrong pictures, with nothing to mark it.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | Cuts a series in memory. | this Python | cpu | - | yes | - |
| `pyav` | Cuts a video without re-encoding it, in its own PyAV environment. | own env `av` | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Cut a series or a video at `spans`: one element per interval, in interval order, of the input's class.

An element holds the samples or frames in `[start, end)` (those at or after `start` and before `end`), widened by
`pad_s` on each side and stopped at the input's ends. It is identified by its samples or frames and is on its own
clock, whose zero is its first sample or frame; its absolute start, if the input's is known, is the input's plus
that instant. `extents` are the intervals cut, from the first sample's or frame's instant to the one after the
last; `signal.place` takes them to put results of the elements back on the input's clock. A span that starts
before the input or ends after it is refused, and so is a span on another clock than the input's. A span that holds
no sample is refused; one that holds no frame of a video has an `Absent` clip (`no-frames`) and its own extent.

A video is cut by the `pyav` backend, and nothing is written: a clip is its source file with a span on the
source's clock, and a clip of a clip is a span of the same source. A clip's identity is the root of its source's
frames in the span, so clips of equal frames cut from two containers, or at two spans, are one value; its audio
is not in it, and a task that reads the span's audio keys the span as well (`TaskSpec.span_keyed`). A clip cut
again is of its own source, whatever clip of equal frames was cut before (`TaskSpec.source_keyed`).

`senselab.signal.crop(...)` runs the task once. `senselab.signal.Crop(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "signal.crop", "inputs": {"series": "<path>", "spans": "<object>"}, "params": {}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `series` | `Sequenced` | The sound, other series, or video to cut. Give a path to a local file, read when the call runs, or the Accelerometry, Audio, RegularRecording or Video object. |
| `spans` | `Intervals` | The parts to cut out, on its clock. Give the Intervals object as its format schema gives it; a string is not read as a path. |

### Settings

Params of `signal.crop`: `pad_s`, the seconds each span is widened by on both sides.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `pad_s` | number (minimum 0.0) | `0.0` | Seconds added before and after each span. |

Constraints between inputs or settings:

- `{"kind": "inputs_agree", "ports": ["series", "spans"], "property": "clock_id"}`

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 3 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |
| `pyav` | 4 | (BSD-2-Clause) AND (BSD-2-Clause-Patent) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (BSD-3-Clause-Clear) AND (FTL OR GPL-2.0-or-later) AND (GPL-2.0-only) AND (GPL-2.0-or-later) AND (LGPL-2.1-or-later) AND (LGPL-3.0-or-later) AND (LGPL-3.0-or-later OR GPL-2.0-or-later) AND (MIT) AND (Zlib) | strong | every value |

### Machine-readable

[signal.crop.json](signal.crop.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 4.
