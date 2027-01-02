# `signal.segment`

Pieces of at most `max_s`, covering the series in order.

**Helps answer:** [How do I prepare, cut and combine recordings for analysis?](../questions/preparing-recordings/index.html), [How is the speech produced: rate, pauses, articulation?](../questions/speech-rate-and-pauses/index.html)

**Used for:** Cutting a long recording into pieces of at most `max_s`, at pauses where one fits.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-signal-segment)

</div>

## What you get

### `segments` (Intervals)

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the input's clock.
- **Time resolution:** Sample-exact edges.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

## Example

```python
import senselab as sl

result = sl.signal.segment("path/to/series", max_s=30.0, threshold=0.01)
segments = result.outputs["segments"]
```

## Limits and accuracy

- A pause is a run of at least `min_pause_s` with RMS level over `frame_s` below `threshold` in every channel; the cut is the middle of the last pause within `max_s` of the previous cut.
- Where no pause fits, the cut is the quietest sample in the second half of the longest piece.
- `threshold` is in the series' units, so it depends on the recording's gain.
- A series with no samples, or a `max_s` shorter than one sample, is refused.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: plain signal processing, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Pieces of a regular series of at most `max_s`, cut at pauses, as intervals on its clock.

A pause is a run of at least `min_pause_s` whose RMS level, over `frame_s`, is below `threshold` in every
channel. From each cut the last pause that fits in `max_s` is taken, and the cut is the middle sample of that
pause. Where no pause fits, the cut is the quietest
sample in the second half of the longest piece, counting such cuts in `forced_cuts` under
`senselab:validation`. The pieces cover the whole series without gap or overlap, in order. `signal.crop` cuts
them, and `signal.place` puts results of the pieces back on the series' clock. A series no longer than `max_s`
is one piece. Times are integer nanoseconds from the first sample, a piece ending at the sample after its last.

`senselab.signal.segment(...)` runs the task once. `senselab.signal.Segment(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "signal.segment", "inputs": {"series": "<path>"}, "params": {"max_s": 30.0, "threshold": 0.01}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `series` | `RegularSeries` | The sound or other evenly sampled series to divide. Give a path to a local file, read when the call runs, or the Accelerometry, Audio or RegularRecording object. |

### Settings

Params of `signal.segment`: the `max_s` longest piece and how a pause is found.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `max_s` | number (exclusiveMinimum 0) | required | The longest piece, in seconds; no piece is longer than this. |
| `threshold` | number (exclusiveMinimum 0) | required | A pause is a run of the RMS level below this, in the series' units. |
| `min_pause_s` | number (exclusiveMinimum 0) | `0.2` | The shortest run below `threshold` that counts as a pause, in seconds. |
| `frame_s` | number (exclusiveMinimum 0) | `0.02` | The window of the RMS level that a pause is read from, in seconds. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[signal.segment.json](signal.segment.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.

### What the record of a result counts

- The result's record, under `senselab:validation`, counts: `forced_cuts`, cuts at the quietest point in a stretch without a pause that fits, where no pause fit in the longest piece.
