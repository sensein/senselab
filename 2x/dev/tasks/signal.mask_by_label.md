# `signal.mask_by_label`

One channel per label: the signal inside that label's spans, silence outside.

**Helps answer:** [How do I prepare, cut and combine recordings for analysis?](../questions/preparing-recordings/index.html)

**Used for:** Giving each speaker of a diarization a channel of their own, for example for `audio.turn_taking`.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-signal-mask-by-label)

</div>

## What you get

### `masked` (RegularSeries)

- **Units:** The input's units.
- **Time resolution:** The input's sampling rate and length.
- **Stored as:** `timestamps_ns` (ns), `mtime_ns` (ns), `absolute_start_ns` (ns)

## Example

```python
import senselab as sl

result = sl.signal.mask_by_label("path/to/series", spans)  # spans: values an earlier call returned
masked = result.outputs["masked"]
```

## Limits and accuracy

- A mask separates no sources: where labels overlap, each of their channels holds the mixed signal.
- The whole signal is held in memory, once for each channel, so memory grows with its length.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: gains with a raised-cosine ramp, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Give each label of `spans` a channel of a one-channel series: the series inside its spans, silence outside.

With speaker turns, as `audio.diarize` gives them, each speaker has a channel. A channel is named by its label
and is the series times a gain of 1 inside the label's spans, with a raised-cosine ramp of `ramp_s` outside each
edge. Where labels overlap the series is in each of their channels: a mask separates no sources. The result keeps
the series' rate, length, clock and class; a class that cannot hold that many channels is refused. The whole
series is held in memory, once for each channel and more while masking, so memory grows with its length.

`senselab.signal.mask_by_label(...)` runs the task once. `senselab.signal.MaskByLabel(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "signal.mask_by_label", "inputs": {"series": "<path>", "spans": "<object>"}, "params": {}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `series` | `RegularSeries` | The series to divide, one channel. Give a path to a local file, read when the call runs, or the Accelerometry, Audio or RegularRecording object. |
| `spans` | `Intervals` | Who or what is heard when: spans with a label, such as the speaker turns of `audio.diarize`. Give the Intervals object as its format schema gives it; a string is not read as a path. |

### Settings

Params of `signal.mask_by_label`: which labels get a channel, and the `ramp_s` of each mask's edges.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `labels` | array of string or null | `null` | The labels to give a channel, in channel order; None takes every label, or `top_k` of them, by first span. |
| `top_k` | integer (minimum 1) or null | `null` | Keep only the labels whose spans last longest in all, this many; None keeps every label. |
| `ramp_s` | number (minimum 0) | `0.05` | Seconds over which a mask rises before a span and falls after it. |

Constraints between inputs or settings:

- `{"kind": "inputs_agree", "ports": ["series", "spans"], "property": "clock_id"}`

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[signal.mask_by_label.json](signal.mask_by_label.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
