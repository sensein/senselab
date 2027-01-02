# `audio.mask_spans`

The recording with the stretches silenced or replaced by a tone.

**Helps answer:** [What private information is present, and how is it removed?](../questions/private-information/index.html)

**Used for:** Silencing stretches that another tool or a person marked, such as speech that nobody wrote down.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-audio-mask-spans)

</div>

## What you get

### `audio` (Audio)

The recording with the stretches silenced or replaced by a tone.

- **Units:** Audio samples, at the input's sampling rate.
- **Time resolution:** Sample by sample.
- **Stored as:** `timestamps_ns` (ns), `mtime_ns` (ns), `absolute_start_ns` (ns)

### `masked` (Intervals)

Where the audio was masked, with the labels of the stretches that met joined by `+`.

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the audio's clock.
- **Time resolution:** Sample-exact edges.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

## Example

```python
import senselab as sl

result = sl.audio.mask_spans("path/to/audio", spans, pad_s=0.1, fill='silence')  # spans: values an earlier call returned
audio = result.outputs["audio"]
```

## Limits and accuracy

- It masks what it is given and looks for nothing. To mask words that text spans mark, use `audio.redact`.
- Everything in a stretch is silenced, whoever speaks. What is said outside the stretches stays audible.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Mask the audio in every interval of `spans`, in all channels, and return where.

Each interval is grown by `pad_s` on both sides and clamped to the recording; one without a duration masks
nothing. Masks that overlap or touch merge, their labels joined by `+`. A mask starts at the sample holding its
start and ends after the sample holding its end. `masked` has one interval per merged mask, on the audio's clock.

`senselab.audio.mask_spans(...)` runs the task once. `senselab.audio.MaskSpans(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `audio` | `Audio` | The recording to mask. Give a path to a local file, read when the call runs, or the Audio object. |
| `spans` | `list[Intervals]` | One or more lists of stretches to mask, on the recording's clock. Give a list of Intervals, at least one. |

### Settings

Params of `audio.mask_spans`: how far a mask reaches and its `fill`.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `pad_s` | number (minimum 0) | required | Seconds each mask grows by on both sides; masks that then overlap or touch are one. |
| `fill` | `"silence"` or `"bleep"` | required | `silence` writes zeros; `bleep` writes a sine at `bleep_hz` scaled to the peak of the samples it replaces. |
| `bleep_hz` | number (exclusiveMinimum 0) or null | `null` | The bleep's frequency in Hz, given with `fill` `bleep` and only then. |

Constraints between inputs or settings:

- `{"kind": "inputs_agree", "ports": ["audio", "spans"], "property": "clock_id"}`

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[audio.mask_spans.json](audio.mask_spans.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
