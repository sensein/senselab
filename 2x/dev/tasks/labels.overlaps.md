# `labels.overlaps`

Where two speakers' spans overlap, whether the overlap is competitive and who keeps speaking.

**Helps answer:** [Who is speaking, and when?](../questions/who-is-speaking-and-when/index.html), [How is the speech produced: rate, pauses, articulation?](../questions/speech-rate-and-pauses/index.html)

**Used for:** Describing interruptions and simultaneous talk.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-labels-overlaps)

</div>

## What you get

### `overlaps` (Intervals)

Where two speakers' spans overlap, whether the overlap is competitive and who keeps speaking.

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the recording's clock; labels `backchannel`, `competitive` or `non_competitive`, and a flag.
- **Time resolution:** One row per overlapping pair.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

### `by_speaker` (Intervals)

Each speaker's overlaps, those they made and received, and how many took the floor.

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the recording's clock; counts and a fraction.
- **Time resolution:** One row per speaker.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

## Example

```python
import senselab as sl

result = sl.labels.overlaps(spans)  # spans: values an earlier call returned
overlaps = result.outputs["overlaps"]
```

## Limits and accuracy

- Competitive or not is judged from timing alone, by the windows in the params.
- It sees only the overlaps the spans hold; a diarization that keeps one speaker at a time has none.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: a sweep over the spans, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Find and classify the overlaps between spans of different speakers, such as inter-pausal units.

`overlaps` has one row per overlapping pair, over the overlap: `holder` and `overlapper` are the rows of `spans`,
the holder's starting first. Its label is `backchannel` when either span holds 1 in a column `backchannel`,
`non_competitive` when it starts near the end of the holder's span, else `competitive`; `yielded` is 1 when the
holder of a competitive overlap stopped and the overlapper outlasted them, 0 when not, NaN on the others.
`by_speaker` has one row per speaker: their overlaps, the competitive ones they made and received, how many of
each took the floor, and `floor_holding_index`, the share of their competitive overlaps they came out of speaking.

Limits: every row is held in memory, so memory use grows with their number.

`senselab.labels.overlaps(...)` runs the task once. `senselab.labels.Overlaps(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "labels.overlaps", "inputs": {"spans": "<object>"}, "params": {}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `spans` | `Intervals` | Stretches of speech, labeled by speaker, such as those between pauses. Give the Intervals object as its format schema gives it; a string is not read as a path. |

### Settings

Params of `labels.overlaps`: the windows, in seconds, that tell competitive overlaps and their outcome.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `terminal_window_s` | number (minimum 0) | `0.5` | An overlap starting within this of the end of the span it overlaps is not competitive. |
| `yield_window_s` | number (minimum 0) | `2.0` | The speaker overlapped yields when their span ends within this of the overlap's start. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[labels.overlaps.json](labels.overlaps.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
