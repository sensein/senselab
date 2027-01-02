# `labels.floor_transfers`

The gap or overlap at every change of speaker between consecutive turns.

**Helps answer:** [Who is speaking, and when?](../questions/who-is-speaking-and-when/index.html), [How is the speech produced: rate, pauses, articulation?](../questions/speech-rate-and-pauses/index.html)

**Used for:** Response latency in interviews and conversations.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-labels-floor-transfers)

</div>

## What you get

### `transfers` (Intervals)

The gap or overlap at every change of speaker between consecutive turns.

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the recording's clock; `offset_s` in `s`, negative in an overlap.
- **Time resolution:** One row per change of speaker.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

### `by_speaker` (Intervals)

How quickly each speaker takes the floor: mean and median offset and the share of gaps and overlaps, overall and after questions.

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the recording's clock; counts, times in `s` and fractions.
- **Time resolution:** One row per speaker.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

## Example

```python
import senselab as sl

result = sl.labels.floor_transfers(turns)  # turns: values an earlier call returned
transfers = result.outputs["transfers"]
```

## Limits and accuracy

- Only as precise as the turn times it is given.
- Figures after questions need `ends_in_question`, which `text.dialogue_acts` writes.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: counts and arithmetic, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Measure the gap or overlap at every change of speaker between consecutive turns.

`transfers` has one row per change, over the gap or the overlap, labeled `gap`, `overlap` or `no_gap_no_overlap`:
`offset_s` is the next turn's start less the previous turn's end (negative in an overlap), `from_turn` and
`to_turn` are the rows of `turns`, and `after_question` is the previous turn's `ends_in_question`, NaN when that
is missing or `turns` has no such column. `by_speaker` has one row per speaker, over the changes that gave them the
floor: their count, the mean and median offset, the share of each label, and the same for the changes after a
question.
`answers` is NaN when it is not known of each of them whether it followed one.

Limits: the mean and median offset of the answers cover the changes known to follow a question only. Where
`ends_in_question` is missing, an answer may be left out of them, and `answers` is NaN to say so. Every row is held
in memory, so memory use grows with their number.

`senselab.labels.floor_transfers(...)` runs the task once. `senselab.labels.FloorTransfers(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "labels.floor_transfers", "inputs": {"turns": "<object>"}, "params": {}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `turns` | `Intervals` | The speaker turns, labeled by speaker. Give the Intervals object as its format schema gives it; a string is not read as a path. |

### Settings

Params of `labels.floor_transfers`: the offset that counts as neither gap nor overlap.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `no_gap_no_overlap_s` | number (minimum 0) | `0.05` | An offset closer to 0 than this, in seconds, is neither a gap nor an overlap. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[labels.floor_transfers.json](labels.floor_transfers.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
