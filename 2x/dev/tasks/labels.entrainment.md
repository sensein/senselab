# `labels.entrainment`

Whether a speaker's measurements, such as mean pitch per turn, move toward and with those of the turn they answer: proximity, convergence and synchrony, each with a surrogate mean and a p-value.

**Helps answer:** [How does the voice sound: pitch, loudness, voice quality, breathiness?](../questions/how-the-voice-sounds/index.html)

**Used for:** Studying how speakers in a conversation become alike.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-labels-entrainment)

</div>

## What you get

### `entrainment` (Intervals)

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the recording's clock; distances in the measurement's unit, correlations and p-values.
- **Time resolution:** One row for all speakers and one per responding speaker.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

## Example

```python
import senselab as sl

result = sl.labels.entrainment(turns)  # turns: values an earlier call returned
entrainment = result.outputs["entrainment"]
```

## Limits and accuracy

- A turn without a value is passed over, and its neighbors are paired as if they followed each other.
- With few turns a statistic is missing.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: seeded random re-pairings, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Compare each turn's measurements with those of the turn by another speaker just before it.

A row of `turns` is a turn, labeled with its speaker, and each value column a measurement of it, such as its mean
pitch. A row holding 1 in a column `embedded` or `backchannel` is left out, and a missing value leaves its turn
out for that measurement. `entrainment` has a row `all` and one per responding speaker, over the span of the
turns, and for each measurement `<name>.<statistic>`: `pairs` (turns that answer another speaker's),
`adjacent_difference` (the mean distance to the turn answered), `other_difference` (to the other turns of that
speaker), `proximity` (the second less the first: positive when a turn is nearer the one it answers),
`convergence_r` (the distance's correlation with time: negative when speakers grow alike) and `synchrony_r` (the
correlation of a turn with the one it answers). Each has the mean of its random re-pairings, `*_surrogate*`, and
the share of them that reach it, `*_p`: one-sided for proximity, two-sided for the correlations. NaN is a
statistic with too few turns.

Limits: every statistic covers the turns with a value only, so a turn without one is passed over and its neighbors
are paired as if they followed each other. Every row is held in memory, so memory use grows with their number.

`senselab.labels.entrainment(...)` runs the task once. `senselab.labels.Entrainment(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "labels.entrainment", "inputs": {"turns": "<object>"}, "params": {}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `turns` | `Intervals` | The speaker turns, labeled by speaker, with a value column per measurement, such as the mean pitch. Give the Intervals object as its format schema gives it; a string is not read as a path. |

### Settings

Params of `labels.entrainment`: the measurements, and the surrogates each statistic is compared with.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `features` | array of string or null | `null` | The value columns to measure; None takes every one. |
| `n_surrogates` | integer (minimum 0) | `1000` | Random re-pairings each statistic is compared with; 0 gives no p-value. |
| `seed` | integer (minimum 0) | `0` | The seed of the re-pairings. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[labels.entrainment.json](labels.entrainment.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
