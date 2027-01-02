# `audio.turn_taking_events`

Each change of speaker: the gap, and whether the projection foresaw who takes the floor.

**Helps answer:** [Who is speaking, and when?](../questions/who-is-speaking-and-when/index.html), [How is the speech produced: rate, pauses, articulation?](../questions/speech-rate-and-pauses/index.html)

**Used for:** Measuring how predictable a dyad's turn changes and backchannels are.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-audio-turn-taking-events)

</div>

## What you get

### `shifts` (Intervals)

Each change of speaker: the gap, and whether the projection foresaw who takes the floor.

- **Units:** Columns in `s`, shares and flags; `start_ns`/`end_ns`, integer nanoseconds on the recording's clock.
- **Time resolution:** One row per change of speaker.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

<details markdown="1">
<summary>6 columns from the <code>numpy</code> backend, with their units</summary>

| Column | Unit |
|---|---|
| `gap` | s |
| `p_now_mean` | 1 |
| `p_now_at_change` | 1 |
| `p_future_mean` | 1 |
| `projected` | 1 |
| `lead` | s |

</details>

### `pauses` (Intervals)

Each mutual silence: whether the floor changed and whether the projection called it.

- **Units:** Flags and shares; `start_ns`/`end_ns`, integer nanoseconds on the recording's clock.
- **Time resolution:** One row per pause.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

<details markdown="1">
<summary>5 columns from the <code>numpy</code> backend, with their units</summary>

| Column | Unit |
|---|---|
| `shift` | 1 |
| `p_shift` | 1 |
| `projected_shift` | 1 |
| `correct` | 1 |
| `with_backchannel` | 1 |

</details>

### `opportunities` (Intervals)

The moments a listener is projected to give a backchannel, and whether one answered; absent when the frames were made with `backchannel=False`.

- **Units:** A probability and a row number; `start_ns`/`end_ns`, integer nanoseconds on the recording's clock.
- **Time resolution:** One row per opportunity, at 100 ms frames.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

<details markdown="1">
<summary>2 columns from the <code>numpy</code> backend, with their units</summary>

| Column | Unit |
|---|---|
| `p_bc` | 1 |
| `answered_by` | 1 |

</details>

### `backchannels` (Intervals)

Each given backchannel with the projected probability at its onset.

- **Units:** A probability and a row number; `start_ns`/`end_ns`, integer nanoseconds on the recording's clock.
- **Time resolution:** One row per backchannel.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

<details markdown="1">
<summary>2 columns from the <code>numpy</code> backend, with their units</summary>

| Column | Unit |
|---|---|
| `p_bc_at_onset` | 1 |
| `answers` | 1 |

</details>

### `speakers` (Intervals)

Each speaker's counts, means and rates of the above.

- **Units:** Per column; counts, `s`, rates per minute and fractions; `start_ns`/`end_ns`, integer nanoseconds on the recording's clock.
- **Time resolution:** One row per speaker.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

<details markdown="1">
<summary>28 columns from the <code>numpy</code> backend, with their units</summary>

| Column | Unit |
|---|---|
| `speech` | s |
| `turns` | 1 |
| `ipus` | 1 |
| `turn_ends` | 1 |
| `turn_ends_p_now` | 1 |
| `turn_ends_projected` | 1 |
| `turn_ends_lead` | s |
| `turn_takes` | 1 |
| `turn_takes_gap` | s |
| `turn_takes_gap_median` | s |
| `turn_takes_p_now` | 1 |
| `pauses` | 1 |
| `pauses_with_backchannel` | 1 |
| `pause_shifts` | 1 |
| `pause_holds` | 1 |
| `pause_accuracy` | 1 |
| `pause_balanced_accuracy` | 1 |
| `pause_p_shift_at_shifts` | 1 |
| `pause_p_shift_at_holds` | 1 |
| `pause_auc` | 1 |
| `backchannels` | 1 |
| `backchannel_rate` | 1/min |
| `backchannels_timed` | 1 |
| `p_bc_at_onset` | 1 |
| `opportunities` | 1 |
| `opportunities_answered` | 1 |
| `responsiveness` | 1 |
| `opportunity_rate` | 1/min |

</details>

### `dyad` (Intervals)

The counts and accuracies of the shifts and pauses for the two speakers together.

- **Units:** Per column; counts and fractions; `start_ns`/`end_ns`, integer nanoseconds on the recording's clock.
- **Time resolution:** One row for the recording.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

<details markdown="1">
<summary>12 columns from the <code>numpy</code> backend, with their units</summary>

| Column | Unit |
|---|---|
| `shifts` | 1 |
| `shifts_p_now` | 1 |
| `shifts_projected` | 1 |
| `pauses` | 1 |
| `pauses_with_backchannel` | 1 |
| `pause_shifts` | 1 |
| `pause_holds` | 1 |
| `pause_accuracy` | 1 |
| `pause_balanced_accuracy` | 1 |
| `pause_p_shift_at_shifts` | 1 |
| `pause_p_shift_at_holds` | 1 |
| `pause_auc` | 1 |

</details>

## Example

```python
import senselab as sl

result = sl.audio.turn_taking_events(frames, turns, ipus, backchannels)  # frames, turns, ipus, backchannels: values an earlier call returned
shifts = result.outputs["shifts"]
```

## Limits and accuracy

- Reads the frames of `audio.turn_taking`, with the limits of its models: trained on English conversations, and two speakers.
- The thresholds and windows in the params are not fitted to labeled dialogue.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: a read-out of the frames, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Read the frames of `audio.turn_taking` where a dyad's turns, interpausal units and backchannels say to.

`turns`, `ipus` (stretches of one speaker's speech between pauses) and `backchannels` are labeled by speaker as
the frames' columns are; rows of other labels are left out. A backchannel listed in `ipus` too is the unit of the
same label and times, and is not part of the floor. A reading the frames do not cover is missing (NaN).

- `shifts`: one row per pair of consecutive turns of different speakers, labeled by the next speaker, between the
  first's end and the second's onset; the floor changes at the row's start. `gap` is negative in an overlap;
  `p_now_mean` and `p_future_mean` average the next speaker's projection over the window before the change,
  `p_now_at_change` reads it there; `projected` is 1 when `p_now_mean` is above `shift_threshold`; `lead` is how
  long `p_now` had stayed above it.
- `pauses`: one row per mutual silence, labeled by the speaker who spoke last. `shift` is 1 when the other speaks
  next; `p_shift` is the other's mean `p_now` early in the pause; `projected_shift` calls it at `shift_threshold`
  and `correct` compares the two; `with_backchannel` is 1 when a backchannel is heard in it.
- `opportunities`: the frames where a listener's `p_bc` peaks, labeled by the listener, with the row of
  `backchannels` that answered it (`answered_by`). `Absent` when the frames hold no `p_bc`.
- `backchannels`: the given ones with `p_bc_at_onset` and the row of `opportunities` each `answers`, at most one
  each way, earliest first.
- `speakers` and `dyad`: counts, means and rates of the above, a row per speaker and one for both. Pauses with a
  backchannel are counted but not scored. A rate is per minute of the other speaker's speech.

`senselab.audio.turn_taking_events(...)` runs the task once. `senselab.audio.TurnTakingEvents(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "audio.turn_taking_events", "inputs": {"frames": "<object>", "turns": "<object>", "ipus": "<object>", "backchannels": "<object>"}, "params": {}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `frames` | `Intervals` | The frames of `audio.turn_taking`. Give the Intervals object as its format schema gives it; a string is not read as a path. |
| `turns` | `Intervals` | The speaker turns, labeled as the frames' columns name the speakers. Give the Intervals object as its format schema gives it; a string is not read as a path. |
| `ipus` | `Intervals` | Stretches of one speaker's speech between pauses, labeled the same way. Give the Intervals object as its format schema gives it; a string is not read as a path. |
| `backchannels` | `Intervals` | The backchannels, labeled the same way, as `audio.backchannels` gives them. Give the Intervals object as its format schema gives it; a string is not read as a path. |

### Settings

Params of `audio.turn_taking_events`: where the projection is read and the bars its calls are made at.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `projection_window_s` | number (minimum 0) | `0.5` | Seconds before a shift over which the next speaker's projection is averaged. |
| `pause_offset_s` | number (minimum 0) | `0.05` | Seconds into a pause its reading starts. |
| `pause_read_s` | number (minimum 0) | `0.2` | Seconds a pause is read for, cut at its end. |
| `min_pause_s` | number (minimum 0) | `0.25` | Seconds of the shortest mutual silence that is a pause. |
| `shift_threshold` | number (minimum 0, maximum 1) | `0.5` | `p_now` above which a speaker is projected to hold the floor. |
| `opportunity_threshold` | number (minimum 0, maximum 1) | `0.5` | `p_bc` above which a local maximum is a backchannel opportunity. |
| `opportunity_separation_s` | number (minimum 0) | `1.0` | Least seconds between two opportunities of one listener; the taller is kept, of equal ones the earlier. |
| `response_early_s` | number (minimum 0) | `0.5` | Seconds before an opportunity a backchannel answering it may start. |
| `response_late_s` | number (minimum 0) | `1.0` | Seconds after an opportunity a backchannel answering it may start. |

Constraints between inputs or settings:

- `{"kind": "inputs_agree", "ports": ["frames", "turns"], "property": "clock_id"}`
- `{"kind": "inputs_agree", "ports": ["frames", "ipus"], "property": "clock_id"}`
- `{"kind": "inputs_agree", "ports": ["frames", "backchannels"], "property": "clock_id"}`

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[audio.turn_taking_events.json](audio.turn_taking_events.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
