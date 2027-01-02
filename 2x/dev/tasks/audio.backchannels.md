# `audio.backchannels`

Short stretches of one speaker's speech whose midpoint lies inside another speaker's turn.

**Helps answer:** [Who is speaking, and when?](../questions/who-is-speaking-and-when/index.html)

**Used for:** Counting listener responses such as 'mm-hm' in a conversation.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-audio-backchannels)

</div>

## What you get

### `backchannels` (Intervals)

- **Units:** Speaker labels; `start_ns`/`end_ns`, integer nanoseconds on the recording's clock.
- **Time resolution:** One row per backchannel.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

## Example

```python
import senselab as sl

result = sl.audio.backchannels(ipus, turns)  # ipus, turns: values an earlier call returned
backchannels = result.outputs["backchannels"]
```

## Limits and accuracy

- A rule on timing alone: it reads no words, and the longest length taken (`max_s`) was not fitted to labeled dialogue.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: a rule on the spans, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Pick the interpausal units of at most `max_s` whose midpoint is in a turn of another speaker, ordered by start.

`ipus` (stretches of one speaker's speech between pauses) and `turns` are labeled by speaker.

`senselab.audio.backchannels(...)` runs the task once. `senselab.audio.Backchannels(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "audio.backchannels", "inputs": {"ipus": "<object>", "turns": "<object>"}, "params": {}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `ipus` | `Intervals` | Stretches of one speaker's speech between pauses, labeled by speaker. Give the Intervals object as its format schema gives it; a string is not read as a path. |
| `turns` | `Intervals` | The speaker turns, labeled by speaker. Give the Intervals object as its format schema gives it; a string is not read as a path. |

### Settings

Params of `audio.backchannels`: `max_s`, the longest unit that is one.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `max_s` | number (exclusiveMinimum 0) | `1.0` | Seconds of the longest interpausal unit taken as a backchannel. |

Constraints between inputs or settings:

- `{"kind": "inputs_agree", "ports": ["ipus", "turns"], "property": "clock_id"}`

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[audio.backchannels.json](audio.backchannels.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
