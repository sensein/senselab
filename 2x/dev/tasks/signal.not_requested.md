# `signal.not_requested`

Nothing: the value is absent, with the cause `not-requested`.

**Helps answer:** [How do I prepare, cut and combine recordings for analysis?](../questions/preparing-recordings/index.html)

**Used for:** Naming the output of a step that your pipeline leaves out by a setting, so that a reader sees that nothing was looked for. An empty list would say that nothing was found.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-signal-not-requested)

</div>

## What you get

### `rows` (Intervals)

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the input's clock.
- **Time resolution:** Sample-exact edges.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

## Example

```python
import senselab as sl

result = sl.signal.not_requested(recording)  # recording: values an earlier call returned
rows = result.outputs["rows"]
```

## Limits and accuracy

- It looks at nothing in the recording.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: plain signal processing, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Give rows that are absent, with the cause `not-requested`, for a recording nobody looked for them in.

A pipeline that leaves out a step can still name the step's output, and a reader sees that nothing was looked for.
An empty list would say that nothing was found.

`senselab.signal.not_requested(...)` runs the task once. `senselab.signal.NotRequested(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "signal.not_requested", "inputs": {"recording": "<object>"}, "params": {}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `recording` | `Recording` | The recording that nobody looked in. Give the Recording object as its format schema gives it; a string is not read as a path. |

### Settings

Base for a task's params.

No params.

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[signal.not_requested.json](signal.not_requested.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
