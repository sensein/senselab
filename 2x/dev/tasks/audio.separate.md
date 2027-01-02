# `audio.separate`

The two voices the model separated, as two channels of one recording. The channel order means nothing, and the voices can swap between the channels in a long recording.

**Helps answer:** [Who is speaking, and when?](../questions/who-is-speaking-and-when/index.html)

**Used for:** Listening to one voice at a time in overlapping speech. It does not name the speakers. `signal.channels` with `op="select"` takes one channel.

<div class="glance" markdown="1">

- **Runs on:** CPU, NVIDIA GPU
- **Default model:** `alibabasglab/MossFormer2_SS_16K`, Apache-2.0, no sign-up; commercial use: yes
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-audio-separate)

</div>

## What you get

### `separated` (Audio)

- **Units:** Audio samples, at the input's sampling rate.
- **Time resolution:** Sample by sample, the same length and timeline as the input.
- **Stored as:** `timestamps_ns` (ns), `mtime_ns` (ns), `absolute_start_ns` (ns)

## Example

```python
import senselab as sl

result = sl.audio.separate("path/to/audio")
separated = result.outputs["separated"]
```

## Limits and accuracy

- Not evaluated in senselab.
- Takes mono 16 kHz audio; convert other recordings first with `signal.channels` and `signal.resample`.
- The order of the voices has no meaning. A recording over two seconds is decoded in two-second windows, one and a half seconds apart, and no step matches the voices of one window to those of the next, so they can swap between the channels in a long recording.
- The model was trained on two voices, so a recording with one voice or with three still gives two channels.
- Each channel is scaled to the RMS level of the input, so the levels do not say how loud each voice was. A recording of only zeros fails.

<a id="choosing-a-backend"></a>

## Choosing a model

**The default model.** A default model is chosen because most people can use it, not for best performance. Why this one: Its card gives Apache-2.0 and it needs no sign-up; no other model here does this task. No more accurate model is recorded here. [How to choose another](../concepts.html#default-models).

Name a model as `model=sl.audio.separate.models.<name>`, or give its id and commit as the last column of the table below writes it; `print(sl.audio.separate.models)` shows the table in short. The model picks the backend: among backends that serve the model, the first listed runs, unless the execution profile's `stack_preferences` name another ([Concepts](../concepts.html#choosing-a-backend)).

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `clearvoice` | MossFormer2_SS_16K at 16 kHz, in the ClearVoice environment; two voices per recording. | own env `clearvoice` | cuda, cpu | not declared | yes | yes |

Models:

| Name | Default | License | Commercial use | Runs by default | Sign-up | GPU | What it gives | Longest input | Backends | Model |
|---|---|---|---|---|---|---|---|---|---|---|
| `MossFormer2` | yes | Apache-2.0 | yes | yes | no | optional | two voices, each in its own channel | - | clearvoice | `alibabasglab/MossFormer2_SS_16K@407cb030cd66340918ebb6c8cc63b18f8592cdbe` |

<a id="api-details"></a>

## Settings and programming details

Give each voice of overlapping speech its own channel: one `Audio`, two channels, on the input's clock.

The order of the voices has no meaning, and they can swap between the channels in a long recording. The model
was trained on two voices, so a recording with one voice or with three still gives two channels.

`senselab.audio.separate(...)` runs the task once. `senselab.audio.Separate(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "audio.separate", "inputs": {"audio": "<path>"}, "params": {}, "model": "alibabasglab/MossFormer2_SS_16K@407cb030cd66340918ebb6c8cc63b18f8592cdbe", "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `audio` | `Audio` | The overlapping speech, one channel. Give a path to a local file, read when the call runs, or the Audio object. |

### Settings

Base for a task's params.

No params.

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `clearvoice` | 1 | (0BSD) AND (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-2-Clause) AND (BSD-2-Clause AND Apache-2.0 WITH LLVM-exception) AND (BSD-3-Clause) AND (BSD-3-Clause OR GPL-2.0-only) AND (FTL OR GPL-2.0-or-later) AND (GPL-3.0-or-later WITH GCC-exception-3.1) AND (HPND-sell-variant) AND (IJG AND BSD-3-Clause AND Zlib) AND (ISC) AND (LGPL-2.1-or-later) AND (LGPL-3.0-only) AND (MIT) AND (MIT AND ISC AND MIT-open-group AND HPND AND HPND-sell-variant) AND (MIT-0) AND (MIT-CMU) AND (MIT-open-group) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (OpenSSL) AND (PSF-2.0) AND (libpng-2.0) AND (libtiff) | weak | every value |

### Machine-readable

[audio.separate.json](audio.separate.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
