# `audio.enhance`

The recording with background noise suppressed.

**Helps answer:** [How good is the recording?](../questions/recording-quality/index.html)

**Used for:** Cleaner audio for listening and for some downstream models.

<div class="glance" markdown="1">

- **Runs on:** CPU, NVIDIA GPU
- **Default model:** `alibabasglab/FRCRN_SE_16K`, Apache-2.0, no sign-up; commercial use: yes
- **Refused until you allow it:** `speechbrain/sepformer-wham16k-enhancement` ([why and how](../concepts.html#licenses))
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-audio-enhance)

</div>

## What you get

### `enhanced` (Audio)

The recording with background noise suppressed.

- **Units:** Audio samples, at the input's sampling rate.
- **Time resolution:** Sample by sample, the same length and timeline as the input.
- **Stored as:** `timestamps_ns` (ns), `mtime_ns` (ns), `absolute_start_ns` (ns)

### `residual` (Audio)

What enhancement removed: the input minus `enhanced`, sample by sample. `Absent` (`not-requested`) unless `with_residual` is true.

- **Units:** Audio samples, at the input's sampling rate.
- **Time resolution:** Sample by sample, the same length and timeline as the input.
- **Stored as:** `timestamps_ns` (ns), `mtime_ns` (ns), `absolute_start_ns` (ns)

## Example

```python
from huggingface_hub import hf_hub_download

import senselab as sl

audio = hf_hub_download("sensein/senselab-examples", "audio/read_speech_noisy.flac", repo_type="dataset", revision="427e01a65937e8b0996a038afb9178a8ea3b8332")
result = sl.audio.enhance(audio)
enhanced = result.outputs["enhanced"]
```

## Limits and accuracy

- Takes mono 16 kHz audio; convert other recordings first with `signal.channels` and `signal.resample`.
- Enhancement changes the voice signal itself; do not measure voice quality (jitter, shimmer, HNR) on enhanced audio.
- It can remove quiet speech or a second talker along with the noise.
- `clearvoice` is not evaluated in senselab.
- `clearvoice` takes up to two minutes in one pass, and a longer recording in windows of one second. A recording of only zeros fails.

<a id="choosing-a-backend"></a>

## Choosing a model

**The default model.** A default model is chosen because most people can use it, not for best performance. Why this one: Its card gives Apache-2.0 and it needs no sign-up; `speechbrain/sepformer-wham16k-enhancement` was trained on data with non-commercial terms. The two have not been compared. No more accurate model is recorded here. [How to choose another](../concepts.html#default-models).

Name a model as `model=sl.audio.enhance.models.<name>`, or give its id and commit as the last column of the table below writes it; `print(sl.audio.enhance.models)` shows the table in short. The model picks the backend: among backends that serve the model, the first listed runs, unless the execution profile's `stack_preferences` name another ([Concepts](../concepts.html#choosing-a-backend)).

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `sepformer` (stack `speechbrain`) | SepFormer trained on WHAM! noisy speech at 16 kHz, in the SpeechBrain environment; chosen with `model=sl.audio.enhance.models.SepFormer` once you accept its terms. | own env `speechbrain` | cuda, cpu | not declared | yes | yes |
| `clearvoice` | FRCRN_SE_16K at 16 kHz, in the ClearVoice environment; the default. | own env `clearvoice` | cuda, cpu | not declared | yes | yes |

Models:

| Name | Default | License | Commercial use | Runs by default | Sign-up | GPU | What it gives | Longest input | Backends | Model |
|---|---|---|---|---|---|---|---|---|---|---|
| `SepFormer` |  | Apache-2.0; its card names the training data WHAM!, which has non-commercial terms (CC BY-NC 4.0, http://wham.whisper.ai/) | yes | refused until you allow it | no | optional | the speech with less noise | - | sepformer | `speechbrain/sepformer-wham16k-enhancement@90b3c5c3ffe3e04387b566715ab5fff36ec7b9d9` |
| `FRCRN` | yes | Apache-2.0 | yes | yes | no | optional | the speech with less noise | - | clearvoice | `alibabasglab/FRCRN_SE_16K@3766e6a64b0d8cb58f08d913d617bf129f11ed53` |

Refused until you allow it, for its license: `speechbrain/sepformer-wham16k-enhancement`. [Licenses](../concepts.html#licenses) says why and how.

<a id="api-details"></a>

## Settings and programming details

Suppress the noise in mono speech: the `enhanced` `Audio` has the input's rate, length and clock.

With `with_residual`, `residual` is the input minus `enhanced`, sample by sample, on the input's rate, length
and clock. Without it, `residual` is `Absent` (`not-requested`).

`senselab.audio.enhance(...)` runs the task once. `senselab.audio.Enhance(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "audio.enhance", "inputs": {"audio": "<path>"}, "params": {}, "model": "alibabasglab/FRCRN_SE_16K@3766e6a64b0d8cb58f08d913d617bf129f11ed53", "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `audio` | `Audio` | The noisy speech, one channel. Give a path to a local file, read when the call runs, or the Audio object. |

### Settings

Params of `audio.enhance`: whether the `residual` output is computed.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `with_residual` | boolean | `false` | Give `residual`, the input minus `enhanced` sample by sample; otherwise it is `Absent` (`not-requested`). |

### Settings of one backend

Params of the `sepformer` backend, given as `backend_params={"sepformer": {...}}`:

| Param | Type | Default | Meaning |
|---|---|---|---|
| `segment_s` | number or null | `null` | Seconds of one segment; a longer item is enhanced in segments, each alone. Not with a budget. |
| `memory_budget_gb` | number or null | `null` | GB one segment's forward pass may use above the loaded model; the segment is the longest that fits, at most the model's limit. Not with segment_s. Neither given: 2.0 GB. |
| `silence_peak` | number | `0.0001` | Peak amplitude under which the input is silence and the output is exact silence. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `sepformer` | 2 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MIT-0) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |
| `clearvoice` | 1 | (0BSD) AND (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-2-Clause) AND (BSD-2-Clause AND Apache-2.0 WITH LLVM-exception) AND (BSD-3-Clause) AND (BSD-3-Clause OR GPL-2.0-only) AND (FTL OR GPL-2.0-or-later) AND (GPL-3.0-or-later WITH GCC-exception-3.1) AND (HPND-sell-variant) AND (IJG AND BSD-3-Clause AND Zlib) AND (ISC) AND (LGPL-2.1-or-later) AND (LGPL-3.0-only) AND (MIT) AND (MIT AND ISC AND MIT-open-group AND HPND AND HPND-sell-variant) AND (MIT-0) AND (MIT-CMU) AND (MIT-open-group) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (OpenSSL) AND (PSF-2.0) AND (libpng-2.0) AND (libtiff) | weak | every value |

### Machine-readable

[audio.enhance.json](audio.enhance.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 2.
