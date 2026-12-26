# `audio.enhance`

The recording with background noise suppressed.

Helps answer: [How good is the recording?](../index.html#recording-quality)

## What you get

### `enhanced` (Audio)

The recording with background noise suppressed.

- **Units:** Audio samples, at the input's sampling rate.
- **Time resolution:** Sample by sample, the same length and timeline as the input.
- **Stored as:** `timestamps_ns` (ns), `mtime_ns` (ns), `absolute_start_ns` (ns)



## What it is used for

Cleaner audio for listening and for some downstream models.

## Limits

- Enhancement changes the voice signal itself; do not measure voice quality (jitter, shimmer, HNR) on enhanced audio.
- It can remove quiet speech or a second talker along with the noise.

## Choosing a backend

The execution profile picks the backend: by default the first listed that serves the model.

| Backend | Pick it when | Runs in | Devices | GPU memory | Commercial use |
|---|---|---|---|---|---|
| `sepformer` | SepFormer trained on WHAM! noisy speech at 16 kHz, in the SpeechBrain environment. | own env `speechbrain` | cuda, cpu | - | yes |

Models:

| Model | Backends | Licence | Commercial use | Gated | Longest input | Default |
|---|---|---|---|---|---|---|
| `speechbrain/sepformer-wham16k-enhancement` | sepformer | Apache-2.0 | yes | no | - | yes |

## Example

```python
from huggingface_hub import hf_hub_download

import senselab as sl

audio = hf_hub_download("sensein/senselab-examples", "audio/read_speech_noisy.flac", repo_type="dataset", revision="427e01a65937e8b0996a038afb9178a8ea3b8332")
result = sl.audio.enhance(audio)
enhanced = result.outputs["enhanced"]
```

## API details

Suppress the noise in mono speech: the `enhanced` `Audio` has the input's rate, length and clock.

`senselab.audio.enhance(...)` runs the task once. `senselab.audio.Enhance(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "audio.enhance", "inputs": {"audio": "<path>"}, "params": {}, "model": "speechbrain/sepformer-wham16k-enhancement@90b3c5c3ffe3e04387b566715ab5fff36ec7b9d9", "backend_params": {}}`.

Inputs:

| Port | Type | Given as |
|---|---|---|
| `audio` | `Audio` | a path to a local file, read when the call runs, or the Audio object |

Params. Base for a task's params.

No params.

Backends in detail:

| Backend | Version | Code licence | Copyleft | Supports |
|---|---|---|---|---|
| `sepformer` | 2 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MIT-0) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

Params of the `sepformer` backend, given as `backend_params={"sepformer": {...}}`:

| Param | Type | Default | Meaning |
|---|---|---|---|
| `segment_s` | number or null | `null` | Seconds of one segment; a longer item is enhanced in segments, each alone. Not with a budget. |
| `memory_budget_gb` | number or null | `null` | GB one segment's forward pass may use above the loaded model; the segment is the longest that fits, at most the model's limit. Not with segment_s. Neither given: 2.0 GB. |
| `silence_peak` | number | `0.0001` | Peak amplitude under which the input is silence and the output is exact silence. |

Machine-readable: [audio.enhance.json](audio.enhance.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
