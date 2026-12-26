# `audio.diarize`

Who speaks when: one interval per speaker turn, labelled by an anonymous speaker label. Labels are consistent within a recording, not across recordings.

Helps answer: [Who is speaking, and when?](../index.html#who-is-speaking-and-when)

## What you get

### `turns` (Intervals)

Who speaks when: one interval per speaker turn, labelled by an anonymous speaker label. Labels are consistent within a recording, not across recordings.

- **Units:** Turns as `start_ns`/`end_ns`, integer nanoseconds from the start of the recording; labels such as `SPEAKER_00`.
- **Time resolution:** The model's frame grid, recorded on the output.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)



## What it is used for

Separating interviewer from participant, measuring talk time and turn-taking, and finding recordings where an unexpected second voice is present.

## Limits

- Short turns, back-channels (mm-hm) and overlapping speech are often missed or merged.
- Similar voices can be merged into one speaker; one voice can be split in noisy or long recordings.
- Giving the number of speakers, when you know it, usually helps.

## Choosing a backend

The execution profile picks the backend: by default the first listed that serves the model.

| Backend | Pick it when | Runs in | Devices | GPU memory | Commercial use |
|---|---|---|---|---|---|
| `pyannote` | pyannote community-1, the default: any number of speakers; the model is gated on the Hub. | own env `pyannote` | cuda, mps, cpu | - | yes |
| `sortformer` | NVIDIA Sortformer: up to four speakers, overlapping turns, no speaker-count hints; the model is not for commercial use. | own env `nemo` | cuda, cpu | - | yes |

Models:

| Model | Backends | Licence | Commercial use | Gated | Longest input | Default |
|---|---|---|---|---|---|---|
| `pyannote/speaker-diarization-community-1` | pyannote | CC-BY-4.0 | yes | yes | - | yes |
| `nvidia/diar_sortformer_4spk-v1` | sortformer | CC-BY-NC-4.0 | no | no | - |  |

## Example

```python
from huggingface_hub import hf_hub_download

import senselab as sl

audio = hf_hub_download("sensein/senselab-examples", "audio/conversation_two_speakers.flac", repo_type="dataset", revision="427e01a65937e8b0996a038afb9178a8ea3b8332")
result = sl.audio.diarize(audio)
turns = result.outputs["turns"]
```

## API details

Find who speaks when in mono speech: speaker turns as `Intervals`, labelled by speaker, ordered by start.

`senselab.audio.diarize(...)` runs the task once. `senselab.audio.Diarize(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "audio.diarize", "inputs": {"audio": "<path>"}, "params": {}, "model": "pyannote/speaker-diarization-community-1@3533c8cf8e369892e6b79ff1bf80f7b0286a54ee", "backend_params": {}}`.

Inputs:

| Port | Type | Given as |
|---|---|---|
| `audio` | `Audio` | a path to a local file, read when the call runs, or the Audio object |

Params. Params of `audio.diarize`: the speaker count when known (`num_speakers`) or its bounds, each at least 1.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `num_speakers` | integer (minimum 1) or null | `null` |  |
| `min_speakers` | integer (minimum 1) or null | `null` |  |
| `max_speakers` | integer (minimum 1) or null | `null` |  |

Constraints between inputs or params:

- `{"kind": "params_ordered", "low": "min_speakers", "high": "max_speakers"}`

Backends in detail:

| Backend | Version | Code licence | Copyleft | Supports |
|---|---|---|---|---|
| `pyannote` | 3 | (Apache-2.0) AND (Apache-2.0 AND MIT) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MIT-CMU) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |
| `sortformer` | 1 | (Apache-2.0) AND (Apache-2.0 AND CNRI-Python) AND (Apache-2.0 AND MIT) AND (BSD-2-Clause) AND (BSD-2-Clause AND Apache-2.0 WITH LLVM-exception) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (GPL-2.0-or-later OR LicenseRef-Artistic-1.0) AND (ISC) AND (LGPL-2.1-or-later) AND (LicenseRef-public-domain) AND (MIT) AND (MIT-0) AND (MIT-CMU) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | `num_speakers`: None; `min_speakers`: None; `max_speakers`: None |

Params of the `pyannote` backend, given as `backend_params={"pyannote": {...}}`:

| Param | Type | Default | Meaning |
|---|---|---|---|
| `exclusive` | boolean | `true` |  |

Machine-readable: [audio.diarize.json](audio.diarize.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 2.
