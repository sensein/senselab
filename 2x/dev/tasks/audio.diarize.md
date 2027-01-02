# `audio.diarize`

Who speaks when: one interval per speaker turn, labeled by an anonymous speaker label. Labels are consistent within a recording, not across recordings.

**Helps answer:** [Who is speaking, and when?](../questions/who-is-speaking-and-when/index.html)

**Used for:** Separating interviewer from participant, measuring talk time and turn-taking, and finding recordings where an unexpected second voice is present.

<div class="glance" markdown="1">

- **Runs on:** CPU, NVIDIA GPU, Apple GPU
- **Default model:** `nvidia/diar_streaming_sortformer_4spk-v2`, CC-BY-4.0, no sign-up; commercial use: yes
- **Refused until you allow it:** `nvidia/diar_sortformer_4spk-v1` ([why and how](../concepts.html#licenses))
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-audio-diarize)

</div>

## What you get

### `turns` (Intervals)

- **Units:** Turns as `start_ns`/`end_ns`, integer nanoseconds from the start of the recording; labels such as `speaker_0`.
- **Time resolution:** The model's frame grid, recorded on the output.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

## Example

```python
from huggingface_hub import hf_hub_download

import senselab as sl

audio = hf_hub_download(
    "sensein/senselab-examples",
    "audio/conversation_two_speakers.flac",
    repo_type="dataset",
    revision="427e01a65937e8b0996a038afb9178a8ea3b8332",
)
turns = sl.audio.diarize(audio).outputs["turns"]
print(turns.label, turns.start_ns, turns.end_ns)

# More than four speakers, or a known number of them: name the pyannote model, which needs a sign-up.
pyannote = "pyannote/speaker-diarization-community-1@3533c8cf8e369892e6b79ff1bf80f7b0286a54ee"
turns = sl.audio.diarize(audio, model=pyannote, num_speakers=2).outputs["turns"]
```

## Limits and accuracy

- Takes mono 16 kHz audio; convert other recordings first with `signal.channels` and `signal.resample`.
- Short turns, back-channels (mm-hm) and overlapping speech are often missed or merged.
- Similar voices can be merged into one speaker; one voice can be split in noisy or long recordings.
- The default is chosen because most people can use it, not as the most accurate. It tells at most four speakers apart. With more, some are given the label of another, and a result with four speakers carries the count `at_speaker_limit`. It does not run on an Apple GPU, and uses the CPU there.
- Sortformer takes no number of speakers. With pyannote, giving the number, when you know it, usually helps: `num_speakers`, `min_speakers`, and `max_speakers`.
- pyannote gives one speaker per instant by default, so overlapping speech has one of its speakers; `backend_params={"pyannote": {"exclusive": False}}` keeps overlaps. Sortformer gives overlapping turns without a setting.
- pyannote gives a voice that never speaks alone for 2 of 10 seconds to the most similar speaker. The result's record, under `senselab:validation`, has two counts over all windows of 10 seconds: `window_voices`, and those too short to help find the speakers (`window_voices_not_grouped`). They count voices per window, not people: one person is counted again in each window, and windows overlap.
- The streaming model of Sortformer reads a long recording in chunks of about 27 seconds and remembers the voices between them, so it takes longer recordings than version 1, which reads a recording whole and runs out of memory on long ones.
- On a CPU (8 cores of a Xeon Platinum 8462Y+), the streaming model took 94 seconds per hour of sound, after loading, and 1.9 GiB of memory on one recording of 3 minutes, and gave the turns it gave on a GPU.
- How many speakers there are depends on settings of the backends, such as `speaker_penalty` of pyannote and `onset` of Sortformer. Their effect on children, disordered voices, recordings at home, and languages other than English was not measured.

<a id="choosing-a-backend"></a>

## Choosing a model

**The default model.** A default model is chosen because most people can use it, not for best performance. Why this one: Its license is CC-BY-4.0, it needs no sign-up, and it runs on a CPU or an NVIDIA GPU. `pyannote/speaker-diarization-community-1` tells apart more than four speakers and takes a known number of speakers, so name it for more than four speakers or when you know how many there are. No more accurate model is recorded here. [How to choose another](../concepts.html#default-models).

Name a model as `model=sl.audio.diarize.models.<name>`, or give its id and commit as the last column of the table below writes it; `print(sl.audio.diarize.models)` shows the table in short. The model picks the backend: among backends that serve the model, the first listed runs, unless the execution profile's `stack_preferences` name another ([Concepts](../concepts.html#choosing-a-backend)).

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `pyannote` | pyannote community-1 (`pyannote/speaker-diarization-community-1`): any number of speakers, and a known number of speakers with `num_speakers`; runs on a CPU, an NVIDIA GPU, or an Apple GPU. Name it for more than four speakers or when you know how many there are. The model is gated on the Hub. | own env `pyannote` | cuda, mps, cpu | not declared | yes | yes |
| `sortformer` (stack `nemo`) | NVIDIA Sortformer, the default: at most four speakers, overlapping turns, no speaker-count hints, on a CPU or an NVIDIA GPU. `nvidia/diar_streaming_sortformer_4spk-v2` needs no sign-up and allows commercial use (CC-BY-4.0); `nvidia/diar_sortformer_4spk-v1` does not. | own env `nemo` | cuda, cpu | not declared | yes | no, yes |

Models:

| Name | Default | License | Commercial use | Runs by default | Sign-up | GPU | What it gives | Longest input | Backends | Model |
|---|---|---|---|---|---|---|---|---|---|---|
| `PyannoteCommunity1` |  | CC-BY-4.0 | yes | yes | needed | optional | turns of any number of speakers; takes a known number of speakers | - | pyannote | `pyannote/speaker-diarization-community-1@3533c8cf8e369892e6b79ff1bf80f7b0286a54ee` |
| `SortformerV1` |  | CC-BY-NC-4.0 | no | refused until you allow it | no | optional | turns of at most four speakers, with overlaps | - | sortformer | `nvidia/diar_sortformer_4spk-v1@2617bffbd820aa29d8f1fb6ab6f9ed7f0adbc996` |
| `StreamingSortformerV2` | yes | CC-BY-4.0 | yes | yes | no | optional | turns of at most four speakers, with overlaps | - | sortformer | `nvidia/diar_streaming_sortformer_4spk-v2@84edd514b8ef68004c10086918cd62f2148cbd59` |

Refused until you allow it, for its license: `nvidia/diar_sortformer_4spk-v1`. [Licenses](../concepts.html#licenses) says why and how.

<a id="api-details"></a>

## Settings and programming details

Find who speaks when in mono speech: speaker turns as `Intervals`, labeled by speaker, ordered by start.

`senselab.audio.diarize(...)` runs the task once. `senselab.audio.Diarize(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "audio.diarize", "inputs": {"audio": "<path>"}, "params": {}, "model": "nvidia/diar_streaming_sortformer_4spk-v2@84edd514b8ef68004c10086918cd62f2148cbd59", "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `audio` | `Audio` | The speech of one or more people, one channel. Give a path to a local file, read when the call runs, or the Audio object. |

### Settings

Params of `audio.diarize`: the number of speakers, or its bounds, when they are known.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `num_speakers` | integer (minimum 1) or null | `null` | The number of speakers. None: it is estimated. |
| `min_speakers` | integer (minimum 1) or null | `null` | The fewest speakers there can be. |
| `max_speakers` | integer (minimum 1) or null | `null` | The most speakers there can be. |

Constraints between inputs or settings:

- `{"kind": "params_ordered", "low": "min_speakers", "high": "max_speakers"}`

### Settings of one backend

Params of the `pyannote` backend, given as `backend_params={"pyannote": {...}}`:

| Param | Type | Default | Meaning |
|---|---|---|---|
| `exclusive` | boolean | `true` | Give one speaker at each instant. False: turns overlap where people speak at once. |
| `evidence_weight` | number (minimum 0) | `0.07` | How much each stretch of voice counts when speakers are kept or merged. Raising it keeps more speakers. pyannote calls it `Fa`. |
| `speaker_penalty` | number (exclusiveMinimum 0) | `0.8` | What each further speaker costs. Raising it gives fewer speakers. pyannote calls it `Fb`. |
| `min_active_ratio` | number (maximum 1, exclusiveMinimum 0) | `0.2` | The share of a window that a voice must speak alone to help form the speakers; 0.2 is 2 s of the model's 10 s. A voice below it in every window goes to the most similar speaker. Raising it leaves out more short voices. |

Params of the `sortformer` backend, given as `backend_params={"sortformer": {...}}`:

| Param | Type | Default | Meaning |
|---|---|---|---|
| `onset` | number (minimum 0, maximum 1) | `0.5` | The model's probability that a speaker talks above which a turn starts. Raising it leaves out quiet and doubtful turns, and with them a speaker who has no others. Not below `offset`. |
| `offset` | number (minimum 0, maximum 1) | `0.5` | The probability below which a turn ends. Raising it ends turns sooner. Not above `onset`, so give both when `onset` is to be below 0.5 or `offset` above it. |
| `chunk_len` | integer (minimum 1) | `340` | The frames of 80 ms that are read at a time. Of `nvidia/diar_streaming_sortformer_4spk-v2` only; version 1 reads a recording whole, and a changed value is only counted in notes. |
| `chunk_right_context` | integer (minimum 0) | `40` | The frames after a chunk that the model sees with it. Of `nvidia/diar_streaming_sortformer_4spk-v2` only; version 1 reads a recording whole, and a changed value is only counted in notes. |
| `fifo_len` | integer (minimum 0) | `40` | The frames of the latest chunks that are kept in a queue. Of `nvidia/diar_streaming_sortformer_4spk-v2` only; version 1 reads a recording whole, and a changed value is only counted in notes. |
| `spkcache_update_period` | integer (minimum 1) | `300` | The frames moved from the queue into the speaker cache at a time. Values from `m - fifo_len` to `m` differ in effect, `m` being the first multiple of `chunk_len` above `fifo_len` (300 to 340 at the defaults); one outside acts as the nearer end, and notes count it. Of `nvidia/diar_streaming_sortformer_4spk-v2` only; version 1 reads a recording whole, and a changed value is only counted in notes. |
| `spkcache_len` | integer (minimum 1) | `188` | The frames the speaker cache holds, the model's memory of the voices it has heard. NeMo refuses too few for its four speakers. Of `nvidia/diar_streaming_sortformer_4spk-v2` only; version 1 reads a recording whole, and a changed value is only counted in notes. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `pyannote` | 3 | (Apache-2.0) AND (Apache-2.0 AND MIT) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MIT-CMU) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |
| `sortformer` | 2 | (Apache-2.0) AND (Apache-2.0 AND CNRI-Python) AND (Apache-2.0 AND MIT) AND (BSD-2-Clause) AND (BSD-2-Clause AND Apache-2.0 WITH LLVM-exception) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (GPL-2.0-or-later OR LicenseRef-Artistic-1.0) AND (ISC) AND (LGPL-2.1-or-later) AND (LicenseRef-public-domain) AND (MIT) AND (MIT-0) AND (MIT-CMU) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | `num_speakers`: None; `min_speakers`: None; `max_speakers`: None |

### Machine-readable

[audio.diarize.json](audio.diarize.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 2.

### What the record of a result counts

- The result's record, under `senselab:validation`, counts: `window_voices`, pyannote's voices over all windows of 10 seconds: not people; `window_voices_not_grouped`, those of `window_voices` too short to help find the speakers; `at_speaker_limit`, 1 when Sortformer found four speakers, the most it can, so there may be more; `streaming_settings_not_used`, streaming settings changed for Sortformer version 1, which uses none of them; `update_period_not_used`, 1 when `spkcache_update_period` was past the values that differ in effect, and acted as the nearer end of them.
