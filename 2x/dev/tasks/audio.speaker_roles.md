# `audio.speaker_roles`

When each voice type of the model is heard, in the model's own labels: `child`, `adult` and `both` with `whisper-child-adult`; `KCHI` (the child who wears the recorder), `OCH` (another child), `MAL` (a man) and `FEM` (a woman) with `vtc`. A voice type is no person: two women are both `FEM`.

**Helps answer:** [Who is speaking, and when?](../questions/who-is-speaking-and-when/index.html)

**Used for:** How long, and when, a child and an adult speak in recordings of the two together, and whether an adult is heard in a recording of a child, as when a parent helps.

<div class="glance" markdown="1">

- **Runs on:** CPU, NVIDIA GPU
- **Default model:** `AlexXu811/whisper-child-adult`, CC-BY-SA-4.0, no sign-up; commercial use: yes
- **Refused until you allow it:** `coml/VTC-2` ([why and how](../concepts.html#licenses))
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-audio-speaker-roles)

</div>

## What you get

### `spans` (Intervals)

When each voice type of the model is heard, in the model's own labels: `child`, `adult` and `both` with `whisper-child-adult`; `KCHI` (the child who wears the recorder), `OCH` (another child), `MAL` (a man) and `FEM` (a woman) with `vtc`. A voice type is no person: two women are both `FEM`.

- **Units:** Spans as `start_ns`/`end_ns`, integer nanoseconds from the start of the recording. `score` is the mean of the model's score for the label over the span, from 0 to 1, and is not calibrated.
- **Time resolution:** The models' frames of 20 ms.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

### `roles` (Intervals)

The same speech as `child` and `adult`: `both` is one of each, `KCHI` and `OCH` are `child`, and `MAL` and `FEM` are `adult`. Rows of the two overlap where both are heard.

- **Units:** As `spans`. In a frame, the score of a role is the sum of `both` and its own label with `whisper-child-adult`, and the higher score of its two labels with `vtc`.
- **Time resolution:** The models' frames of 20 ms.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

## Example

```python
from huggingface_hub import hf_hub_download

import senselab as sl

audio = hf_hub_download("sensein/senselab-examples", "audio/read_speech.flac", repo_type="dataset", revision="427e01a65937e8b0996a038afb9178a8ea3b8332")
result = sl.audio.speaker_roles(audio)
spans = result.outputs["spans"]
```

## Limits and accuracy

- Takes mono 16 kHz audio; convert other recordings first with `signal.channels` and `signal.resample`.
- `child` and `adult` are types of voice, never speakers. Do not use them as names of people, to compare people between recordings, or to count them: `audio.diarize` tells the speakers of a recording apart.
- Older children are heard as adults. In conversations put together from read English of 122 children and 128 adults, native speakers of Mandarin, `whisper-child-adult` found the child in 74 % of the time a child of 5 to 6 years spoke alone, in 41 % at 7 to 9, 23 % at 10 to 12, and 5 % at 13 to 17. `vtc` found 55, 23, 8, and 1 %. Most of the rest was given as an adult.
- In those recordings the adult was found in 91 to 98 % of the time an adult spoke alone. An adult was also heard as a child, in conversations of two adults for 12 % of the time with `whisper-child-adult` and 1 % with `vtc`. In audiobooks read by 40 adults it was under 0.1 % with both.
- Short pauses are partly filled: in those of 0.2 to 1.5 seconds someone was heard for about 25 % of the time with `whisper-child-adult` and 44 % with `vtc`. When a child and an adult spoke at once, `whisper-child-adult` gave both for 59 to 73 % of the time. `vtc` did for 43 % with the youngest children and 6 % with the oldest.
- `whisper-child-adult` was trained on conversations that its authors put together from AudioSet, short pieces of YouTube videos labeled as the speech of a man, a woman, or a child. The children in them are mostly young, and its authors presume that this is why it finds older children less well. It saw no real conversation of a child and an adult in training.
- Not tried here: natural conversations of children and adults, children under 5, children who speak their first language, a far microphone, and rooms with noise. The authors of `whisper-child-adult` report results in English only, worse from 8 years on, and false finds in noise. Those of `vtc` made it for children up to about 5 years in many languages, and `OCH` is its weakest label.
- `vtc` gives digital silence, samples of exactly 0 as in a muted part, as a woman (`FEM`) when it lasts longer than about 10 seconds. The run warns of it and says in which recording and when: leave those times out.

<a id="choosing-a-backend"></a>

## Choosing a model

**The default model.** A default model is chosen because most people can use it, not for best performance. Why this one: Its license, CC-BY-SA-4.0, allows commercial use, it needs no sign-up, and it runs on a CPU or an NVIDIA GPU. No more accurate model is recorded here. [How to choose another](../concepts.html#default-models).

Name a model as `model=sl.audio.speaker_roles.models.<name>`, or give its id and commit as the last column of the table below writes it; `print(sl.audio.speaker_roles.models)` shows the table in short. The model picks the backend: among backends that serve the model, the first listed runs, unless the execution profile's `stack_preferences` name another ([Concepts](../concepts.html#choosing-a-backend)).

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `whisper-child-adult` (stack `transformers`) | The default. For a child and an adult who talk to each other, best with a child of about 6 years or younger, as its authors say. | this Python | cuda, cpu | not declared | yes | yes |
| `vtc` (stack `transformers`) | VTC 2.1 (`coml/VTC-2`), for long recordings of a small child at home, made by a recorder the child wears. It states no license, and its base, BabyHuBERT, forbids commercial use and surveillance and was not designed or validated for clinical use: it does not run until you accept these terms. | this Python | cuda, cpu | not declared | yes | no |

Models:

| Name | Default | License | Commercial use | Runs by default | Sign-up | GPU | What it gives | Longest input | Backends | Model |
|---|---|---|---|---|---|---|---|---|---|---|
| `WhisperChildAdult` | yes | CC-BY-SA-4.0 | yes | yes | no | optional | when a child and when an adult speaks, in a talk of the two | - | whisper-child-adult | `AlexXu811/whisper-child-adult@a23d286fdd710365597eec8e0f2d5e3c8e43966a` |
| `VTC2` |  | LicenseRef-none-stated AND LicenseRef-BabyHuBERT-1.0; it states no license of its own, and is built on BabyHuBERT, whose license, https://osf.io/b79v4, binds what is built on it. That license forbids commercial use and surveillance. It says that the model was not designed or validated for clinical use, such as diagnosis, and asks you to write to its ethics body about such use, and about screening or profiling children | no | refused until you allow it | no | optional | when the child, other children, men, and women speak, in long recordings at home | - | vtc | `coml/VTC-2@91167f6103c1f211bb9861f32d57e92ed01618b9` |

Refused until you allow it, for its license: `coml/VTC-2`. [Licenses](../concepts.html#licenses) says why and how.

<a id="api-details"></a>

## Settings and programming details

Find when a child and when an adult is heard in mono speech: a voice type for each span, and never who it is.

`spans` has the model's own labels, and `roles` has the same speech as `child` and `adult`. With
`whisper-child-adult`, `both` becomes one row of each. With `vtc`, `KCHI` (the child who wears the recorder) and
`OCH` (another child) become `child`, and `MAL` (a man) and `FEM` (a woman) become `adult`. Rows are ordered by
start, and rows of different labels overlap where people speak at once. The column `score` is the mean, over the
frames of the span, of the model's score for the label. It is not calibrated.

A label is a voice type, not a person: two children are both `child`, and a role cannot be used as the name of a
speaker. Use `audio.diarize` to tell speakers apart.

`senselab.audio.speaker_roles(...)` runs the task once. `senselab.audio.SpeakerRoles(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "audio.speaker_roles", "inputs": {"audio": "<path>"}, "params": {}, "model": "AlexXu811/whisper-child-adult@a23d286fdd710365597eec8e0f2d5e3c8e43966a", "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `audio` | `Audio` | A recording in which children and adults may be heard, one channel. Give a path to a local file, read when the call runs, or the Audio object. |

### Settings

Base for a task's params.

No params.

### Settings of one backend

Params of the `whisper-child-adult` backend, given as `backend_params={"whisper-child-adult": {...}}`:

| Param | Type | Default | Meaning |
|---|---|---|---|
| `window_step_s` | number | `10.0` | Seconds from the start of one 10 s window to the next, a multiple of 0.02 up to 10. Scores of windows that overlap are averaged; a longer step is faster. |
| `smooth_frames` | integer (minimum 1) | `3` | Frames of 20 ms around each frame, an odd number, whose most frequent label the frame gets. With 1 each frame keeps its own. |

Params of the `vtc` backend, given as `backend_params={"vtc": {...}}`:

| Param | Type | Default | Meaning |
|---|---|---|---|
| `kchi_cutoff` | number (minimum 0, maximum 1) | `0.437` | Least score at which the child who wears the recorder (`KCHI`) is heard in a frame. |
| `och_cutoff` | number (minimum 0, maximum 1) | `0.378` | Least score at which another child (`OCH`) is heard in a frame. |
| `mal_cutoff` | number (minimum 0, maximum 1) | `0.429` | Least score at which a man (`MAL`) is heard in a frame. |
| `fem_cutoff` | number (minimum 0, maximum 1) | `0.377` | Least score at which a woman (`FEM`) is heard in a frame. |
| `window_step_s` | number | `2.5` | Seconds from the start of one 10 s window to the next, a multiple of 0.02 up to 10. Scores of windows that overlap are averaged; a longer step is faster. |
| `min_gap_s` | number (minimum 0) | `0.1` | Gaps within a voice type shorter than this are filled. |
| `min_duration_s` | number (minimum 0) | `0.1` | Spans shorter than this are dropped, after gaps are filled. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `whisper-child-adult` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |
| `vtc` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[audio.speaker_roles.json](audio.speaker_roles.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.

### What the record of a result counts

- The result's record, under `senselab:validation`, counts: `voice_without_sound`, stretches where a voice was heard and all samples are 0.
