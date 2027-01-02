# `audio.speech_probability`

For each 32 ms chunk of the recording, the model's probability that it holds speech.

**Helps answer:** [How is the speech produced: rate, pauses, articulation?](../questions/speech-rate-and-pauses/index.html), [How good is the recording?](../questions/recording-quality/index.html)

**Used for:** Seeing where speech is likely over time, and as the track that `signal.activity` cuts into spans at thresholds you state.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** `https://raw.githubusercontent.com/snakers4/silero-vad/63d4a2a7bfce8cd9bb39ed8fa0afcb5236d73e01/src/silero_vad/data/silero_vad.onnx`, MIT, no sign-up; commercial use: yes
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-audio-speech-probability)

</div>

## What you get

### `probability` (RegularSeries)

- **Units:** `speech_probability`, from 0 to 1, without a unit.
- **Time resolution:** One value per chunk of 512 samples (32 ms, 31.25 values a second). Value `k` stands at the start of its chunk, `k` times 32 ms after the recording's first sample. A last chunk that is not full is filled with zeros.
- **Stored as:** `timestamps_ns` (ns), `mtime_ns` (ns), `absolute_start_ns` (ns)

## Example

```python
import senselab as sl

probability = sl.audio.speech_probability("interview.wav").outputs["probability"]

# Spans of speech from the track. The levels and the two times are yours to choose.
spans = sl.signal.activity(
    probability, on_level=0.5, off_level=0.35, min_duration_s=0.25, min_gap_s=0.1
).outputs["spans"]
print(spans.start_ns / 1e9, spans.end_ns / 1e9)
```

## Limits and accuracy

- Not evaluated by senselab.
- It does not say who speaks, and gives no spans: `signal.activity` makes them from the track.
- A span made from the track can end up to 32 ms after the recording does, as the last chunk is filled with zeros.
- A recording shorter than 32 ms gives no track.
- Takes mono 16 kHz audio; convert other recordings first with `signal.channels` and `signal.resample`.

<a id="choosing-a-backend"></a>

## Choosing a model

**The default model.** A default model is chosen because most people can use it, not for best performance. Why this one: Its license is MIT, it needs no sign-up, and it runs on a CPU; no other model here does this task. No more accurate model is recorded here. [How to choose another](../concepts.html#default-models).

Name a model as `model=sl.audio.speech_probability.models.<name>`, or give its id and commit as the last column of the table below writes it; `print(sl.audio.speech_probability.models)` shows the table in short. The model picks the backend: among backends that serve the model, the first listed runs, unless the execution profile's `stack_preferences` name another ([Concepts](../concepts.html#choosing-a-backend)).

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `silero` (stack `onnxruntime`) | Silero VAD, a small model run by ONNX Runtime on the CPU. | own env `body-pose` | cpu | - | yes | yes |

Models:

| Name | Default | License | Commercial use | Runs by default | Sign-up | GPU | What it gives | Longest input | Backends | Model |
|---|---|---|---|---|---|---|---|---|---|---|
| `SileroVAD` | yes | MIT | yes | yes | no | not used | the probability of speech in each 32 ms | - | silero | `url:https://raw.githubusercontent.com/snakers4/silero-vad/63d4a2a7bfce8cd9bb39ed8fa0afcb5236d73e01/src/silero_vad/data/silero_vad.onnx#sha256=f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31` |

<a id="api-details"></a>

## Settings and programming details

The probability of speech in each chunk of mono 16 kHz audio, as a regularly sampled track.

`probability` is a `RegularSeries` with one channel, `speech_probability`, in unit `1`, on the input's clock.
Sample `k` is at `k` model chunks of the input, so the output's sampling rate is the model's step, in chunks per
second. Chunks partition the recording in order, the model carrying a state from chunk to chunk. A final chunk
shorter than one chunk is zero-padded to one chunk and gives one value. A recording shorter than one chunk gives
`probability` absent, of cause `too-short`. No span and no threshold are given: spans come from `signal.activity`
or `signal.spans`.

`senselab.audio.speech_probability(...)` runs the task once. `senselab.audio.SpeechProbability(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "audio.speech_probability", "inputs": {"audio": "<path>"}, "params": {}, "model": "url:https://raw.githubusercontent.com/snakers4/silero-vad/63d4a2a7bfce8cd9bb39ed8fa0afcb5236d73e01/src/silero_vad/data/silero_vad.onnx#sha256=f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31", "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `audio` | `Audio` | The recording to listen to, one channel at 16 kHz. Give a path to a local file, read when the call runs, or the Audio object. |

### Settings

Base for a task's params.

No params.

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `silero` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-2-Clause) AND (BSD-2-Clause-Patent) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (BSD-3-Clause-Clear) AND (FTL OR GPL-2.0-or-later) AND (GPL-2.0-only) AND (GPL-2.0-or-later) AND (GPL-3.0-or-later WITH GCC-exception-3.1) AND (LGPL-2.1-or-later) AND (LGPL-3.0-or-later) AND (LGPL-3.0-or-later OR GPL-2.0-or-later) AND (MIT) AND (MPL-2.0 AND MIT) AND (PSF-2.0) AND (Zlib) AND (libpng-2.0) | strong | every value |

### Machine-readable

[audio.speech_probability.json](audio.speech_probability.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
