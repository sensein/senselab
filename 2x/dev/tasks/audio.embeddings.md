# `audio.embeddings`

A vector that places the recording in the model's space: recordings that sound alike are close.

**Helps answer:** [Who is speaking, and when?](../questions/who-is-speaking-and-when/index.html), [How does the voice sound: pitch, loudness, voice quality, breathiness?](../questions/how-the-voice-sounds/index.html)

**Used for:** Speaker identity checks, clustering recordings by voice, and features for models of speech and voice. Pooled speaker embeddings are compared across sessions to follow a person's voice over time, and to check that recordings filed under one participant come from one speaker. A voice changes with age, a child's most, and close relatives can sound alike: over years, or within a family, check by listening.

<div class="glance" markdown="1">

- **Runs on:** CPU, NVIDIA GPU, Apple GPU
- **Default model:** `speechbrain/spkrec-ecapa-voxceleb`, Apache-2.0, no sign-up; commercial use: yes
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-audio-embeddings)

</div>

## What you get

### `embedding` (Embedding)

A vector that places the recording in the model's space: recordings that sound alike are close.

- **Units:** None; compare vectors by cosine similarity, never by their raw values.
- **Time resolution:** One vector per input recording or clip.

### `layer_embeddings` (LayerEmbeddings)

The model's hidden layers, frame by frame, for analyses that need more than one vector.

- **Units:** None.
- **Time resolution:** One vector per model frame (20 ms for wav2vec 2.0 and Whisper encoders), per layer.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

## Example

```python
from huggingface_hub import hf_hub_download

import senselab as sl

audio = hf_hub_download("sensein/senselab-examples", "audio/read_speech.flac", repo_type="dataset", revision="427e01a65937e8b0996a038afb9178a8ea3b8332")
result = sl.audio.embeddings(audio)
embedding = result.outputs["embedding"]
```

## Limits and accuracy

- Takes mono 16 kHz audio; convert other recordings first with `signal.channels` and `signal.resample`.
- A vector describes the model's view of the recording, not a named acoustic property.
- Vectors from different models, or different layers, cannot be compared.
- Short recordings (under a few seconds) give unstable speaker vectors.
- The default model reads the recording in one pass, so a long one needs much GPU memory: a minute fits, and an hour ran out of memory on an NVIDIA H100. Lengths between were not measured. Cut a long recording first; one vector of an hour also mixes everyone who speaks in it.
- The default model's vectors are made to tell people apart, so they are identifying data. Whether another model's vectors identify a person is not known: treat them the same way.

<a id="choosing-a-backend"></a>

## Choosing a model

**The default model.** A default model is chosen because most people can use it, not for best performance. Why this one: Its license is Apache-2.0, it needs no sign-up, and it runs on a CPU, an NVIDIA GPU, or an Apple GPU. No more accurate model is recorded here. [How to choose another](../concepts.html#default-models).

Name a model as `model=sl.audio.embeddings.models.<name>`, or give its id and commit as the last column of the table below writes it; `print(sl.audio.embeddings.models)` shows the table in short. The model picks the backend: among backends that serve the model, the first listed runs, unless the execution profile's `stack_preferences` name another ([Concepts](../concepts.html#choosing-a-backend)).

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `speechbrain` | ECAPA-TDNN trained to tell speakers apart, the default: use it for who-is-speaking work. | own env `speechbrain` | cuda, mps, cpu | not declared | yes | yes |
| `transformers` | General speech encoders (wav2vec 2.0, Whisper): use them for speech and voice features and for layer-by-layer analysis. | this Python | cuda, cpu | not declared | yes | yes |

Models:

| Name | Default | License | Commercial use | Runs by default | Sign-up | GPU | What it gives | Longest input | Backends | Model |
|---|---|---|---|---|---|---|---|---|---|---|
| `ECAPA` | yes | Apache-2.0 | yes | yes | no | optional | vectors that tell speakers apart | - | speechbrain | `speechbrain/spkrec-ecapa-voxceleb@0f99f2d0ebe89ac095bcc5903c4dd8f72b367286` |
| `Wav2Vec2Base` |  | Apache-2.0 | yes | yes | no | optional | general vectors of speech, layer by layer | - | transformers | `facebook/wav2vec2-base@0b5b8e868dd84f03fd87d01f9c4ff0f080fecfe8` |
| `WhisperLargeV3` |  | Apache-2.0 | yes | yes | no | optional | general vectors of speech, layer by layer, from Whisper's encoder | - | transformers | `openai/whisper-large-v3@06f233fe06e710322aca913c1bc4249a0d71fce1` |

<a id="api-details"></a>

## Settings and programming details

Embed mono speech in the space of the model that produced it.

The output layer mean-pooled is one `Embedding`, and `layer_embeddings` is `Absent` (`not-requested`). Any other
choice of `layers` and `pool` is one `LayerEmbeddings`, a stack of layers by frames, and `embedding` is `Absent`.
A backend that does not give a choice refuses it at plan time. `layers="all"` runs the model with every hidden
layer held, so its items are limited in length (a content fault names the limit).

With the default model, the result's provenance has the count `shorter_than_training` under `senselab:validation`:
1 for audio shorter than the 3.0 s pieces the model was trained on, else 0. A vector of a shorter piece may tell
speakers apart less well; how much less was not measured here.

`senselab.audio.embeddings(...)` runs the task once. `senselab.audio.Embeddings(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "audio.embeddings", "inputs": {"audio": "<path>"}, "params": {}, "model": "speechbrain/spkrec-ecapa-voxceleb@0f99f2d0ebe89ac095bcc5903c4dd8f72b367286", "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `audio` | `Audio` | The speech to embed, one channel, best of one speaker. Give a path to a local file, read when the call runs, or the Audio object. |

### Settings

Params of `audio.embeddings`: the model's `output` layer or `all` its hidden layers, `mean`-pooled or not.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `layers` | `"output"` or `"all"` | `"output"` | `output`: the model's output layer; `all`: every hidden layer, the embedding layer first. |
| `pool` | `"mean"` or `"none"` | `"mean"` | `mean`: one frame, the mean over the item's frames; `none`: a vector per frame of the model. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `speechbrain` | 4 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MIT-0) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | `layers`: 'output'; `pool`: 'mean' |
| `transformers` | 4 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[audio.embeddings.json](audio.embeddings.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 2.

### What the record of a result counts

- The result's record, under `senselab:validation`, counts: `shorter_than_training`, 1 for audio shorter than the pieces the model was trained on.
