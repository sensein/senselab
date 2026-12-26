# `audio.embeddings`

A vector that places the recording in the model's space: recordings that sound alike are close.

Helps answer: [Who is speaking, and when?](../index.html#who-is-speaking-and-when), [How does the voice sound: pitch, loudness, voice quality, breathiness?](../index.html#how-the-voice-sounds)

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



## What it is used for

Speaker identity checks, clustering recordings by voice, and features for models of speech and voice. Pooled speaker embeddings are compared across sessions to follow a person's voice over time, and to check that recordings filed under one participant come from one speaker.

## Limits

- A vector describes the model's view of the recording, not a named acoustic property.
- Vectors from different models, or different layers, cannot be compared.
- Short recordings (under a few seconds) give unstable speaker vectors.

## Choosing a backend

The execution profile picks the backend: by default the first listed that serves the model.

| Backend | Pick it when | Runs in | Devices | GPU memory | Commercial use |
|---|---|---|---|---|---|
| `speechbrain` | ECAPA-TDNN trained to tell speakers apart, the default: use it for who-is-speaking work. | own env `speechbrain` | cuda, mps, cpu | - | yes |
| `transformers` | General speech encoders (wav2vec 2.0, Whisper): use them for speech and voice features and for layer-by-layer analysis. | this Python | cuda, cpu | - | yes |

Models:

| Model | Backends | Licence | Commercial use | Gated | Longest input | Default |
|---|---|---|---|---|---|---|
| `speechbrain/spkrec-ecapa-voxceleb` | speechbrain | Apache-2.0 | yes | no | - | yes |
| `facebook/wav2vec2-base` | transformers | Apache-2.0 | yes | no | - |  |
| `openai/whisper-large-v3` | transformers | Apache-2.0 | yes | no | - |  |

## Example

```python
from huggingface_hub import hf_hub_download

import senselab as sl

audio = hf_hub_download("sensein/senselab-examples", "audio/read_speech.flac", repo_type="dataset", revision="427e01a65937e8b0996a038afb9178a8ea3b8332")
result = sl.audio.embeddings(audio)
embedding = result.outputs["embedding"]
```

## API details

Embed mono speech in the space of the model that produced it.

The output layer mean-pooled is one `Embedding`, and `layer_embeddings` is `Absent` (`not-requested`). Any other
choice of `layers` and `pool` is one `LayerEmbeddings`, a stack of layers by frames, and `embedding` is `Absent`.
A backend that does not give a choice refuses it at plan time. `layers="all"` runs the model with every hidden
layer held, so its items are limited in length (a content fault names the limit).

`senselab.audio.embeddings(...)` runs the task once. `senselab.audio.Embeddings(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "audio.embeddings", "inputs": {"audio": "<path>"}, "params": {}, "model": "speechbrain/spkrec-ecapa-voxceleb@0f99f2d0ebe89ac095bcc5903c4dd8f72b367286", "backend_params": {}}`.

Inputs:

| Port | Type | Given as |
|---|---|---|
| `audio` | `Audio` | a path to a local file, read when the call runs, or the Audio object |

Params. Params of `audio.embeddings`: the model's `output` layer or `all` its hidden layers, `mean`-pooled or not.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `layers` | `"output"` or `"all"` | `"output"` | `output`: the model's output layer; `all`: every hidden layer, the embedding layer first. |
| `pool` | `"mean"` or `"none"` | `"mean"` | `mean`: one frame, the mean over the item's frames; `none`: a vector per frame of the model. |

Backends in detail:

| Backend | Version | Code licence | Copyleft | Supports |
|---|---|---|---|---|
| `speechbrain` | 3 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MIT-0) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | `layers`: 'output'; `pool`: 'mean' |
| `transformers` | 4 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

Machine-readable: [audio.embeddings.json](audio.embeddings.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 2.
