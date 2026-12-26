# `audio.speaker_similarity`

How alike two voice embeddings are.

Helps answer: [Who is speaking, and when?](../index.html#who-is-speaking-and-when)

## What you get

### `similarity` (Annotation)

How alike two voice embeddings are.

- **Units:** Cosine similarity, from -1 to 1; higher is more alike.
- **Time resolution:** One score per pair.
- **Stored as:** `start_ns` (ns), `end_ns` (ns)



## What it is used for

Checking whether a recording matches a participant's enrolled voice, with a threshold you choose and validate on your data.

## Limits

- The score is not a decision; what counts as the same speaker depends on the model and the data.

## Choosing a backend

The execution profile picks the backend: by default the first listed that serves the model.

| Backend | Pick it when | Runs in | Devices | GPU memory | Commercial use |
|---|---|---|---|---|---|
| `numpy` | The only backend: plain arithmetic, no model. | this Python | cpu | - | yes |

This task loads no model.

## Example

```python
import senselab as sl

result = sl.audio.speaker_similarity(left, right)  # left, right: values an earlier call returned
similarity = result.outputs["similarity"]
```

## API details

Score how alike two embeddings of one space are: an `Annotation` labelled `cosine`, scored by their cosine.

The score is a measurement; whether it means the same speaker is the caller's threshold to apply. To compare
embeddings about a mean, give it the outputs of `audio.embedding_centre`.

`senselab.audio.speaker_similarity(...)` runs the task once. `senselab.audio.SpeakerSimilarity(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "audio.speaker_similarity", "inputs": {"left": "<object>", "right": "<object>"}, "params": {}, "model": null, "backend_params": {}}`.

Inputs:

| Port | Type | Given as |
|---|---|---|
| `left` | `Embedding` | the Embedding object as its format schema gives it; a string is not read as a path |
| `right` | `Embedding` | the Embedding object as its format schema gives it; a string is not read as a path |

Params. Base for a task's params.

No params.

Backends in detail:

| Backend | Version | Code licence | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

Machine-readable: [audio.speaker_similarity.json](audio.speaker_similarity.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
