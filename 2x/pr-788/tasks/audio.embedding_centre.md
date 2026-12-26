# `audio.embedding_centre`

A vector that places the recording in the model's space: recordings that sound alike are close.

Helps answer: [Who is speaking, and when?](../index.html#who-is-speaking-and-when)

## What you get

### `centred` (Embedding)

A vector that places the recording in the model's space: recordings that sound alike are close.

- **Units:** None; compare vectors by cosine similarity, never by their raw values.
- **Time resolution:** One vector per input recording or clip.




## What it is used for

Removing what all recordings share (microphone, room, model bias) before comparing voices.

## Limits

- The centre must come from the same model as the embedding.

## Choosing a backend

The execution profile picks the backend: by default the first listed that serves the model.

| Backend | Pick it when | Runs in | Devices | GPU memory | Commercial use |
|---|---|---|---|---|---|
| `numpy` | The only backend: plain arithmetic, no model. | this Python | cpu | - | yes |

This task loads no model.

## Example

```python
import senselab as sl

result = sl.audio.embedding_centre(embedding, centre)  # embedding, centre: values an earlier call returned
centred = result.outputs["centred"]
```

## API details

Subtract a `centre` of an embedding's space from it: the `centred` embedding, in the same space.

`senselab.audio.embedding_centre(...)` runs the task once. `senselab.audio.EmbeddingCentre(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "audio.embedding_centre", "inputs": {"embedding": "<object>", "centre": "<object>"}, "params": {}, "model": null, "backend_params": {}}`.

Inputs:

| Port | Type | Given as |
|---|---|---|
| `embedding` | `Embedding` | the Embedding object as its format schema gives it; a string is not read as a path |
| `centre` | `Embedding` | the Embedding object as its format schema gives it; a string is not read as a path |

Params. Base for a task's params.

No params.

Backends in detail:

| Backend | Version | Code licence | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

Machine-readable: [audio.embedding_centre.json](audio.embedding_centre.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
