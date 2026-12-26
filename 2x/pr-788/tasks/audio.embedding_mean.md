# `audio.embedding_mean`

A vector that places the recording in the model's space: recordings that sound alike are close.

Helps answer: [Who is speaking, and when?](../index.html#who-is-speaking-and-when)

## What you get

### `mean` (Embedding)

A vector that places the recording in the model's space: recordings that sound alike are close.

- **Units:** None; compare vectors by cosine similarity, never by their raw values.
- **Time resolution:** One vector per input recording or clip.




## What it is used for

The centre of a set of embeddings, for example of a whole cohort, to subtract with `audio.embedding_centre`.

## Limits

- Needs at least two embeddings from one model.

## Choosing a backend

The execution profile picks the backend: by default the first listed that serves the model.

| Backend | Pick it when | Runs in | Devices | GPU memory | Commercial use |
|---|---|---|---|---|---|
| `numpy` | The only backend: plain arithmetic, no model. | this Python | cpu | - | yes |

This task loads no model.

## Example

```python
import senselab as sl

result = sl.audio.embedding_mean(embeddings)  # embeddings: values an earlier call returned
mean = result.outputs["mean"]
```

## API details

Average embeddings of one space, as given and not normalised: the `mean`, at least two of them.

`senselab.audio.embedding_mean(...)` runs the task once. `senselab.audio.EmbeddingMean(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "audio.embedding_mean", "inputs": {"embeddings": "<object>"}, "params": {}, "model": null, "backend_params": {}}`.

Inputs:

| Port | Type | Given as |
|---|---|---|
| `embeddings` | `list[Embedding]` | a JSON value |

Params. Base for a task's params.

No params.

Backends in detail:

| Backend | Version | Code licence | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

Machine-readable: [audio.embedding_mean.json](audio.embedding_mean.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
