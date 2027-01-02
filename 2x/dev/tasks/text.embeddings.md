# `text.embeddings`

A vector that places one text in the model's space: texts with similar meaning are close.

**Helps answer:** [What was said, and when?](../questions/what-was-said/index.html)

**Used for:** Comparing, grouping or searching texts by meaning, and features for models of behavior.

<div class="glance" markdown="1">

- **Runs on:** CPU, NVIDIA GPU
- **Default model:** `google/embeddinggemma-2`, Apache-2.0, no sign-up; commercial use: yes
- **Refused until you allow it:** `sentence-transformers/all-MiniLM-L6-v2`, `Qwen/Qwen3-Embedding-0.6B`, `microsoft/harrier-oss-v1-270m` ([why and how](../concepts.html#licenses))
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-text-embeddings)

</div>

## What you get

### `embedding` (Embedding)

A vector that places one text in the model's space: texts with similar meaning are close.

- **Units:** None; of length 1 when the model or `normalize=True` says so, else as pooled. Compare two by cosine similarity, as `audio.speaker_similarity` does.
- **Time resolution:** One vector per text.

### `tokens` (EmbeddingRows)

One vector per token of the text, from the model's last layer, when `pool` is `none`.

- **Units:** None; as the model gives them unless `normalize=True`.
- **Time resolution:** One row per token, the special tokens the model adds included. A text read in windows gives the rows of each window in turn, so shared tokens appear twice. Rows carry no token text or position.

## Example

```python
import senselab as sl

result = sl.text.embeddings("text text")
embedding = result.outputs["embedding"]
```

## Limits and accuracy

- Accuracy is not evaluated.
- `pool` and `normalize`, when not given, are what the model's repository states, and a model that states none that this tool has is refused until they are given.
- Scores named here are from the MTEB leaderboard (https://huggingface.co/spaces/mteb/leaderboard, 2027-01-02), English v2 and then multilingual v2. They are for written text, not transcribed talk.
- google/embeddinggemma-2 (67.5, 60.5) is multilingual, means its tokens, normalizes, and takes 8192 tokens at once. Its authors advise an `instruction`: `task: sentence similarity | query: ` to compare texts, `task: search result | query: ` for search queries, `title: none | text: ` for the documents searched. Its authors describe its training data only broadly, so its sources are unknown. Its card says deployments must follow the Gemma Prohibited Use Policy (https://ai.google.dev/gemma/prohibited_use_policy).
- ibm-granite/granite-embedding-small-english-r2 (61.1), the smallest openly licensed one, is for English, for computers with little memory. It pools the first token, does not normalize, takes 8192 tokens, and asks no instruction.
- Qwen/Qwen3-Embedding-0.6B (70.5, 64.3) is multilingual, pools the last token, normalizes, and takes 32768 tokens. Its authors advise an `instruction` before search queries only: `Instruct: Given a web search query, retrieve relevant passages that answer the query`, a line break, and `Query:`. Its paper lists MS MARCO, whose terms are non-commercial, among the training data, so it is refused until you accept it: `sl.use(config=sl.RunConfig(licenses=sl.LicensePolicy(accept={"Qwen/Qwen3-Embedding-0.6B"})))`.
- microsoft/harrier-oss-v1-270m (67.7, 66.5) is multilingual, pools the last token, normalizes, and takes 32768 tokens. Its authors say queries need an `instruction`: `Instruct: ` and the task in one sentence, a line break, and `Query: `; documents need nothing. The leaderboard lists MS MARCO among its training data, so it is refused until you accept it: `sl.use(config=sl.RunConfig(licenses=sl.LicensePolicy(accept={"microsoft/harrier-oss-v1-270m"})))`.
- sentence-transformers/all-MiniLM-L6-v2 (59.0) is for English, takes 256 tokens and normalizes its mean over the tokens. Its card names training data with non-commercial terms, so it is refused until you accept it: `sl.use(config=sl.RunConfig(licenses=sl.LicensePolicy(accept={"sentence-transformers/all-MiniLM-L6-v2"})))`.
- Vectors made with and without an `instruction`, or with different ones, are not to be compared. A text read in windows holds the instruction in the first only.
- A longer text is embedded in windows, whose vectors are averaged by their token counts; `sentence-transformers` cuts it instead, as `long_text="truncate"` does.
- Only the last layer is given.
- A blank text has no vector.

<a id="choosing-a-backend"></a>

## Choosing a model

**The default model.** A default model is chosen because most people can use it, not for best performance. Why this one: Apache-2.0 and no sign-up; 67.5 English v2 and 60.5 multilingual v2 on the MTEB leaderboard (https://huggingface.co/spaces/mteb/leaderboard, 2027-01-02, written text). Its authors describe the training data only broadly, so its sources are unknown, and say deployments must follow the Gemma Prohibited Use Policy. senselab has not evaluated it. No more accurate model is recorded here. [How to choose another](../concepts.html#default-models).

Name a model as `model=sl.text.embeddings.models.<name>`, or give its id and commit as the last column of the table below writes it; `print(sl.text.embeddings.models)` shows the table in short. The model picks the backend: among backends that serve the model, the first listed runs, unless the execution profile's `stack_preferences` name another ([Concepts](../concepts.html#choosing-a-backend)).

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `transformers` | Hugging Face encoders, on a CPU or a GPU, loaded through transformers. | this Python | cuda, cpu | not declared | yes | yes |

Models:

| Name | Default | License | Commercial use | Runs by default | Sign-up | GPU | What it gives | Longest input | Backends | Model |
|---|---|---|---|---|---|---|---|---|---|---|
| `EmbeddingGemma2` | yes | Apache-2.0 | yes | yes | no | optional | a vector of 768 numbers for a text, or one for each token | - | transformers | `google/embeddinggemma-2@f9972ac22e696a105c482202646979e33e4b5a1e` |
| `GraniteEmbeddingSmallR2` |  | Apache-2.0 | yes | yes | no | optional | a vector of 384 numbers for a text, or one for each token | - | transformers | `ibm-granite/granite-embedding-small-english-r2@2ab6fa8ea2d674564defd37171ae19079b864b33` |
| `AllMiniLML6V2` |  | Apache-2.0; its card names among the training data MS MARCO, whose terms allow non-commercial research only (https://microsoft.github.io/msmarco/) | yes | refused until you allow it | no | optional | a vector of 384 numbers for a text, or one for each token | - | transformers | `sentence-transformers/all-MiniLM-L6-v2@1110a243fdf4706b3f48f1d95db1a4f5529b4d41` |
| `Qwen3Embedding0_6B` |  | Apache-2.0; its paper (arXiv 2506.05176, Table 6) lists MS MARCO among the training data, whose terms allow non-commercial research only (https://microsoft.github.io/msmarco/) | yes | refused until you allow it | no | optional | a vector of 1024 numbers for a text, or one for each token | - | transformers | `Qwen/Qwen3-Embedding-0.6B@97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` |
| `Harrier270M` |  | MIT; the MTEB leaderboard (https://huggingface.co/spaces/mteb/leaderboard, 2027-01-02) lists MS MARCO among its training data, whose terms allow non-commercial research only (https://microsoft.github.io/msmarco/) | yes | refused until you allow it | no | optional | a vector of 640 numbers for a text, or one for each token | - | transformers | `microsoft/harrier-oss-v1-270m@31de22b673913c7d658c0f03f792d77c2dcf8ebd` |

Refused until you allow it, for its license: `sentence-transformers/all-MiniLM-L6-v2`, `Qwen/Qwen3-Embedding-0.6B`, `microsoft/harrier-oss-v1-270m`. [Licenses](../concepts.html#licenses) says why and how.

<a id="api-details"></a>

## Settings and programming details

Embed a text in the space of the model that produced it: one `Embedding` for the text, or a turn given as it.

When `pool` or `normalize` is not given, it is what the model's repository states (`modules.json` and the pooling
module's `config.json`); a model that states none this task has is refused with a message that says which to give.
`mean`, `cls` and `last` give one vector in `embedding` and `tokens` is `Absent` (`not-requested`); `none` gives one
vector per token in `tokens`, the special tokens the model adds included, and `embedding` is `Absent`. The rows of
a text read in windows are those of each window in turn, so shared and special tokens appear once per window. A
blank text gives `Absent` (`too-short`) in both.
Map over the texts of a transcript's turns to get one vector per turn. A text longer than the model takes is
windowed as `text.classify` windows it, or cut to its first window with `long_text="truncate"`.

`senselab.text.embeddings(...)` runs the task once. `senselab.text.Embeddings(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "text.embeddings", "inputs": {"text": "<text>"}, "params": {}, "model": "google/embeddinggemma-2@f9972ac22e696a105c482202646979e33e4b5a1e", "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `text` | `Text` | The text to embed, such as an utterance or a turn. Give the text itself as a string (not a path), or a PlainText. |

### Settings

Params of `text.embeddings`: pooling, normalization, the instruction before a text, and long texts.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `long_text` | `"window"` or `"truncate"` | `"window"` | A text longer than the model takes is embedded in windows that cover it (`window`), their vectors combined by their token counts, or on its first window alone (`truncate`). |
| `overlap_tokens` | integer (minimum 0) or null | `null` | Tokens each window shares with the one before it, 64 when none are given; under the tokens the model takes. Not taken with `truncate`. |
| `pool` | `"mean"` or `"cls"` or `"last"` or `"none"` or null | `null` | `mean`: the mean over the real tokens of the output layer; `cls`: the first token; `last`: the last real token; `none`: no pooling, one vector per real token in `tokens`, and `embedding` is `Absent`. When not given: the model's own, as its repository states it. |
| `normalize` | boolean or null | `null` | Divide each vector by its length. When not given: the model's own for a text vector, as its repository states it, and off for `none`, the token vectors as the model gives them. |
| `instruction` | string or null | `null` | Text put before each input, as some models advise, such as a task prefix. Vectors made with and without one, or with different ones, are not to be compared. A text read in windows holds it in the first only. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `transformers` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[text.embeddings.json](text.embeddings.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
