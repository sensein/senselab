# `metrics.asr_agreement`

The word count of each transcript, the primary scored against the secondary (`inter_system_wer`), the word edits over the longer count (`inter_system_disagreement`) and the primary's word confidences, over the whole recording.

**Helps answer:** [What was said, and when?](../questions/what-was-said/index.html), [How well does a model do on my data?](../questions/evaluating-models/index.html)

**Used for:** Finding the recordings or turns where two recognizers disagree, to check by hand, without a reference transcript.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-metrics-asr-agreement)

</div>

## What you get

### `recording` (RecognizerAgreement)

The word count of each transcript, the primary scored against the secondary (`inter_system_wer`), the word edits over the longer count (`inter_system_disagreement`) and the primary's word confidences, over the whole recording.

- **Units:** `start_ns`/`end_ns`, integer nanoseconds of what was measured; word counts, ratios and probabilities.
- **Time resolution:** One row per recording.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

<details markdown="1">
<summary>7 columns from the <code>numpy-asr-agreement</code> backend, with their units</summary>

| Column | Unit |
|---|---|
| `n_primary_words` | words |
| `n_secondary_words` | words |
| `inter_system_wer` | ratio |
| `inter_system_disagreement` | ratio |
| `mean_confidence` | probability |
| `min_confidence` | probability |
| `low_confidence_fraction` | ratio |

</details>

### `by_span` (RecognizerAgreement)

The word count of each transcript, the primary scored against the secondary (`inter_system_wer`), the word edits over the longer count (`inter_system_disagreement`) and the primary's word confidences, over the words of each span you give, such as a speaker turn.

- **Units:** `start_ns`/`end_ns`, integer nanoseconds of what was measured; word counts, ratios and probabilities.
- **Time resolution:** One row per span.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

<details markdown="1">
<summary>7 columns from the <code>numpy-asr-agreement</code> backend, with their units</summary>

| Column | Unit |
|---|---|
| `n_primary_words` | words |
| `n_secondary_words` | words |
| `inter_system_wer` | ratio |
| `inter_system_disagreement` | ratio |
| `mean_confidence` | probability |
| `min_confidence` | probability |
| `low_confidence_fraction` | ratio |

</details>

## Example

```python
import senselab as sl

result = sl.metrics.asr_agreement(primary, secondary)  # primary, secondary: values an earlier call returned
recording = result.outputs["recording"]
```

## Limits and accuracy

- Agreement is not accuracy: no column is an error rate of either transcript, and the predicted error rate (`estimate`) is always absent.
- Measuring by span needs word times in both transcripts, and words are not split by speaker.
- The default hesitation words and low-confidence threshold come from senselab 1.x and are not fitted or checked on any 2.x recognizer.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy-asr-agreement` (stack `metric`) | The only backend: word edit distance, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Measure how far a `secondary` recognizer's transcript agrees with the `primary` one, without a reference.

Without `spans` it fills the output `recording`, one row over the primary's extent (an empty span on the clock
`untimed` when it has none). With them it fills `by_span`, a row for each of `spans`, such as speaker turns, in
order and with its label, over the words whose midpoint the half-open span holds; both transcripts then need word
times. The other output is `Absent` (`not-requested`). The words are not split by speaker, so for overlapping
speech give one speaker's at a time.

Each output's `measures` are the word counts; the primary scored against the secondary, `inter_system_wer`; the word
edits over the longer count, `inter_system_disagreement`; and the primary's word confidences. An undefined value is
NaN. None of them is an error rate of the primary: `metrics.wer` measures that against a reference.

Words are compared without case and punctuation; in scripts written without spaces, such as Chinese, Japanese and
Thai, each letter counts as a word.

`estimate`, a predicted error rate, is always `Absent` (`no-verified-producer`).

Memory grows about linearly with the length of the transcripts.

`senselab.metrics.asr_agreement(...)` runs the task once. `senselab.metrics.AsrAgreement(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "metrics.asr_agreement", "inputs": {"primary": "<object>", "secondary": "<object>"}, "params": {}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `primary` | `Transcript` | The transcript whose words are counted. Give the Transcript object as its format schema gives it; a string is not read as a path. |
| `secondary` | `Transcript` | The transcript of another recognizer of the same recording. Give the Transcript object as its format schema gives it; a string is not read as a path. |
| `spans` | `Intervals` | May be left out. Without it, the whole recording is measured (`recording`). The spans to measure one by one (`by_span`), such as speaker turns. Give the Intervals object as its format schema gives it; a string is not read as a path. |

### Settings

Params of `metrics.asr_agreement`: how words are counted and scored.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `filler_words` | array of string | `["uh", "um", "uhm", "umm", "er", "erm", "ah", "eh", "ehm", "hm", "hmm", "mm", "mhm"]` | Normalized words left out of both transcripts. Omitted, the packaged English hesitations. |
| `low_confidence_threshold` | number (minimum 0, maximum 1) | `0.45` | The confidence below which a word of `primary` counts in `low_confidence_fraction`. |

Constraints between inputs or settings:

- `{"kind": "inputs_agree", "ports": ["primary", "secondary"], "property": "clock_id"}`
- `{"kind": "inputs_agree", "ports": ["primary", "spans"], "property": "clock_id"}`

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy-asr-agreement` | 3 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[metrics.asr_agreement.json](metrics.asr_agreement.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 3.
