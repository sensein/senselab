# `audio.vocal_affect`

How the voice sounds, window by window: `valence` (0 very negative, 1 very positive), `arousal` (0 very calm, 1 very active), and `dominance` (0 very weak, 1 very strong), as the model learned them from raters' averages. `valence` and `arousal` are named as in `video.facial_affect`, where they run from -1 to 1. A window shorter than `min_length_s` (1 second unless set), or whose samples are all equal, is NaN.

**Helps answer:** [What emotion or affect is expressed?](../questions/emotion-and-affect/index.html)

**Used for:** Describing how valence, arousal, and dominance heard in a voice differ between conditions or change over a conversation, in adults who speak English, as an exploratory measure.

<div class="glance" markdown="1">

- **Runs on:** CPU, NVIDIA GPU
- **Default model:** `3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes`, MIT, no sign-up; commercial use: yes
- **Refused until you allow it:** `3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes` ([why and how](../concepts.html#licenses))
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-audio-vocal-affect)

</div>

## What you get

### `affect` (Intervals)

- **Units:** Numbers that are about 0 to 1 and can fall a little outside; one column each. Windows are `start_ns`/`end_ns`, integer nanoseconds, labeled by their span, or by their number without `spans`.
- **Time resolution:** One row per window: with `win_length_s`, windows of that length every `hop_length_s` (half the window when not given); without it, windows of 12 seconds, the model's longest input, that tile each span.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

## Example

```python
from huggingface_hub import hf_hub_download

import senselab as sl

audio = hf_hub_download("sensein/senselab-examples", "audio/read_speech.flac", repo_type="dataset", revision="427e01a65937e8b0996a038afb9178a8ea3b8332")
result = sl.audio.vocal_affect(audio)
affect = result.outputs["affect"]
```

## Limits and accuracy

- Takes mono 16 kHz audio; convert other recordings first with `signal.channels` and `signal.resample`.
- The numbers are not measures of what a person feels, of mood, or of any clinical state. Not evaluated by senselab.
- On natural podcast speech (MSP-Podcast, test set 3 of the Odyssey 2024 challenge), the authors give a concordance correlation (CCC) with the raters' average of 0.577 for `valence`, 0.577 for `arousal`, and 0.405 for `dominance` (multi-task model; https://github.com/MSP-UTD/MSP-Podcast_Challenge/blob/main/Baseline_Model.pdf). The column labels of the model's card give `arousal` and `dominance` the other way round. Raters agreed only moderately: Krippendorff's alpha, a different measure, was 0.59, 0.61, and 0.58 on test set 3 of MSP-Podcast 2.0 (https://arxiv.org/abs/2509.09791).
- English only, and trained on podcasts. Tried on no children.
- The default model is refused until you allow it: its card gives MIT, but it was trained on MSP-Podcast, whose academic agreement allows non-commercial research only. To allow it: `allowed = {"3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes"}`, then `sl.use(config=sl.RunConfig(licenses=sl.LicensePolicy(accept=allowed)))`.
- Do not read low values in speech affected by a speech or voice disorder as feelings. A sibling of this model, which names emotions, called 69 to 82 % of the less intelligible read speech of people with Parkinson's disease, cerebral palsy, ALS, or similar conditions "sad", and 49 to 74 % of the more intelligible, against 4 % of the read speech of others (https://arxiv.org/abs/2504.16283). That study did not test this model in the same way.
- The model was trained on turns of about 3 to 11 seconds. On 614 utterances of read English of 10 seconds or more (LibriSpeech), the values of a piece of 1 second were off from those of the utterance's first 12 seconds by 0.06 to 0.07 in the mean, and of a piece of 2.75 seconds by 0.03 to 0.05; two utterances differ by about 0.1. With `min_length_s` 1, turns under 1 second get no values.
- It does not look for a voice: noise or music gets numbers too.

<a id="choosing-a-backend"></a>

## Choosing a model

**The default model.** A default model is chosen because most people can use it, not for best performance. This one is an exception: a run refuses `3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes` until you accept the terms. Why this one: Its card gives MIT and it needs no sign-up, but its training data has non-commercial terms; no other model here does this task. No more accurate model is recorded here. [How to choose another](../concepts.html#default-models).

Name a model as `model=sl.audio.vocal_affect.models.<name>`, or give its id and commit as the last column of the table below writes it; `print(sl.audio.vocal_affect.models)` shows the table in short. The model picks the backend: among backends that serve the model, the first listed runs, unless the execution profile's `stack_preferences` name another ([Concepts](../concepts.html#choosing-a-backend)).

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `transformers` | WavLM large with three regression outputs, the default and only one. | this Python | cuda, cpu | not declared | yes | yes |

Models:

| Name | Default | License | Commercial use | Runs by default | Sign-up | GPU | What it gives | Longest input | Backends | Model |
|---|---|---|---|---|---|---|---|---|---|---|
| `OdysseyWavLM` | yes | MIT; its card names the training data MSP-Podcast, whose academic license allows internal non-commercial research only (https://lab-msp.com/MSP/publications/Busso-FDPDTUA-MSP-Podcast-v4.pdf) | yes | refused until you allow it | no | optional | valence, arousal, and dominance heard in a voice | 12 s | transformers | `3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes@00d0e12ba9bf957f5aeea36e8663c8c61cb50ac9` |

Refused until you allow it, for its license: `3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes`. [Licenses](../concepts.html#licenses) says why and how.

<a id="api-details"></a>

## Settings and programming details

Score how a voice sounds in mono speech: `valence`, `arousal`, and `dominance`, one row per window.

`spans` says where to look: any `Intervals` on the audio's clock, such as the turns of `audio.diarize`. Without it
the whole recording is one span. Each span is windowed on its own, and its rows have its label; without `spans` the
rows are labeled by their number. A span no longer than a window is one window, and a longer one ends in a full
window that may overlap the one before. A span outside the audio is refused.

The numbers are the model's own. It learned the average of raters' scores on a scale from 1 to 7, moved to 0 to 1:
`valence` 0 very negative and 1 very positive, `arousal` 0 very calm and 1 very active, `dominance` 0 very weak and
1 very strong. About 0.5 is the middle of the scale. A number can fall a little outside 0 to 1. A window shorter
than `min_length_s` (1 second unless set) or than 25 milliseconds, or whose samples are all equal, has missing
values (NaN).

The default model is refused until you allow it: its card gives MIT, but it was trained on MSP-Podcast, whose
academic agreement allows non-commercial research only. To allow it:
`allowed = {"3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes"}`, then
`sl.use(config=sl.RunConfig(licenses=sl.LicensePolicy(accept=allowed)))`.

It does not look for a voice: noise or music gets numbers too. The numbers describe how a voice was heard by
raters of other recordings; they do not measure what a person feels.

Limit: on natural podcast speech (test set 3 of the Odyssey 2024 challenge, from MSP-Podcast), the authors give a
concordance correlation (CCC) with the raters' average of 0.577 for `valence`, 0.577 for `arousal`, and 0.405 for
`dominance` (multi-task model;
https://github.com/MSP-UTD/MSP-Podcast_Challenge/blob/main/Baseline_Model.pdf). The column labels of the model's
card give `arousal` and `dominance` the other way round. Raters agreed with each other only moderately:
Krippendorff's alpha was 0.59, 0.61, and 0.58 on test set 3 of MSP-Podcast 2.0
(https://arxiv.org/abs/2509.09791). Alpha and CCC are different measures. Not evaluated by senselab.

Limit: trained on English podcasts, and not tested on other languages.

Limit: tried on no children.

Limit: do not read low values in speech affected by a speech or voice disorder as feelings. A sibling of this
model, which names emotions, called 69 to 82 % of the less intelligible read speech of people with Parkinson's
disease, cerebral palsy, ALS, or similar conditions "sad", and 49 to 74 % of the more intelligible, against 4 % of
the read speech of others (https://arxiv.org/abs/2504.16283).

Limit: the model was trained on turns of about 3 to 11 seconds. On 614 utterances of read English of 10 seconds
or more (LibriSpeech), the values of a piece of 1 second were off from those of the utterance's first 12 seconds
by 0.06 to 0.07 in the mean, of a piece of 0.5 seconds by 0.07 to 0.08, of a piece of 2.75 seconds by 0.03 to
0.05; two utterances differ by about 0.1. A piece of 25 milliseconds gave numbers far outside 0 to 1.

`senselab.audio.vocal_affect(...)` runs the task once. `senselab.audio.VocalAffect(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "audio.vocal_affect", "inputs": {"audio": "<path>"}, "params": {}, "model": "3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes@00d0e12ba9bf957f5aeea36e8663c8c61cb50ac9", "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `audio` | `Audio` | The recording to score, one channel, at 16 kHz. Give a path to a local file, read when the call runs, or the Audio object. |
| `spans` | `Intervals` | May be left out. Without it, the whole recording. With it, where to look: any intervals on the recording's clock, such as the turns of `audio.diarize`. Give the Intervals object as its format schema gives it; a string is not read as a path. |

### Settings

Params of `audio.vocal_affect`: windows of `win_length_s` every `hop_length_s` inside each span.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `win_length_s` | number (exclusiveMinimum 0) or null | `null` | Window length in seconds, at most the model's longest input (12 s for the default model). None: windows of that length, tiling each span. |
| `hop_length_s` | number (exclusiveMinimum 0) or null | `null` | Seconds between window starts; None is half of `win_length_s`. |
| `min_length_s` | number (minimum 0) | `1.0` | A window shorter than this, in seconds, gets missing values: the shorter the window, the further its values are from those of the whole utterance. |

Constraints between inputs or settings:

- `{"kind": "inputs_agree", "ports": ["audio", "spans"], "property": "clock_id"}`

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `transformers` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[audio.vocal_affect.json](audio.vocal_affect.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
