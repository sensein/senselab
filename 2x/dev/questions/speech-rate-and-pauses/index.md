# How is the speech produced: rate, pauses, articulation?

The timing of every word and of the gaps between them, the spans where sound is present, voiced and unvoiced segment rates and lengths (eGeMAPS), formant frequencies, and in a conversation the disfluencies, the gaps and overlaps between speakers. Speaking rate and pause lengths are computed from these; a speech-rate measure in `audio.voice_features` is planned ([#751](https://github.com/sensein/senselab/issues/751)).

## Tasks

| Task | What it gives |
|---|---|
| [`audio.speech_probability`](../../tasks/audio.speech_probability.html) | For each 32 ms chunk of the recording, the model's probability that it holds speech. |
| [`signal.activity`](../../tasks/signal.activity.html) | Where a level track (such as an envelope in dB) is above a threshold, with hysteresis, with its highest value in each span (`peak`) and the seconds the span takes to it (`rise_s`). |
| [`text.disfluencies`](../../tasks/text.disfluencies.html) | Each filled pause, repetition, cut-off word and prolongation, with the silence around filled pauses. |

Also useful here: [`audio.speech_to_text`](../../tasks/audio.speech_to_text.html), [`audio.align`](../../tasks/audio.align.html), [`signal.envelope`](../../tasks/signal.envelope.html), [`signal.segment`](../../tasks/signal.segment.html), [`signal.background_level`](../../tasks/signal.background_level.html), [`audio.voice_features`](../../tasks/audio.voice_features.html), [`audio.turn_taking_events`](../../tasks/audio.turn_taking_events.html), [`labels.floor_transfers`](../../tasks/labels.floor_transfers.html), [`labels.overlaps`](../../tasks/labels.overlaps.html), [`text.turns`](../../tasks/text.turns.html).

## Ready-made pipelines

- [`voice_activity` pipeline](../../pipelines.html#voice_activity): Find where anyone is speaking in a recording, for talk time or to cut out silence.

## Example

Example (`docs_site/examples/speech-rate-and-pauses.py`), reading the public [sensein/senselab-examples](https://huggingface.co/datasets/sensein/senselab-examples) dataset at a pinned commit:

```python
"""Speech rate and pauses: words per minute and pauses from the word times of a conversation."""
# runs-on: cpu

from huggingface_hub import hf_hub_download

import senselab as sl

PAUSE_S = 0.25  # the shortest gap between words counted as a pause; choose it for your study

conversation = hf_hub_download(
    "sensein/senselab-examples",
    "audio/conversation_two_speakers.flac",
    repo_type="dataset",
    revision="427e01a65937e8b0996a038afb9178a8ea3b8332",
)
transcript = sl.audio.speech_to_text(conversation, language="en").outputs["transcript"]
words = [w for segment in transcript.segments for w in segment.children if w.span is not None]
seconds = (words[-1].span.end_ns - words[0].span.start_ns) / 1e9
gaps = [(b.span.start_ns - a.span.end_ns) / 1e9 for a, b in zip(words, words[1:])]
print(f"{len(words) / seconds * 60:.0f} words per minute over {seconds:.1f} s")
print(f"{sum(g >= PAUSE_S for g in gaps)} pauses of {PAUSE_S * 1000:.0f} ms or more")
```

Output, recorded by [CI run](https://github.com/sensein/senselab/actions/runs/53281290186) on `2027-01-02T10:01:42+00:00`: senselab `fef9474bce5c` (built from `fef9474bce5c`), dataset revision `427e01a65937`; calls: `audio.speech_to_text` v`1` on `transformers` v`14` (`cpu`, model `openai/whisper-large-v3-turbo@41f01f3fe87f28c78e2fbf8b568835947dd65ed9`, the default).

```text
114 words per minute over 41.6 s
7 pauses of 250 ms or more
```