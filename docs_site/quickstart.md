# Quick start

This script writes a one-second tone, resamples it from 16 kHz to 8 kHz with one call, then runs the same task
over a one-record dataset. It needs no model download and no GPU. CI runs this exact file on every pull request.

<!-- generated: quickstart -->

Run it from a checkout with `uv run python docs_site/quickstart.py`. The first call takes longer than the rest,
because senselab starts its worker. `result.reused` says whether a call's result came from the store.

## The same pattern for every task

Every task is called the same way: inputs first, then params by keyword, then optionally `model=` and
`backend_params=`. A path to a file is read for you.

```python
import senselab as sl

transcript = sl.audio.speech_to_text("interview.wav", language="en").outputs["transcript"]
turns = sl.audio.diarize("interview.wav", num_speakers=2).outputs["turns"]
```

These two download their models on first use; `audio.diarize`'s default model is gated (see [Install](install.html)).

To run a task over many recordings, configure it once and map it over a dataset:

```python
dataset = sl.Dataset.layout("path/to/recordings")
results = sl.audio.SpeechToText(language="en").map(dataset)
for record, output in results:
    ...
```

Next: the [task list](tasks.html), or [Concepts](concepts.html) for what happens underneath.
