# Quick start

This script writes a one-second tone, resamples it from 16 kHz to 8 kHz with one call, then runs the same task
over a one-record dataset. It needs no model download and no GPU. CI runs this exact file on every pull request.

```python
"""Quick start: resample one recording, then run the same task over a dataset."""

import math
import struct
import tempfile
import wave
from pathlib import Path

import senselab as sl

# A one-second 440 Hz tone at 16 kHz, written with the standard library.
folder = Path(tempfile.mkdtemp())
tone = folder / "tone.wav"
with wave.open(str(tone), "wb") as out:
    out.setnchannels(1)
    out.setsampwidth(2)
    out.setframerate(16000)
    out.writeframes(
        b"".join(struct.pack("<h", round(8000 * math.sin(2 * math.pi * 440 * n / 16000))) for n in range(16000))
    )

# One call. The result holds the outputs, their identity and where the call ran.
result = sl.signal.resample(tone, target_rate=8000)
audio = result.outputs["series"]
print(audio.sampling_rate, audio.read().shape)  # 8000.0 (1, 8000)

# The same task over a dataset: one job per record, its results in a ResultSet.
dataset = sl.Dataset.from_records([{"id": "tone", "inputs": {"series": str(tone)}}])
results = sl.signal.Resample(target_rate=8000).map(dataset)
stored = results.outputs("series")["tone"]  # a run returns each output in its JSON form
print(stored["identity"] == audio.identity)  # True: the same content has the same identity
```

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
