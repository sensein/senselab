"""Quick start: resample one recording, then run the same task over a dataset."""

import math
import struct
import tempfile
import wave
from pathlib import Path

import senselab as sl

# A one-second 440 Hz tone at 16 kHz, written with the standard library.
folder = tempfile.TemporaryDirectory()  # deleted when Python ends
tone = Path(folder.name) / "tone.wav"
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
