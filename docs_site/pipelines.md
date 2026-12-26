# Pipelines

A pipeline is a ready-made workflow for a research need: it chains tasks so that the output of one step is the
input of the next, and runs over every recording in a dataset. Each step is cached on its own, so changing a late
step never reruns the early ones.

<!-- generated: pipelines -->

## Building your own

`sl.Pipeline` chains any tasks. This one mixes each recording to mono,
resamples it to 16 kHz and transcribes it. `pipeline.map` over a
list input runs the steps once per record:

```python
from pathlib import Path

import senselab as sl

pipeline = sl.Pipeline("transcribe_at_16k")
audio = pipeline.map(pipeline.input("audio", "list[Audio]"))
mono = pipeline.add(sl.signal.Channels(op="mean"), series=audio)
rated = pipeline.add(sl.signal.Resample(target_rate=16000), series=mono.out.channels)
asr = pipeline.add(sl.audio.SpeechToText(), audio=rated.out.series)
pipeline.output(transcript=asr.out.transcript)
assert not sl.validate(pipeline)
files = sorted(Path("recordings").glob("*.wav"))
results = sl.run(pipeline, sl.Dataset.from_records([{"id": p.stem, "inputs": {"audio": str(p)}} for p in files]))
```

`sl.validate(pipeline)` checks the graph, port types included, without running anything.
