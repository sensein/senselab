# Pipelines

A pipeline is a ready-made workflow for a research need: it chains tasks so that the output of one step is the
input of the next, and runs over every recording in a dataset. Each step is cached on its own, so changing a late
step never reruns the early ones.

<!-- generated: pipelines -->

## Building your own

`sl.Pipeline` chains any tasks. This one resamples each recording to 16 kHz and transcribes it:

```python
import senselab as sl

pipeline = sl.Pipeline("transcribe_at_16k")
audio = pipeline.input("audio", "Audio")
rated = pipeline.add(sl.signal.Resample(target_rate=16000), series=audio)
asr = pipeline.add(sl.audio.SpeechToText(), audio=rated.out.series)
pipeline.output(transcript=asr.out.transcript)
assert not sl.validate(pipeline)
results = sl.run(pipeline, sl.Dataset.layout("path/to/recordings"))
```

`sl.validate(pipeline)` checks the graph, port types included, without running anything.
