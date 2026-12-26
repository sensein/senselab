# Pipelines

A pipeline chains tasks: the output of one node is the input of the next. You build one with `sl.Pipeline`, or
take a packaged one from `senselab.pipelines`, and run it like a task with `sl.run(pipeline, dataset)` or
`sl.plan(pipeline, dataset)`. Each node is cached on its own, so changing a late step never reruns the early ones.

```python
import senselab as sl

pipeline = sl.Pipeline("transcribe_at_16k")
audio = pipeline.input("audio", "Audio")
rated = pipeline.add(sl.signal.Resample(target_rate=16000), series=audio)
asr = pipeline.add(sl.audio.SpeechToText(), audio=rated.out.series)
pipeline.output(transcript=asr.out.transcript)
assert not sl.validate(pipeline)
```

`sl.validate(pipeline)` checks the graph, port types included, without running anything.

The packaged pipelines below are generated from their modules.

<!-- generated: pipelines -->
