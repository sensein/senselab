# Pipelines

A pipeline is a ready-made workflow for a research need: it chains tasks so that the output of one step is the
input of the next, and runs over every recording in a dataset. Each step is cached on its own, so changing a late
step never reruns the early ones.

<!-- generated: pipelines -->

<a id="settings"></a>

## Changing a pipeline's settings

A run config holds them under the pipeline's name:

```python
import senselab as sl
from senselab.pipelines import speech_pii

mask = {"pad_s": 0.5, "expand_to_neighbors": False}
sl.use(config=sl.RunConfig(settings={"pipelines": {"speech_pii": mask}}))
results = sl.run(speech_pii.build(), sl.Dataset.files("videos", kind="video"))
```

`build` reads the settings, so call it after `sl.use`, or give it the run config: `speech_pii.build(config)`. A setting
the pipeline does not have is refused, and so is a run whose run config gives a pipeline in it other settings than it
was built with. A run config without settings of the pipeline leaves it as it was built. The lineage of a result has the
values that were used.

## Building your own

`sl.Pipeline` chains any tasks. This one mixes each recording to mono,
resamples it to 16 kHz and transcribes it. It is written for one recording, and `sl.run` over a dataset runs it once for
each:

```python
import senselab as sl

pipeline = sl.Pipeline("transcribe_at_16k")
audio = pipeline.input("audio", "Audio")
mono = pipeline.add(sl.signal.Channels(op="mean"), series=audio)
rated = pipeline.add(sl.signal.Resample(target_rate=16000), series=mono.out.channels)
asr = pipeline.add(sl.audio.SpeechToText(), audio=rated.out.series)
pipeline.output(transcript=asr.out.transcript)
assert not sl.validate(pipeline)
results = sl.run(pipeline, sl.Dataset.files("recordings"))
```

`sl.validate(pipeline)` checks the graph, port types included, without running anything.

A pipeline with more than one input says which of them come from the records: declare those as lists and wrap them,
`pipeline.map(pipeline.input("audio", "list[Audio]"))`. Every other input is one value for all records, given as
`sl.run(pipeline, recordings, inputs={"name": value})`.
