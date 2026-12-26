# Concepts

The ideas behind every senselab call, in plain language. The [API reference](api/senselab.html) has the exact
signatures.

## Tasks, backends and models

A **task** names what is computed, such as `audio.speech_to_text`: its typed inputs, its outputs and its params.
A **backend** is a piece of code that computes it, such as `transformers` or `crisperwhisper`, and runs in an
environment. A **model** is an entry in senselab's catalogue: a Hugging Face id, the commit its weights are loaded
at, the backends that can load it and its licence. A task with a model has a default one; pass `model=` to choose
another.

Each task is available three ways:

- a function, `sl.audio.speech_to_text(path)`, which runs it once;
- a class, `sl.audio.SpeechToText(language="en")`, which holds the configuration and can be called, mapped over a
  dataset with `.map(dataset)` or added to a pipeline;
- a JSON call, `{"task": "audio.speech_to_text", "inputs": {...}, "params": {...}}`, for agents and scripts.
  `sl.describe(task)` returns its full JSON Schema.

## Runs

`sl.plan(task, dataset)` turns a task or a pipeline and a dataset into a **plan**: every job, with its model commit
and params fixed. The plan's hash is the run's id, and it does not depend on where the plan runs. `plan.explain()`
shows where each job would run on this machine, and `plan.run()` starts it. `sl.run(task, dataset)` plans, runs
and waits in one call, and returns a `ResultSet` with one row per record.

A run keeps its state in `2x/runs/<plan hash>/` under the [cache root](install.html#what-else-is-installed-and-when),
and its results in the result store beside it. If it stops, for example
when a job fails or the machine restarts, `sl.resume(plan_hash)` continues it: finished jobs are read from the
store and only the rest run.

**Execution profiles** say where jobs run. The packaged `laptop` profile starts workers on this machine; the `slurm`
profile submits them as Slurm jobs. `sl.use(execution="slurm")` sets the profile for the code that follows. Results
do not depend on the profile, so a plan has the same hash under both.

## Caching

Every value has an **identity** derived from its content: a recording's comes from its samples and sampling rate,
not from its file name or path. A result is stored under the identity of its inputs, the task and its version, the
params and the model's commit. When the same job comes again, senselab reads the stored result instead of
running the model.

A stored result made on another machine or with another backend version is reused when the two are known to give
the same output. That is the default `equivalent` policy; `exact` reuses only results from an identical setup.

When senselab changes what a task computes, it bumps the task's version, and its old results are no longer
reused: the next run recomputes them once.

## Timelines and clocks

Times are whole nanoseconds, so they are exact and never drift through rounding. Every recording carries a
**clock**: by default its own identity, with zero at its first sample. A transcript's words, diarization turns and
classification windows are all times on the clock of the audio they came from.

Tasks that combine two inputs check that they share a clock. `audio.align`, for example, refuses a transcript that
was made from different audio. `multimodal.demux` gives a video's soundtrack the video's clock, so times found in
the audio are times in the video.

## Absent values

Sometimes a value cannot be computed: a recording has no speech to transcribe, or a GPU is not available.
senselab returns an **`Absent`** value instead of failing the whole run or inventing a number. Each `Absent` says
why, and whether the cause is in the **content** (the recording cannot have the value; this is a result, stored
and reused) or in the **environment** (the run could not compute it now; it is never reused, so the next run tries
again).

By default a task given an `Absent` input gives `Absent` outputs without running. Some tasks declare another mode
for a port: accept the `Absent` as a value, drop the absent elements of a list, or put a fill value in its place.

## Licences

Every model and every backend environment carries a licence record: its SPDX expression, whether it allows
commercial use, its copyleft strength and whether the model is gated. The task pages show these per backend and
per model; `sl.models(task)` and `sl.describe(task)` return them.

Some are for non-commercial use only, such as the openSMILE backend of `audio.voice_features` and the MMS
alignment model. A run's **licence policy** refuses licences you cannot accept, at plan time, before anything runs:

```python
import senselab as sl
from senselab_core.runtime.call import RunConfig
from senselab_core.runtime.licenses import LicensePolicy

commercial = RunConfig(licenses=LicensePolicy(refuse=frozenset({"LicenseRef-audEERING-Research", "CC-BY-NC-4.0"})))
plan = sl.plan(sl.audio.VoiceFeatures(), dataset, config=commercial)
```

With no policy, every licence is allowed and recorded with the run's provenance.

## Datasets

senselab reads data as you hold it. `sl.Dataset.layout(path)` reads a folder tree of recordings (BIDS-like names
give each file its subject, session and task); `from_records`, `from_mapping`, `from_frame` and `from_hf` read
records, a mapping, a pandas frame or Hugging Face rows. senselab knows nothing about any particular dataset.
