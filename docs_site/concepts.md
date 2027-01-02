# Concepts

The ideas behind every senselab call, in plain language. The [API reference](api/senselab.html) has the exact
signatures.

## Tasks, backends and models

A **task** names what is computed, such as `audio.speech_to_text`: its typed inputs, its outputs and its params.
A **backend** is a piece of code that computes it, such as `transformers` or `crisperwhisper`, and runs in an
environment. A **model** is an entry in senselab's catalog: a Hugging Face id, the commit its weights are loaded
at, the backends that can load it and its license. Most tasks with a model name a default one and `model=` chooses
another; `audio.align` has none, so name one.

Each task is available three ways:

- a function, `sl.audio.speech_to_text(path)`, which runs it once;
- a class, `sl.audio.SpeechToText(language="en")`, which holds the configuration and can be called, mapped over a
  dataset with `.map(dataset)` or added to a pipeline;
- a JSON call, `{"task": "audio.speech_to_text", "inputs": {...}, "params": {...}}`, for agents and scripts.
  `sl.describe(task)` returns its full JSON Schema.

`help(sl.audio.speech_to_text)` says what a task does, what it takes and gives, and where it fails. `sl.describe` says
the same, with the units of each output and every setting of the task and its backends.

## Choosing a backend

The model picks the backend: `model=` takes a name of the tool's `models`, or an id and commit as the tool's page
writes them, and runs on a backend that serves it. Where several serve one model, the first listed runs, unless the execution profile's
`stack_preferences` name another by its stack, or by its own name:

```python
import senselab as sl
from senselab_core.runtime.profiles import ExecutionProfile

execution = ExecutionProfile.load("laptop", {"stack_preferences": {"text.pii_spans": ["transformers"]}})
with sl.use(execution=execution):
    spans = sl.text.pii_spans("Call Jordan at 617-555-0142.").outputs["spans"]
```

## Default models

A default model is chosen because most people can use it, not for best performance. Most people can use a model when its
terms are clear and allow general use, it needs no sign-up, and it does not require an NVIDIA GPU. Without one, some are
slow. Some defaults are exceptions today, and the page of the tool says so.

To choose another model:

- **What it finds**: the [comparisons](comparisons.html) have tools side by side on the same public data. For your own
  recordings, use [`senselab.evaluation.compare`](api/senselab/reference/evaluation.html).
- **Its terms**: the [model reference](api/senselab/reference/models.html#default-models) lists each default with its reason,
  each model with its license, and what is [refused until you accept the terms](#licenses).
- **What it runs on**: the tool's page has the devices and the GPU memory, and [Runs on](runs_on.html) the recordings it
  was tried on.

Then pass it as `model=`: `sl.video.body_pose.models` prints the models of a tool, and
`sl.video.body_pose.models.RTMW` is one of them. `sl.describe(task)["default_model_why"]` says why a tool has the default it has.

## Runs

`sl.plan(task, dataset)` turns a task or a pipeline and a dataset into a **plan**: every job, with its model commit
and params fixed. The plan's hash is the run's id, and it does not depend on where the plan runs. `plan.explain()`
shows where each job would run on this machine, and `plan.run()` starts it. `sl.run(task, dataset)` plans, runs
and waits in one call, and returns a `ResultSet` with one row per record.

A filter or a shard can leave a dataset without records. A run over it is no error and ends at once: `plan.explain()` has the
line `records: none`, and the printed results say `0 records`. A source without records, such as an empty table, is
refused when you make the dataset.

A `ResultSet` reads each output from the store when you ask for it. It keeps the last one and up to 64 MB of earlier
ones, so a loop over long recordings does not fill the memory. What was let go is
read again, so the store must still be there. To hold an output longer, keep it in a variable.

A run keeps its state in `2x/runs/<plan hash>/` under the [cache root](install.html#what-else-is-installed-and-when),
and its results in the result store beside it. If it stops, for example
when a job fails or the machine restarts, `sl.resume(plan_hash)` continues it: finished jobs are read from the
store and only the rest run.

`results.lineage(output, record)` says what one result was made from, back to the files. It reads the provenance of that
record's own steps, so it is as fast in a large run: about 0.1 s in a run of 10,000 recordings. For a result made from
all recordings it reads all of them, about 20 s for 1,000. `senselab status <plan hash> --check-provenance` checks the
whole run, about 7 minutes for 10,000 recordings with two steps each. (Measured on one laptop.)

In a notebook, `result.lineage()` goes back through the calls whose outputs you handed on:

```python
import senselab as sl

slower = sl.signal.resample("a.wav", target_rate=8000)
quiet = sl.signal.filter(slower.outputs["series"], kind="lowpass", cutoff_hz=(1000.0,))
print(quiet.lineage())  # the filter, then the resampling, then the values given to that call
```

It names an earlier result only when you hand on the very object that a call gave, unchanged, and both calls use one
store. For a copy, a part, a changed value, a list, plain text, a number, or a value from `sl.run` or a file, it says "no
earlier result is known for it". It says so too of a value given to, or by, a pipeline written as a function, which is a
draft. The stored result is the same either way.

Another process can resume a run only if its inputs can be read again. Files can. A value held in memory, such as an
earlier run's output, cannot, so give it as JSON: `results.json_forms("turns")` gives an output of a run so, and `json_form(value)`, from
`senselab_core.kernel.wire`, any value. It reads back as the same value and finds the same stored results. Each array is written with
its number type. A list of numbers typed by hand is accepted too, but is read as 64-bit numbers, which is another value
than the 32-bit one most models give. JSON takes about seven times the bytes of the array in the run's directory. Above
about a million numbers (seconds to write and read, and tens of megabytes per copy), give a recording or a video as its
file, and other values by putting the task that makes them in the same pipeline.

**Execution profiles** say where jobs run. The packaged `laptop` profile starts workers on this machine; the `slurm`
profile submits them as Slurm jobs. `sl.use(execution="slurm")` sets the profile for the code that follows. Results
do not depend on the profile, so a plan has the same hash under both.

## Where your data is written

`sl.use(store=Path("/secure/study"))` chooses the folder for what senselab writes about your data. It holds for `sl.run`,
`sl.resume`, `.map` and single calls, and a plan keeps the folder it was made with, also for `plan.run()` and
`plan.explain()`. Without it, the same files are in the cache root, the results under
`2x/results-<number>/`. A new version of senselab that identifies results in another way starts such a folder of its
own, and says once which old one you can remove if no version uses it. A folder you chose is refused by it, and stays as
it is.

| In the chosen folder | What it holds of your data |
|---|---|
| The results (all but `2x/`) | The outputs of each job, such as the words of a transcript or a new recording |
| `2x/runs/<plan hash>/` | The names of the records, the paths of input files, and copies of the inputs given as values, such as a text; its `private` folder can be opened by your account only |
| `2x/pools/` | The queue and the logs of the workers; messages of errors can quote an input |

The cache root still holds what says nothing about the content of your data: models, environments, measured times and
the hashes of video clips.

**Temporary files.** While a worker runs, it hands arrays and copies of recordings over in the system's temporary folder,
and deletes them after. A worker that is killed can leave some there. For data that must stay on one disk, also set
`TMPDIR` to a folder on it before you start Python.

**To remove a run**, delete `2x/runs/<plan hash>/`; it can then not be resumed. Its results stay, as other runs may use
them. To remove everything, delete the chosen folder. End the Python processes that used it first: their workers wait in
it for more work. A later call in such a process makes the folder anew.

A plan made outside `sl.use(store=...)` writes to the cache root, also when it is run inside; a warning then names both
folders. Make the plan inside, or give `plan.run(store=...)`.

`sl.resume(plan_hash)` looks for the run in the folder chosen when you call it. Runs made with `store=` before this
version have their run folder, with their inputs, in the cache root. `resume` finds them only when no store is chosen,
and goes on with the store they were made with, while the inputs stay in the cache root. To have all in the chosen
folder, run the plan again there; finished jobs are read from it. The command line finds a run by its hash in the cache
root only: give it the run's folder for a run in a chosen store.

## Caching

Every value has an **identity** derived from its content: a recording's comes from its samples and sampling rate,
not from its file name or path. A result is stored under the identity of its inputs, the task and its version, the
params and the model's commit. When the same job comes again, senselab reads the stored result instead of
running the model.

The store holds sound as FLAC files, which take less room than arrays of decimals. A result has a folder of its own
under `results@1` in the store; each sound in it is one file whose name ends in `.bin`. It is a whole FLAC file, so a
copy named `.flac` opens in any player. Its loudness can differ from that of the sound by a power of two, which
`entry.json` beside it states as `exponent`; `sl.write_audio` writes a file at the right loudness. Read stored sound
through a run or a call, not from these files. Sound of more than 8 channels, or at a rate that is no whole number, is
held as an array (`.npy`).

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

Sometimes a value cannot be computed: a recording has no speech to transcribe, a file is no video, or a GPU is not
available.
senselab returns an **`Absent`** value instead of failing the whole run or inventing a number. Each `Absent` says
why, and whether the cause is in the **content** (the recording cannot have the value; this is a result, stored
and reused) or in the **environment** (the run could not compute it now; it is never reused, so the next run tries
again).

By default a task given an `Absent` input gives `Absent` outputs without running. Some tasks declare another mode
for a port: accept the `Absent` as a value, drop the absent elements of a list, or put a fill value in its place.

## Inputs that may be left out

Some tasks have an input that may be left out, such as the `spans` of `metrics.asr_agreement`. The description of the
input says so, and what the task then does. Leave it out of the call or the step, or give `None`. In a dataset, the
records without it are run without it: the plan says for how many records the input is given and names some of the
others, so that a misspelled name is seen before anything runs. The result names it in `not_given`.

A pipeline says so of its own input by typing it `T | None`, or in the builder by `p.input(name, type, optional=True)`.
The function of a pipeline is written once for all records, so its steps may not depend on whether an input is given:
it gives the input to a step that can do without it. Where the steps would differ, write two pipelines. To check this,
the function is run again with None for the inputs that may be left out.

This is not an `Absent`: a step that could not compute a value gives an `Absent`, and the next task never takes that for
an input left out.

## Licenses

Every model and every backend environment carries a license record: its SPDX expression, whether it allows
commercial use, its copyleft strength and whether the model is gated. A backend's code and its models have separate
records, and the task pages show both; `sl.models(task)` and `sl.describe(task)` return them.

Some backends load a second model beside the one you choose: a tokenizer, a face detector, an aligner. `sl.describe`
lists these **companions** with the params that need them, a plan lists the ones it will run with their licenses, and a
result records the ones it ran. A license policy treats them as it does the main model.

senselab ships all of them, and a run refuses some until you allow them. The rule is about the terms of the weights or
the tool:

- **It runs** when a license is stated that allows commercial use.
- **It is refused as `"non-commercial"`** when the license forbids commercial use. This holds for a tool too, such as
  openSMILE.
- **It is refused as `"unknown"`** when there is no license, when statements contradict each other, or when the terms
  cannot be found. A model of your own that senselab has no record of is unknown too.

The **training data** of a model never refuses it. What is known of it stands beside the license in the list of a tool's
models, on the pages, in `sl.describe`, and in the record of a run, in one of four words:

- `open`: every data set named may be used for any purpose, by its stated terms or by a license that the authors of the
  model state they hold.
- `restricted`: at least one data set does not allow that, such as one for research only. Its terms and their address
  follow.
- `partly known`: some data is named, or named without terms. What is missing follows.
- `unknown`: nobody names the data. This holds for a model that senselab has no record of, too.

Whether terms of training data bind a model trained on it is not settled; senselab shows them and leaves it to you. A
plan names once, in one line, the models whose training data is not `open`, and runs.

The models and tools refused today, with the reason and the line that allows each, are listed in the
[model reference](api/senselab/reference/models.html#refused-by-default). This shows you the terms; whether your use meets
them is for you to decide.

`sl.plan` warns of what will be refused, and `plan.explain()` lists it. Running the plan stops before any environment is
built, model fetched or job started. The message gives the license, where the terms are, what else is allowed for the
task, and the line to copy:

```python
import senselab as sl

config = sl.RunConfig(licenses=sl.LicensePolicy(accept={"pyannote/brouhaha"}))
with sl.use(config=config):
    frames = sl.audio.scene_quality("rec.wav").outputs["frames"]
```

`accept` takes the id of a model, the name of a backend whose tool is refused, `"non-commercial"`, `"unknown"` or
`"all"`. `sl.use(config=config)` without `with` allows it for all the code that follows; `config=config` given to
`sl.run` or `sl.plan` allows it for that run. Each result records what was allowed for it, and by which of these. A
stored result made with a refused model is served only when the model is allowed now. It keeps the record of what was
allowed when it was made; the provenance of the run that is served it holds what that run allowed too.

A run config is one setting. If you already use one, for example with `verify` or an identity policy, put `accept` into
its `LicensePolicy` instead of setting a new config; the refusal then prints only that part.

`LicensePolicy` also has `allow` and `refuse`, sets of license ids such as `"GPL-3.0-or-later"`. They apply to every
model and environment, whatever `accept` holds.

## Datasets

senselab reads data as you hold it. `sl.Dataset.files` takes the sound or video files of a folder, a pattern or a list
([Quick start](quickstart.html#many-recordings)). `from_records`, `from_mapping`, `from_frame` and `from_hf` read
records, a mapping, a pandas frame or Hugging Face rows.
`sl.Dataset.layout(Path(...))` reads a tree laid out like BIDS, where the folders and file names give each file its
subject, session and task. senselab knows nothing about any
particular dataset.
