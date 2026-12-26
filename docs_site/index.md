# senselab

senselab is a Python library for analysing behavioural recordings: speech and voice, video and text. You call a
task, such as transcription, speaker diarization or voice features, on one recording or on a whole dataset, and
senselab runs the model, caches the result and records how it was made.

senselab 2.x is in development and has no release yet. These pages describe the `2.x` branch.

## Why use it

- **One call per measure.** `sl.audio.speech_to_text("interview.wav")` transcribes a file. The same task runs over
  a dataset with `.map`, or as one step of a pipeline, with no change to the call.
- **Results are cached by content.** A result is stored under the identity of its inputs, the task, its params and
  the model's commit. Run the same analysis again and senselab reads the stored result instead of recomputing it,
  even on another machine that shares the store.
- **Models are pinned.** Every model is loaded at a fixed commit, so a result names exactly the weights that made it.
- **Backends run in their own environments.** A backend that needs, say, NeMo or TensorFlow runs in an isolated
  environment built from a committed lock, so its dependencies never clash with yours or with another backend's.
- **Licences are visible.** Every model and backend environment carries a licence record. The task pages show which
  are for non-commercial use only, and a run can refuse the licences you cannot accept.
- **Missing values are explicit.** A measure that cannot be computed is an `Absent` value with a cause, not a silent
  `NaN` or a dropped row.
- **Any dataset.** senselab reads a folder of files, a table or Hugging Face rows; nothing in it is tied to one
  dataset.

## Where to go next

- [Install](install.html): the packages, the platforms and GPUs, and first-run notes.
- [Quick start](quickstart.html): a short script you can run now.
- [Concepts](concepts.html): runs, caching, clocks, absent values and licences, in plain language.
- [Tasks](tasks.html): every task by modality, each with its inputs, outputs, params, backends and an example.
- [Pipelines](pipelines.html): packaged chains of tasks.
- [API reference](api/senselab.html): the public `senselab` package.
- [Developer reference](dev/index.html): the internals, for contributors.

## For agents and scripts

The same content is published for machines. [`llms.txt`](llms.txt) indexes the pages as markdown,
[`llms-full.txt`](llms-full.txt) holds them all in one file, and [`tasks.json`](tasks.json) lists every task with
its ports, params, defaults, backends, licences and an example call. In Python, `sl.tasks()` and
`sl.describe("<task>")` return the same information from the installed package.
