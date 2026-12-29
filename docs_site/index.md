# senselab

senselab extracts information from recordings of people: who spoke and when, what they said, how their voice
sounds, how their speech is produced, how good the recording is, and what in it could identify them. You run a
measure on one recording or a whole study's worth, and senselab records exactly which model and settings produced
every number.

senselab 2.x is in development and has no release yet. Start with [Install](install.html) and the
[Quick start](quickstart.html), or pick the question you are asking below.

## What do you want to know about a recording?

Each question lists the tasks and pipelines that answer it. Every task page starts with what you get (what the
output measures, its units and time resolution), what it is used for in research and its limits, then how to
choose a backend; the programming details come last.

<!-- generated: questions -->

## Why senselab

- **Every number is traceable.** Each result records the input's content, the task, its settings and the exact
  model commit that produced it, so an analysis can be rerun and checked years later.
- **Results are cached by content.** Rerun an analysis and senselab reads stored results instead of recomputing
  them; renaming or moving a file does not change its identity.
- **Missing values are explicit.** A measure that cannot be computed, for example pitch in a recording with no
  voice, is marked absent with its cause, not silently dropped or set to zero.
- **Licenses are visible.** Each page says which models and tools allow commercial use. A run refuses those with
  non-commercial or unclear terms until you allow them.
- **Any dataset.** senselab reads a list of files, a table, Hugging Face rows or a BIDS-like folder tree; nothing in
  it is tied to one study.

## More

- [Concepts](concepts.html): runs, caching, timelines, absent values and licenses, in plain language.
- [Pipelines](pipelines.html): ready-made workflows for common research needs.
- [All tasks](tasks.html), by modality and by API name.
- [Runs on](runs_on.html): which recordings each tool ran on, and which it refused.
- [Comparisons](comparisons.html): how the tools for a task did on the same public data.
- [What senselab sends and downloads](network.html): no usage reports; packages and models when they are needed.
- [Asking for help without sending your data](sharing_errors.html): what to send when a step fails, and what never.
- [Coming from senselab 1.x](from_1x.html): where each 1.x audio task is in 2.x.
- [API reference](api/senselab.html) and [Developer reference](dev/index.html).

## For agents and scripts

The same content is published for machines. [`llms.txt`](llms.txt) indexes the pages by question,
[`llms-full.txt`](llms-full.txt) holds them all in one file, and [`tasks.json`](tasks.json) lists every question,
task and pipeline with what each output measures, its units and time resolution, the backends with their licenses
and hardware, and an example call. In Python, `sl.tasks()` and `sl.describe("<task>")` return the call schemas.
