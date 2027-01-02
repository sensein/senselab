# senselab

senselab extracts information from sound and video of people: who spoke and when, what they said, and how their voice
sounds; how their face and body move, and what happens around them; how good the recording is, and what in it could
identify them. You run a measure on one recording or a whole study's worth, and senselab records exactly which model
and settings produced every number.

<div class="start" markdown="1">

- [Install](install.html)
- [Quick start](quickstart.html)
- [All tasks](tasks.html)
- [Comparisons](comparisons.html)

</div>

## A first result

Install a test build into a new folder (you need [uv](https://docs.astral.sh/uv/); [Install](install.html) has the
other ways):

```bash
uv venv --python 3.13
uv pip install "senselab[torch]>=2.0.0.dev0"
```

Then print what is said in a public recording. The first run downloads the recording and the model:

<!-- generated: first_example -->

For a file of your own, give its path. This model takes one channel at 16 kHz; the
[quick start](quickstart.html#the-same-pattern-for-every-task) shows how to bring other recordings to that form.

## What do you want to know about a recording?

Pick a question. Its page lists the tasks that answer it, with an example. A task page then says what you get and in
which units, where the task fails, and which models you can choose, with their licenses.

<!-- generated: question_cards -->

## How well does it work?

- [Comparisons](comparisons.html): how the tools for a task did on the same public data.
- [Runs on](runs_on.html): which recordings each tool ran on, and which it refused.
- [Pipelines](pipelines.html): ready-made workflows for common research needs, with their limits.

## Why senselab

- **Every number is traceable.** Each result records the input's content, the task, its settings and the exact
  model commit that produced it, so an analysis can be rerun and checked years later.
- **Results are cached by content.** Rerun an analysis and senselab reads stored results instead of recomputing
  them; renaming or moving a file does not change its identity.
- **Missing values are explicit.** A measure that cannot be computed, for example pitch in a recording with no
  voice, is marked absent with its cause, not silently dropped or set to zero.
- **Licenses are visible.** Each page says which models and tools allow commercial use, and what is known of the data
  a model was trained on. A run refuses models and tools with non-commercial or unclear terms until you allow them.
- **Any dataset.** senselab reads a list of files, a table, Hugging Face rows or a BIDS-like folder tree; nothing in
  it is tied to one study.

## More

- [Concepts](concepts.html): runs, caching, timelines, absent values and licenses, in plain language.
- [What senselab sends and downloads](network.html): no usage reports; packages and models when they are needed.
- [Asking for help without sending your data](sharing_errors.html): what to send when a step fails, and what never.
- [Coming from senselab 1.x](from_1x.html): where each 1.x audio task is in 2.x.
- [API reference](api/senselab.html) and [Developer reference](dev/index.html).

## For agents and scripts

The same content is published for machines. [`llms.txt`](llms.txt) indexes the pages by question,
[`llms-full.txt`](llms-full.txt) holds them all in one file, and [`tasks.json`](tasks.json) lists every question,
task and pipeline with what each output measures, its units and time resolution, the backends with their licenses
and hardware, and an example call. In Python, `sl.tasks()` and `sl.describe("<task>")` return the call schemas.
