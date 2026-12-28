# Pipelines as functions: the proposed public API

Proposal for #1124 and #1117. A tool and a pipeline are both `y = f(x)`. **[T]** marks what the trial ran; the rest is
design. The trial's names are in `runtime/execution/native.py`.

## Write one

```python
@sl.pipeline
def voice_activity(audio: Audio, *, model: str | None = None):
    """Where a recording holds a voice."""
    mono  = sl.signal.Channels(op="mean")(series=audio)
    rate  = sl.signal.Resample(target_rate=16000)(series=mono.channels)
    turns = sl.audio.Diarize(model)(audio=rate.series)
    voice = sl.signal.Spans(op="union", label="voice")(spans=[turns.turns])
    return {"voice": voice.spans}
```

Positional parameters are inputs, and their annotations are checked. Keyword-only parameters are settings with defaults.
Inside the function a tool's call adds a step; the same line on a file runs the tool **[T]**. A connection of the wrong
type fails on the line that makes it **[T]**.

```python
heard = sl.audio.Diarize()(audio=each(cut.clips))                   # once for each item of a list [T]
all_  = sl.signal.Place()(elements=gather(heard.turns), spans=s)    # the items as one list again [T]
table = Join()(values=group(one.value, by="participant"))           # over the records that share an entity [T]
out   = route(gate.ok, then=clean, otherwise=keep, audio=audio)     # one of two branches [T]
```

A pipeline of one step can also be run with `each`. One of several steps cannot yet be gathered over a dataset, today or
in the trial; it needs a change in pydra (`pipeline-plan.md`, step 1).

## Call it, set it, and use it in another one

```python
result = sl.pipelines.voice_activity("talk.wav")          # one file, as a tool is called
result.voice                                              # each output by its name, opened
find = sl.pipelines.VoiceActivity(model="org/model")      # set once, used many times
find("talk.wav")

@sl.pipeline
def spoken(audio: Audio):
    where = sl.pipelines.voice_activity(audio)            # its steps become steps of this one, to any depth [T]
    return sl.signal.Crop()(series=audio, spans=where.voice).clips
```

The result is the `Result` a tool returns. With one output, `return x` names it `value`; with several, `return {...}`
names each. An output that does not apply is `Absent`, with its reason **[T]**.

## Run it over a dataset

```python
data = sl.Dataset.files("recordings/")
results = find.map(data)                 # as a tool's .map; the same as sl.run(find, data)
for record, output in results: ...       # an output, an absence, or a failure for each record [T]
planned = sl.plan(find, data)            # what will run, on which model and backend, before it runs
```

A recording that fails does not stop the others, and its message is the one a call gives **[T]**. Results made by a call,
inside another pipeline, or over a dataset are reused by each other **[T]**.

## List, describe, and see the rules

```python
sl.tasks()                               # tools and pipelines; each has `kind`: "tool" or "pipeline"
sl.describe("pipelines.speech_pii")      # inputs, outputs, settings, steps, and `rules`
```

A rule is a setting with a default and one sentence. The sentence comes from the parameter:

```python
def speech_pii(video: Video, *,
    margin: Annotated[Margin, "Mask from the word before to the word after"] = Margin.words(1),
    fill: Annotated[str, "What replaces a masked word"] = "silence"): ...
```

`describe`, the documentation page, and `plan.json` list the same rules, with the value in use. A rule is changed as any
setting: `SpeechPii(fill="bleep")`.

## Save and resume

```python
planned = sl.plan(find, data)
planned.run()                            # its run folder, named by the plan's hash, holds plan.json and the events
sl.resume(planned.hash)                  # in a new process, by the same hash: finished steps are not run again
```

`plan.json` holds the pipeline's name (`module:function`), its settings, the model revision each step used, the records,
and the graph as constructed. The trial did this with the pins alone in a new process, by planning again and not through
`sl.resume`; finished steps were reused **[T]**. `resume` constructs the function again with those revisions and compares the steps with the
recorded ones. When the function has changed, it names the steps that differ and stops; `sl.resume(..., changed="run")`
runs only what differs. A pipeline from a notebook has no importable name, so `resume` takes it:
`sl.resume(hash, pipeline=f)`.

## Version

A user maintains none. A tool keeps its version. A pipeline's version is the digest of its constructed steps: tool,
version, model revision, settings, and connections. So changing a setting or an inner tool changes it, and rewriting the
function to the same steps does not. It is recorded and shown, but is not part of any step's checksum: only the steps a
change touches run again.

## Errors

| When | Error |
|---|---|
| wrong setting, or unknown name | `ApiError` at `VoiceActivity(...)`, as for a tool |
| wrong connection | `ApiError` at the line: ``input 'audio' of 'audio.diarize' takes Audio, not list[Audio]; use each(...)`` |
| Python that needs a value (`if turns.turns:`) | `ApiError`: "a step's output has no value while a pipeline is written; use route(...)" |
| a step fails on a file | the tool's error, with the step's name before it |

## Every public name

| Today | Proposed | |
|---|---|---|
| `sl.Pipeline(name)`, `.input`, `.add`, `.output`, `.map`, `.route`, `.loop`, `.graph()` | `@sl.pipeline` on a function | goes / new |
| `sl.Pipeline.from_graph`, a graph document given to `sl.run` or `sl.plan` | none; the graph is a record that is written, not read as a program | goes |
| | `sl.each`, `sl.gather`, `sl.group`, `sl.route`, `sl.loop` | new |
| a tool called on a value | also on a step's output, inside a pipeline | wider |
| `sl.pipelines.<name>.build(config)` | `sl.pipelines.<name>(...)`, `sl.pipelines.<Name>(settings)` | replaced |
| `pipelines.<name>` in the run config, `run_config_section` | the pipeline's settings | goes |
| `sl.packaged_pipelines()` | `sl.tasks(kind="pipeline")` | goes |
| `sl.tasks()`, `sl.describe()` | tools and pipelines, `kind`, `rules` | wider |
| `sl.validate(graph)` | checked while written; `sl.plan` checks the rest | goes |
| `sl.run`, `sl.plan`, `sl.Dataset`, `sl.use`, `sl.fetch`, `sl.models` | the same; take a pipeline or a tool | kept |
| `sl.resume` | the same, with `pipeline=` and `changed=` | wider |
| `.map(data)` on a tool | on a pipeline too | wider |
| `plan.json` | adds pipeline name, settings, rules, and pins; the graph becomes a record | format changes |
| run folders, results, stored entries | | kept |

## Choices for the owner

1. **Adding a step.** (a) `tool(audio=x)`, the same as on a file, or (b) `sl.add(tool, audio=x)`, which marks steps.
   Recommended: (a). It gives the same checksums as (b) **[T]**.
2. **Naming a step.** (a) the tool's name, numbered when repeated, or (b) also `tool.named("mono")(...)`. Recommended:
   both; names appear in tables and messages, never in checksums **[T]**.
3. **Listing.** (a) `sl.tasks()` lists both, or (b) a new `sl.tools()`. Recommended: (a) for the first release.
4. **`sl.run(p, data)` and `p.map(data)`.** Two ways for one thing. Recommended: keep `.map` as the way that is shown, and
   `sl.run` for a saved plan and for settings of the run.
5. **Reading a graph document.** Recommended: remove. If a program must submit pipelines as data, keep `from_graph` and
   about 400 lines of checks.
