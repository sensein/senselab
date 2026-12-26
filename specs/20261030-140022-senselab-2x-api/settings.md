# Named settings for a use case

State: designed, not built. Covers #920 (change one backend setting) and #925 (named settings). Evidence: `threshold-audit.md`.

## 1. In short
- A `settings` section in the run config gives values per task, in the words of a call: `params` and `backend_params`.
- `sl.use(config="file.yaml")` turns it on. The planner fills the values into every step, so calls, `.map` and pipelines share one path.
- Values enter the key as ordinary params. The name and the origin of each value are recorded with the run, outside every key.
- Stored keys do not change, and nothing changes for a user who has no settings.
- Settings reach params only. A value that is not a param must first become one (section 12).

## 2. The file
A section of the run config, format `run-config@2.4`; 2.3 files still load. A whole file:

```yaml
format: run-config@2.4
settings:
  name: home-young-children
  note: Starting point for our own recordings. Not validated for any group of people.
  tasks:
    audio.diarize:
      backend_params:
        pyannote: {exclusive: false}          # keep overlapped speech
    audio.speech_to_text:
      params: {language: en}
      backend_params:
        transformers: {max_new_tokens: 256}
        crisperwhisper: {confidence: false}
    audio.voice_features:
      backend_params:
        praat: {maximum_formant_hz: 8000, search_ceiling_hz: 1000}
pipelines:                                    # optional
  speech_pii: {pad_s: 0.1, fill: silence}
```

- `name` is required (`[a-z0-9-]+`); `note` is optional.
- `extends:` builds on another file. A file that extends another and gives `settings` states its own `name`.
- One file may hold `settings`, `pipelines` and the other run config sections. `RunConfigFile` accepts both new sections; pipelines keep checking their own.
- A settings file does not choose a model. The model stays in the call or the pipeline's section.
- In core, `settings` means this section only. `RunConfig.settings` and the `run.<path>` slices, which no task declares, are deleted.

**Rejected**
- A separate file kind: one more thing to share, load and version.
- The dataset profile: it holds what was fitted on one dataset, not a choice for a use case.
- Profile slices: each task would declare them, and they enter the key as a digest, not as params.
- Backend names directly under the task: they could collide with param names.
- Settings per pipeline: single calls could not use them.

## 3. Turning it on

| For | Write |
|---|---|
| one call | `with sl.use(config="home.yaml"): sl.audio.diarize(x)` |
| a session | `sl.use(config="home.yaml")` |
| a pipeline | either of these, or `sl.run(pipeline, dataset, config="home.yaml")` |
| `sl.evaluation.compare` | the session's file applies to every tool and to metrics that are tasks; one file per tool is part of #912 |

- `config` takes a path, a mapping or a `RunConfig`.
- **A path or mapping replaces only the sections it states**, in the file or a file it extends. The identity policy, thresholds and calibration in force stay unless it gives them, as do the reuse and license policies, which no file holds.
- A stated section replaces the one in force; the two are not merged. Use `extends:` to combine.
- `settings: null` turns settings off. A `RunConfig` replaces everything.
- `ConfiguredTask.params` shows the call's values and defaults, and its docstring says that settings in force may fill the rest.
- `sl.resume` applies no settings: the stored plan already holds the values.

## 4. Precedence
Lowest to highest: **packaged default, named settings, dataset profile, the call or the pipeline**.

- The merge is per value: mappings merge, lists replace.
- Settings fill params; a dataset profile fills declared slices. A contract test keeps the two apart, so today no value can come from both.
- If the call and the settings give one value, the call wins and the settings value is shown as `overridden`, also when the call's value equals the default.
- An explicit `None` in a call is a value and wins.
- A call must be valid on its own before settings are merged.
- Settings apply to every step of a task. To set one step, use the pipeline's section or its code.

## 5. Partial blocks
- One exported function in `kernel/declare.py` merges raw mappings at any depth. The `DeclaredParams` validator uses it to fill a block from its default, the planner to lay a call over settings, and `merge_layers` for config files.
- `{"settings": {"max_num_seqs": 2}}` is enough; the other values come from the packaged block. This covers nested blocks in task params too.
- The key is taken from the validated model, so it holds every value. Naming a default and leaving it out give the same key.
- The run id (plan hash) holds `backend_params` as given, so naming a default gives another run id with the same job keys. Nothing is recomputed.
- Unknown names are refused at any depth, with the closest name and the known ones.
- Wrong kinds are refused: a bool or text for a number, and anything but a bool for a bool. An int for a float is allowed, and text still becomes an enum or a path. A bool where text is expected says to quote it, since YAML reads `language: no` as false.
- `differences(params)` returns the values that differ from the defaults.

## 6. "Given" and "default"
- A generated signature writes a literal default as a marker, `timestamps: ... = default("word")`, printed as `'word'`. The marker, like `UNSET`, is not a given value.
- `ConfiguredTask` holds the raw mapping of what was given, and `TaskCall` carries it in a field. It is never read back from a validated model.
- A graph node holds the given params only. The planner completes them, so run ids do not move.
- The graph format becomes `graph@2.1`. In a `graph@2.0` document every param counts as given, so settings cannot fill it. When that stops a settings value, the message is `saved with all params written; rebuild it to apply settings`. A pipeline read from such a graph keeps its older tag.

## 7. Values for a backend that does not run
- When a plan is resolved, every entry is checked against its own backend, and a bad one is refused. Placement checks only the backend that runs, so resuming an older plan does not fail on an entry nobody checked.
- An entry for another backend is recorded and shown as `not used`, naming the backend that ran.
- If a task has backend values and none are for the backend that runs, a warning is raised at plan time: `audio.diarize: settings for pyannote are not used; sortformer runs`.
- It is not refused, because one file must work on machines that place different backends.
- A task param the chosen backend cannot take is refused; the message names the settings.

## 8. Identity and records
- **Filled** in `resolve_bound`, just before the graph is completed, for task nodes at every level.
- **In the key**: the values, as ordinary params. **In no key**: name, note, origin, file path. The name also stays out of an entry's `reads`, its lineage and the lineage digest (#850).
- **Run id**: it includes the values given for every backend of a step's task, since the plan does not know where it will run.
- **Config hash**: `name` and `note` are left out of it.
- **Settings digest**: over the validated `settings.tasks`, after `extends`. It identifies the values in the file, not the values each step used.
- **Origin table**: computed once, at the fill, and kept on the `Plan` outside its identity. It is written per attempt as `placements/<attempt>.settings`: the name, note, digest and senselab version, and for each value its step, origin, the default at that time and any settings value it replaced. Whether a value was used follows from the attempt's placement.
- **Resume** copies the record of the attempt it continues. Reopened results read the record of their attempt. Neither reads the session.
- **Provenance**: one `senselab:Settings` activity per attempt, with the attempt, the name and the digest. The note and the path stay out. The values are already in each activity's call identity.

## 9. What the result shows
`result.settings` (one call) and `results.settings` (a run) hold one table: each value that differs from the default, and each settings value that did not take effect.

```text
settings: home-young-children (9c41e07b2d55)
  Starting point for our own recordings. Not validated for any group of people.
node   task                  value                        used   default  from      state
asr    audio.speech_to_text  language                     en     None     settings  used
asr    audio.speech_to_text  transformers.max_new_tokens  256    128      settings  used
asr    audio.speech_to_text  crisperwhisper.confidence    -      True     settings  not used: transformers ran
voice  audio.voice_features  praat.maximum_formant_hz     5500   5000     given     used (settings: 8000, overridden)
voice  audio.voice_features  praat.search_ceiling_hz      1000   600      settings  used
not read here: audio.diarize
```

- `from` is `settings`, `dataset`, `pipeline section` or `given` (the call or a pipeline's code). `.to_frame()` returns the table, and `plan.explain()` prints it before a run.
- Values are the same for every recording of a run, so `results.to_frame()` gains one column, `settings`, such as `home-young-children:9c41e07b`. Without settings in force there is no column.
- The column's description says: "The name and digest of the settings file's values. A value given in the call, or a backend that did not run, does not change it; see `results.settings` for what each step used."
- A packaged default that changed after the file was written is not reported: the file does not say which defaults it was written against. The docs say so.

## 10. Refused before anything runs

| Case | When | Message |
|---|---|---|
| unknown task, backend, param or nested name | file is loaded | the path, the closest name and the known ones |
| wrong kind, or out of range | file is loaded | the path, the value and what is allowed |
| a param without a default, such as `pad_s` of `audio.redact` | file is loaded | `give it in the call`, since a call must give it |
| a value a dataset fits, such as an ECG peak limit | file is loaded | `set it in a dataset profile, under fitted.peaks.<profile>` |
| values that contradict each other once merged | plan | the step and the settings |
| `sl.run(..., config=file)` where no step reads any of its settings | plan | the tasks in the file and in the pipeline |

A file covers many tasks, so those a pipeline lacks are listed, not refused. Under `sl.use`, a call that reads no settings runs and says so.

## 11. Pipelines
- The planner fills their steps, so a pipeline lists no extra params. It only stops passing values it was not given: `language=given.get("language", UNSET)`. This applies to `speech_pii` (`language`, `family`, `bleep_hz`) and `localize_events` (`min_duration_s`).
- Values a pipeline needs to work, such as `timestamps="segment"`, stay in its code and win. The table shows when a file tried to change one.
- `build(config)` also takes a path. Without one it does not read the session, so a built pipeline depends only on its arguments.
- `Pipeline.add` can mark which params came from the pipeline's section. The marks travel beside the graph, not in it, and give the origin `pipeline section`.
- **Settings reach declared steps only.** An engine that builds another task's params inside itself is not reached: `audio/tasks/classify/transformers.py` uses `WindowsParams` of `signal.windows`, so an entry for `signal.windows` does not change it. Each such engine gets an issue.

## 12. What can be set
The audit's 15 most harmful values:

| # | Value | Settable |
|---|---|---|
| 1 | Diarizer grouping (pyannote) | after #922 |
| 2 | English when no language is given | after PR 3, by giving `language`; #919 ends the silent default |
| 3 | Repeated words cut to one copy | after #923 |
| 4 | Jitter and shimmer limits | after #924 |
| 5 | Formant ceiling, 5000 Hz | after PR 3 |
| 6 | WER's English rules | after PR 3, `open_asr` or `none`; #876 covers other languages |
| 7 | No silence or repetition guard for Whisper | after #923 |
| 8 | Sortformer onset, offset, speaker limit, single pass | after #922 |
| 9 | Whisper's 128 tokens | after PR 3; #918 ends the silent loss |
| 10 | Pipelines cannot pass backend values | PR 3 |
| 11 | Harmonics-to-noise silence limit and pulse voicing | after #924 |
| 12 | Noise taken from the quietest tenth of frames | after #924 |
| 13 | Speaker vectors from 40 ms of audio | no issue yet |
| 14 | Sentence marks and whole-word matching | no issue yet; #876 only refuses other languages |
| 15 | Face confidence, and face scaling | confidence after PR 3 and #834; scaling has no issue yet |

**The 128 high-risk values nobody can change.** These are the audit's appendix rows, assigned by reading what each issue names:

| | Rows |
|---|---|
| reached by PR 3 (backend values inside `speech_pii`) | 1 |
| become params with #922 / #923 / #924 | 6 / 7 / 8 |
| corrected as faults, not made adjustable (#916, #917) | 2 |
| no issue yet | 104 |

So 22 of 128 can be set once those three issues are done. #919 and #876 add none: they stop silent use of English. Two of the six under #922, Sortformer's speaker limit and single pass, may be fixed by the model. Many of the 104 are rules or a model's training, not numbers, so not all can become params.

## 13. Text for the docs
> **Settings for your recordings.** Defaults were mostly chosen on adult speech recorded in good conditions, or taken over from the library a tool wraps. If your recordings differ, put your values in one file and use it everywhere.
>
> **The example files are starting points, not recommendations.** Their values have not been tested on any group of people. Before you rely on a value, compare it with the default on recordings of yours that you have labeled.
>
> **Share the file with your results.** The name you choose is recorded in provenance and in result tables, so it should not identify a person or a place.
>
> **Defaults can change between versions.** Your file holds only the values you changed; the rest come from the installed version. Results list what differed from the default, not that a default has changed. Record the version with your results.

- Example files are copied by the user and cannot be loaded by name. File names say what changes, such as `example-higher-pitch-and-formants.yaml`, not who it is for.
- A test loads every example and checks that its note says "Not validated for any group of people."

## 14. Pull requests

| PR | Content | Main files |
|---|---|---|
| 1 | #920: the merge function, filled blocks, kinds, `differences`, every backend's entry checked at resolve | core `kernel/declare.py`, `runtime/layers.py`, `runtime/planner.py`, `testing/contracts.py` |
| 2, after #850 | "given" and "default", `graph@2.1`, pipelines pass `UNSET` | `scripts/generate_task_api.py`, `_api/call.py`, core `runtime/call.py`, `kernel/graph.py`, `kernel/formats.py`, `pipelines/` |
| 3 | the section, `use(config=path)`, the fill, refusals, `explain` rows, the per-attempt record and activity, the `not used` warning, resume; `RunConfig.settings` and `run.` slices deleted | core `runtime/settings.py` (new), `runtime/compare.py`, `runtime/call.py`, `runtime/keys.py`, `kernel/identity.py`, `runtime/planner.py`, `execution/run.py`, `execution/records.py`, `_api/facade.py` |
| 4 | the table on results and the column | core `execution/results.py`, `runtime/call.py` |
| 5 | docs and example files; closes #925 | docs site |

Separate: one file per tool in `compare` (#912), and an export of every value in force to a file, so a shared file can be frozen against later defaults (new issue).

## 15. Tests that must fail first
- **PR 1**: for every declared model with a nested block, one default leaf, the full block and nothing give one key. A changed leaf changes the key. Unknown nested names, wrong kinds and bad entries for a backend that does not run are refused. `language: no` says to quote it. A stored plan with a bad entry for an unused backend still resumes.
- **PR 2**: `SpeechToText()` gives nothing; `SpeechToText(timestamps="word")` gives `timestamps`. For each packaged pipeline and one call per task, a graph with given params and one with all params written have equal run ids and keys, both computed in one process.
- **PR 3**:
  - The same values, typed or from files under two names, give equal keys, run ids and lineage digests, for a call, a `.map` and a nested pipeline.
  - The call wins, also with the default value and with `None`.
  - `use(identity_policy=x)`, then a settings file, keeps `x`.
  - Changing the name or note does not change the config hash.
  - Resume under another session's file reports the original name. Two attempts with one run id each report their own.
  - Every row of section 10 is refused with no worker started and no run directory written.
  - Provenance holds no path and no note.
- **PR 4**: the table under another backend shows `not used`. A run without settings has today's columns.

## 16. Risks
- **Speed.** Batching is proven for exact backend params, so a changed value can turn it off, and time and memory estimates start again as unmeasured. `explain` says so. The cost has not been measured.
- **Old records.** A block written by hand that lacks a field added later is filled from today's default instead of refused.
- **Stricter kinds.** Code that passes `"0.7"` or `True` for a number now fails, with a clear message.
- **Pipeline digests.** A pipeline's own digest no longer covers defaults, so it does not identify a result. The run id does.
- **Reach.** Settings on helper tasks such as `signal.resample` affect every pipeline step of that task. The table shows each one.
