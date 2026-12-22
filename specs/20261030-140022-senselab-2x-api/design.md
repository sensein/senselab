# senselab 2.x API: design

Status: accepted 2026-10-30 (owner: "go ahead"), after five reviews ([`review-register.md`](review-register.md));
amended 2026-10-31, 2026-11-01 (§9).
Principles are cited as `P-n` ([`principles.md`](principles.md)). Surveyed against `origin/alpha`
`19834fdd` (2026-10-30). Companion documents:
- [`execution.md`](execution.md): pools, GPUs, substrates, the pydra boundary;
- [`engine-choice.md`](engine-choice.md): requirements against workflow engines;
- [`testing.md`](testing.md), [`engineering.md`](engineering.md);
- [`use-cases.md`](use-cases.md), [`benchmarks.md`](benchmarks.md).

## 1. Intent

senselab 1.x built hard-won machinery: commit-pinned model loading, content-addressed caches, PROV
stores with a BEP028 export, 29 locked CUDA-routed isolated environments with persistent workers, a
vLLM server manager, a shared-filesystem work pool that drives Slurm, a pinned step DAG
(`reproduce`), and two large pipelines (`audio_analysis`, `triage`). Each piece was built for the
pipeline that needed it first, so it cannot be reached through one API, cannot be described to an
agent, and has drifted toward one dataset.

2.x keeps the proven parts (pinning, provenance, locked envs, the lease protocol) and gives them one shape. The model-residency, batching and fault layers of execution are mostly new code: today's work pool starts one subprocess per item. A user or agent declares *what* to compute. A
planner turns it, for a site and its hardware, into an inspectable plan. An executor runs the plan,
and the framework records provenance and caches results the same way for every task.

## 2. Current state

**Public API.**
- 36 task `api.py` modules with no common signature:
  - backends are selected four ways;
  - knobs are passed five ways (`utils/backend_parameters.py` validates them for 4 tasks only);
  - return shapes vary by task and sometimes by argument.
- Nothing is exported at the top level, every call takes a list, and the README quick start fails
  (`transcribe_audios` requires `model`).
- `model_registry.yaml` is read by no Python code at run time; only docstrings and comments mention it.
- The agent interface writes notebook code and looks up symbols on DeepWiki. There is no task
  schema.

**Weight.**
- The required dependencies include torch, transformers, speechbrain, pyannote, datasets and
  accelerate.
- `Audio` imports torch (`audio/data_structures/audio.py:10`).
- `senselab/__init__.py` applies `nest_asyncio` and `set_start_method("spawn")` at import.
- CI only installs `--all-extras`.

**Execution.**
- 29 isolated envs, declared by module constants and found by an AST scan
  (`venv_lock.discover_backends`).
- Three to four worker protocols: `call_in_venv` (unused), about 20 one-shot scripts,
  `serve_in_venv`, and four bespoke workers.
- Two vLLM server implementations.
- A model dict per backend, with no shared model cache or memory budget.
- "Where it runs" is encoded three ways: a `device` argument, venv identity, and `ResourceClass`.
- `work_pool` items are argv only.

The 29 envs by torch pin:

| Group | Envs |
|---|---|
| torch 2.8 | coqui, diarizen, emotion2vec, moss, nemo-canary-qwen, nemo-diarization, pii-detection, pii-redaction-review, ppgs, qwen-asr, sparc |
| torch 2.11 | clearvoice, clearvoice-speechscore, continuous-ser, crisperwhisper, driftse, maai, pyfeat, qwen-tts |
| torch 2.13 (vLLM) | vllm-server, pii-review-vllm |
| no torch | hear (TF), mediapipe-face, mlx-vlm, yamnet (TF) |
| old one-off pins | brouhaha (2.2), child-adult-diarization (2.3, Python 3.10), s3prl (2.4), unasdiff (2.6, Python 3.10) |

**Provenance and caching.**
- Three key schemes: the `cached_inference` stage and result caches, `ProvStore` with its BEP028
  export, and `reproduce` step keys.
- Model identity is mostly sound: resolve once, load by SHA, check non-hub weights against sha256
  constants, and record an `unresolved_reason` where pinning is impossible.

**Pipelines.**
- triage names its nodes but runs them from a hand-written runner with no declared inputs.
- audio_analysis declares `StageContract{reads, writes}` but only checks it; execution is a
  sequence of `if` blocks.
- `reproduce` is the only real declared DAG, and its steps are whole processes.
- Corpus runs use a JSONL manifest, `--slice-index/--slice-count`, and 15 `extend_*.py` drivers.
- `SenselabDataset` is unused, and `create_bids_dataset` is a stub.

**Dataset coupling (violates P-12).**
- BIDS entity regexes appear in six places.
- B2AI sidecar fields are hard-coded (`b2ai_hints.py`).
- About 28 task-family literals, plus per-task expectations keyed by B2AI task names
  (`nodes/branches.py:830-1130`).
- B2AI policy sits in the packaged `default.yaml`.
- Thresholds were fitted on one corpus without naming the population.
- ORCD paths appear in scripts.
- audio_analysis, explore_conversation and health_measurements are clean.

## 3. Goals, non-goals, anti-goals

**Goals:** satisfy the principle register; provide a small vocabulary (section 4) that covers
section 2; make every kept 1.x capability reachable through it.

**Non-goals for 2.0:**
- a GUI;
- a general-purpose workflow engine;
- new models or analyses (porting only, except vLLM-omni and a vLLM ASR backend, section 6);
- multi-node model parallelism;
- substrates other than local processes and Slurm.

**Anti-goals:**
- a core that installs torch;
- a result that cannot be traced to model bytes, env and inputs;
- a pipeline that needs code edits for a second dataset;
- two ways to declare one thing;
- an agent schema maintained by hand;
- a plan that cannot be printed before it runs.

## 4. Design

### 4.0 Vocabulary

**Core nouns** (what a user composes):
- `Signal`, with its specialisations;
- `Record`;
- `Dataset`;
- `Task`;
- `Model`;
- `Pipeline`;
- `Profile`;
- `Plan`;
- `Run`.

**Supporting types** (what results and declarations are made of):
- `Span`, `Annotation`, `Events`, `Intervals`, `Embedding`, `Transcript`, `TimeMap`, `Absent`;
- `Params`, `Backend`, `Env`, `License`, `ResultSet`.

Provenance and the cache are produced around every task execution; users never handle them
directly.

### 4.1 Data and signals (P-13, P-24, P-26)

The time and recording model is decided in [ADR-005](adr/ADR-005-signal-time.md):
- tasks accept protocols (`RegularSeries`, `IrregularSeries`, `FrameSequence`, `Text`);
- a `Recording` holds channel groups, each with its own rate or its own timestamps;
- time is integer nanoseconds on a `clock_id`.

The summary below follows that model.

- **`Signal`** is the base type:
  - `data` with shape `(channels, samples)`, a numpy array with a dtype per channel;
  - `sampling_rate`;
  - `channels: [ChannelInfo{name, type, units, placement, reference}]`;
  - `start: TimeAnchor{absolute_start, clock_id}`;
  - `device`;
  - `identity`.

  `Audio`, `ECG`, `Accelerometry`, `PPG`, `EDA` and so on are specialisations that validate units
  and layout. Tracks (f0, heart rate, ENMO, AU intensity) are Signals too.
- **`IrregularSignal`** carries per-sample timestamps. Regularising one is an explicit task. Gaps
  are `Intervals` and are never zero-filled.
- **`Video`, `Image` and `Text`** follow the same lazy, content-identified pattern.
- **Loading** is lazy, by path, byte range, stream or time range. A file is opened with `runtime.audio_io.open_audio`; the kernel does no I/O (ADR-009). Derived data is chunked. Tensors
  exist only inside backends.
- **Identity** of source data is the hash of its raw content bytes, chunked for long recordings
  ([ADR-002](adr/ADR-002-identity-v2.md)). The decoder is recorded as execution context. Data
  objects are immutable, and a transform records its parent (`wasDerivedFrom`).
- **Values are immutable and validated once** (R-102). A kernel value is built only by validating
  its fields; any other input form is refused or validated again. A built value cannot change, and its
  canonical digest is computed when it is built, so a value that validates can be digested and a cycle
  or a form past the work budget is refused at construction.
- **A source stamp binds the file's content** (R-103). The stamp is the file's content root, taken over
  every byte by `runtime/stamping` (validation alone does not read the file; a read or `stamping.check` does), so a rewrite that keeps size, mtime, inode and device (`cp -p`, `rsync -t`) raises
  `StaleSource` instead of returning other samples. Measured on a one-hour 16 kHz WAV (115 MB, local
  SSD, 2026-10-31): one full hash per read, about 0.5 s per GB, whatever the window. This conflicts with
  ADR-005's "never hashed whole" (A I-5, R-109). Decoding and stamping moved out of the kernel (F3); the
  conflict with ADR-005 stays open as R-109, in Phase 2.
  Amended 2026-11-02 (P2-21): the stamp carries per-chunk digests on the `content_identity` grid and a read
  verifies only the chunks it touches, so the `cp -p` guarantee holds and the file is never hashed whole on a read
  (ADR-005 amendment 2026-11-01). R-109 is closed.
- **A recording's anchor is not its identity.** A recording placed on a session clock carries that
  clock's name, so validation does not tie `anchor.clock_id` to `identity`; the anchor is part of the
  value's canonical digest, not of its content identity.
- **Signals and NaN** (H-R38). No signal holds an infinite sample. A regular group, audio included,
  refuses NaN when built and when decoded: a NaN in audio is a producer defect (0/0 on silence). An
  irregular group holds NaN as its missing-sample marker (pose and physiological dropouts), as the one
  quiet NaN of ADR-006. `Events.value` admits NaN. Label arrays of strings are held at the width of
  their longest string, so two label columns holding the same strings are one value.
  Amended 2026-11-02: the NaN rule is a signal-model decision and is stated in ADR-005 (amendment 2026-11-02),
  which governs; this paragraph restates it.
- **One timeline.** Every timed result is a `Span{start_ns, end_ns, clock_id}`. A `TimeMap`
  (offset plus drift, with uncertainty) relates clocks. It comes from metadata or a synchronisation
  task, and is a declared input.
- **Results.**
  - An `Annotation{span, label|value, score, producer, guideline}` is the per-item view.
    `producer` is a human, an agent or a model; `guideline` is the annotation guideline version
    for human or agent labels (roadmap hook H-1).
  - Result models may carry an optional standard `uncertainty` field (H-5).
  - `Events`/`Intervals` are the columnar form at scale (Parquet or BIDS `events.tsv`).
  - A `Transcript` is a tree of annotations (1.x `ScriptLine.chunks`).
  - An `Embedding{vector, space}` has `space` equal to the resolved model identity.
- **Serialisation.** Results are pydantic models with a stable JSON form. Arrays go to `.npy` or
  safetensors.
- **Records.** A `Record` holds named views (`audio`, `video`, `ecg`, `acc@wrist`, `transcript`)
  that share its entities and timeline.

### 4.2 Task (P-1, P-17)

A Task is declared once, in core, without importing a backend:

```python
@task(name="speech_to_text", version=3, kind="transform")
class SpeechToText:
    class Params(TaskParams):
        language: Language | None = None
        timestamps: Literal["word", "segment", "none"] = "word"
    inputs  = {"audio": Audio}
    outputs = {"transcript": Transcript}
```

- **Kinds:**
  - `transform`;
  - `fit`: learns state, see section 4.14.
- **Configured, immutable objects are the primary form:**
  ```python
  asr = sl.audio.SpeechToText(model="openai/whisper-large-v3-turbo@main", language="en")
  t   = asr("a.wav")                  # blocking convenience: one item, one result
  rs  = asr.map(dataset)              # lazy ResultSet backed by a Run (section 4.7)
  asr.with_params(language="es")      # a new object; objects never mutate
  ```
  - The function `sl.audio.speech_to_text(x, **params)` is exactly
    `SpeechToText(**params)(x)`.
  - Data arguments accept objects, paths or URIs.
- **Generated from the declaration:** the function, `.map`, a JSON Schema (inputs, params,
  outputs, models, backends, stacks), the pdoc page, and the contract tests (`testing.md`).
- **One call shape** everywhere: `{task | pipeline, inputs, params, model}`. Python keyword
  arguments are that `params` mapping flattened. The CLI and JSON use it as is.
- **Rules:**
  - `Params` forbid unknown keys and suggest close matches.
  - Backend-specific knobs go in `backend_params`, validated against the chosen backend.
  - `model` is a reference string or a `Model`.
  - A model-backed task names a catalogue default model; model-less tasks (DSP) have none.
  - `device` is never a task argument (P-2).
  - Defaults that encode a decision come from a profile key with a derivation (P-17).

### 4.3 Model (P-4, P-16)

- **References.** `Model("org/name@rev")` is a reference (`@` only ever means a model revision).
  `resolve()` returns `ResolvedModel{source, id, requested_ref, identity}`. The identity is the
  commit SHA for hub models and the sha256 of the weight set otherwise.
- **Loading** takes only a `ResolvedModel`. Sources that cannot be pinned resolve with an
  `unresolved_reason` and are labelled `unpinned`.
- **The catalogue** (from `model_registry.yaml`) is runtime data. Each entry holds the tasks it
  serves, its backends and stacks, the default ref, its license. Measured resources are not the catalogue's: a
  group's measures roots hold them, written by its own scale-ladder runs (P-7, P-17, R-252).

### 4.4 Backend, stack and environment (P-6, P-7, P-8, P-25)

```python
@backend(task="speech_to_text", stack="ct2", models=["nyrahealth/CrisperWhisper"],
         env=Env.isolated("crisperwhisper"), devices=["cuda", "cpu"],
         batch_invariant=False, tunables={"dtype": ["float16", "int8"]})
class CrisperWhisperCt2: ...
```

- **Stacks:** `transformers`, `vllm`, `vllm-omni`, `nemo`, `ct2`, `mlx`, `onnx`, `speechbrain`,
  `pyannote`, `dsp`. A task can have one backend per stack for the same model.
  - Amended 2026-11-02 (P2-90): a backend is a code path (stack plus env) and a model is a catalogue entry
    (§4.3), because the execution profile picks the backend (P-8). `speech_to_text` has two backends:
    `transformers` runs HF Whisper in-process on the host, and `crisperwhisper` runs in its own isolated env with an
    `engine` param (`ct2` or `transformers`) that enters the key. `models` in the example above lists the catalogue
    models a backend is known to serve; it does not make a model a backend. A backend declares `name` and `version`,
    both required (P2-47).
- **Env kinds, all locked (P-25):**
  - `Env.host()`: in-process, in the locked senselab venv. It is allowed only when that lock
    covers the backend.
  - `Env.isolated(name)`: a locked uv venv, or a pixi env for R, Java and native stacks.
    - Amended 2026-12-20 (Task 29d): a pixi env is built from `<name>.pixi.lock` and the manifest beside it, and the
      first is `ffmpeg` (conda-forge's GPL ffmpeg with libx264 and `ffprobe`); the `ADR-009` amendment of that date
      has the build and the license.
  - Amended 2026-12-22 (Task 29h): a backend may run vLLM's offline engine inside its worker, in an isolated env
    that also holds what the worker reads its input with (`vllm-video`: vLLM and PyAV). A server backend's worker
    runs in the host, which imports no container library, so it cannot read a clip's span; the offline engine also
    takes `use_audio_in_video`, which `vllm serve` does not. The engine starts with the worker's first request,
    from the request's engine settings, and the worker refuses other settings later.
  - `Env.server(name)`: the env of a long-lived engine process such as vLLM. A service is a
    resident resource in a pool worker of class `svc` (`execution.md`).
- **Env identity** follows I-2 (section 4.8).
- **Native libraries** come from wheels. Any remaining system library is a declared
  `SystemRequirement`: probed at start, recorded, and tracked as debt. The planner never falls back
  to unlocked or system packages.
- **One worker protocol:** `serve_in_venv`, persistent, with a JSON control line, arrays by file
  or shared memory, and typed errors.
- **One model cache per process,** keyed by `(backend, model identity, device, dtype)`, with an
  LRU under a memory budget.
- **Tunables** are declared ranges. Their values come from the execution profile or the
  catalogue's measured tables, not from branches in code.

### 4.5 Pipeline (P-9, P-10)

```python
p = sl.Pipeline("conversation")
audio = p.input("audio", "Audio")  # an input declares its port type, once
seg = p.add(sl.audio.Diarize(), audio=audio)
clips = p.add(sl.signal.Crop(), series=audio, spans=seg.out.turns)  # one clip per segment: list[Audio]
asr = p.add(sl.audio.SpeechToText(language="en"), audio=p.map(clips.out.clips))  # explicit fan-out
joined = p.add(sl.audio.JoinTranscripts(), transcripts=p.gather(asr.out.transcript))  # collect the results
clean = p.add(denoise_then_asr, audio=audio)  # nested Pipeline
p.output(transcript=joined.out.transcript, clean=clean.out.transcript)
```

*Amended 2026-12-01 (Phase 4 Task 4).* The first example fanned out over `Diarize`'s `Intervals`, which is not a
list, and declared `audio` twice without a type. The builder as built (`kernel/pipeline.py`):

- Every `add`, `route`, `cases` and `loop` builds the candidate graph, checks it against the registry (types resolved,
  every edge, nested levels), and adds the node only if the node has no issue. `p.graph()` checks the whole document.
  `sl.signal.Crop` (C-21, Phase 4 Task 11a) and `sl.audio.JoinTranscripts` are stand-ins: neither is declared yet, and
  `JoinTranscripts` stands for any task with a `list[...]` input.
- Cost. Each `add` checks the whole candidate graph, so building n nodes costs O(n²). Measured on a loaded laptop (an
  upper bound): 0.5 s at 100 nodes, 1.7 s at 200, 6.4 s at 400, 25.6 s at 800. Packaged pipelines have tens of nodes;
  the exit register carries making the check incremental (R-331).
- `p.cases((id, gate, pipeline), ..., otherwise=pipeline_or_None, **inputs)` takes a case id per case (the route's
  `RouteCase.id`); `p.route(when, then, otherwise)` is the one case `then`. `p.loop(body, until=output_name,
  carry={body_input: body_output}, max_rounds=n, **inputs)` always names a carry.
- `p.input(name, type, absent=None)` takes `accept`, or `drop` for a `list[T]`.
- `sl.packaged_pipelines()` lists the pipelines of `senselab.pipelines`; `describe` stays one task's schema.

- **Nesting.** A `Pipeline` is a node of another: `add` takes it as an inline graph, checked as a nested level.
- **Fan-out is explicit.** `p.map(port)` runs the node per element and `p.gather(...)` collects the
  results. Wiring a list into an item port without `map` is a type error
  ([ADR-001](adr/ADR-001-graph-format.md)). `over=` names only a dataset grouping key (`session`,
  `participant`, `corpus`) taken from the dataset's entities (section 4.6).
- **Gather into `over`.** *Amended 2026-12-19 (owner decision "Extend gather").* A `gather` into an `over` node from a
  node split over (record, element) delivers one flat `list[T]` per group: every element of every record of the
  group, ordered by record and then by element. A record of no element adds nothing, and a group of such records reads
  `[]`. A gather from a per-record node stays every record (ADR-001); a per-record node gives an `over` node its
  group's records by a plain edge. An `over` node that no per-record or per-group read reaches is refused at
  validation (`over_without_records`), so `p.gather(...)` of a per-record node alone into one fails at `add`, not at
  `sl.plan`. A node split deeper than (record, element) stays `over_fed_per_element`. Speaker enrolment needs
  this: 1.x pools every 2 s window of every recording of a participant (`map(audio)` -> `signal.windows` ->
  `signal.crop` -> `map(clips)` -> `audio.embeddings`, then `p.gather(...)` into `over="participant"`).
- **Routing and loops.** `p.route(gate, then, otherwise)` and `p.cases(...)` take the `bool` output of any declared
  task as a gate; `p.loop(body, until=..., carry=..., max_rounds=n)` stops on a `bool` output of the body.
  A route walks its gates in case order, and the first that is not false decides. True runs that case. An `Absent`
  gate makes the route's branches and outputs that `Absent`, with class and cause kept. All false runs `otherwise`.
  A gate the store serves gives a resumed run the same branch; a recomputed gate decides anew. Unrolled rounds get
  distinct ids.
- **Absence.** `Absent(cause)` is typed: content-caused or environment-caused (I-6). Downstream
  nodes declare whether they accept it. A failure is not an absence.
- **Ports** carry schemas: `StageContract`/`StageIO` become the port model, and edges are checked
  when the graph is built.
- **Serialisation.** senselab owns the graph format: a pipeline serialises losslessly to JSON
  against a published graph schema, and `sl.validate()` checks it without planning. The format
  compiles to pydra workflows (ADR-001).

### 4.6 Dataset and profiles (P-11, P-12, P-18)

```python
ds = sl.Dataset.layout("/data/ds", dataset_profile="voice-cohort:2026-09")
ds = sl.Dataset.from_records([{"audio": "a.wav", "participant": "p1"}])
ds = ds.filter(task="reading-passage")
```

- **The `Dataset` protocol** yields `Record`s. It provides `entities()`, filtering, a stable
  `Record.id`, a manifest form, and slicing that is closed under grouping (I-7).
- **Binding.** A record view binds to the pipeline input of the same name. `bind={}` overrides
  that; `bind` wins over the name. When exactly one record-bound input has neither, every record has exactly one
  input of one name, and no other input reads it, it binds to that input; otherwise the error names the cause, and
  the `bind` to pass when exactly one record input fits. The resolved mapping, automatic entries included, is the
  logical plan's `bind`, so an automatic bind and the explicit bind it resolves to give one plan hash.
- **Adapters.** The layout adapter parses entities once, with one implementation, as a dataset profile declares
  its layout (a BIDS-like default without one). It is a structured-layout reader, not a BIDS validator (owner
  decision 34); a BIDS adapter on the BIDS schema tools is a Phase 5 item.
  - The profile's entities are the directories in level order, its views name a record's inputs by suffix, and its
    `sidecar` section maps canonical fields to key paths in the merged JSON and `participants.tsv`; a record under a
    profile holds only those fields.
  - A name matches whole and its entities equal its directories'. Every file of a requested extension is a record
    or listed in `LayoutDataset.ignored` under one `IgnoredReason`: `outside-layout`, `entity-mismatch`,
    `derivative`, `symlink-out-of-root`, `caseless-collision` or `unreadable`.
  - `ignored` survives `filter`, `shard` and `groups`. A plan refuses a dataset whose ignored files may be data
    (`symlink-out-of-root`, `unreadable`, `caseless-collision`) unless `allow_ignored=True`; every ignored file is
    listed in `explain`, in the attempt's `placements/<attempt>.ignored` (the latest attempt's set is the plan's) and in
    the run's provenance, outside the manifest digest.
  - `derivatives/<pipeline>/` are annotation layers (`Dataset.layers()`), never raw records. `Dataset.groups(by)`
    is closed under `by` (I-7).
  - The in-memory adapters wrap rows, mappings, frames, or HF rows (`from_records`, `from_mapping`,
    `from_frame`, `from_hf`); none imports pandas or `datasets`.
- **Three profile kinds**, versioned as `name:version`, merged over packaged defaults through `extends:`, and
  with their derivations in a sibling file:

  | Profile | Holds |
  |---|---|
  | run config | model choices, thresholds, aggregators, `license_policy` |
  | dataset profile | entities, sidecar field mapping, views, fitted values, references to fitted-profile artifacts; task protocol, lexicons and cohort conditions land with their first reader (owner decision 33) |
  | execution profile | hardware classes, substrate, partitions, roots, stack preferences, caps, policy limits, network policy |

- **Profile slices.** A node reads only the profile slices it declares, and those slices are
  among its keyed inputs (I-1). A fitted value is a number, None (not yet fitted) or a mapping of
  the same, so a peak profile nests under `fitted.peaks.<profile>`. A declared slice path may hold
  `{param}` parts, filled from the node's params at plan time (`dataset.fitted.peaks.{profile}`);
  the slice is keyed at the resolved path, so a refit of one profile rekeys only its readers, and a
  None at or under the resolved path makes the node `Absent(content, unfitted)` at plan time. An artifact
  slice names one whole artifact and is keyed by its sha256, never its location (Task 8 review
  ruling, 2026-12-13).
  The values of a node's slices reach its body beside their identities, outside every hash: the plan holds them,
  `plan.json` stores them and a load checks each against its identity (Task 12b, design 4.15).
- **Moving B2AI out.** All of section 2's dataset coupling moves into a `b2ai-voice` dataset
  profile.

### 4.7 Plan and run lifecycle (P-2, P-5, P-10)

```python
plan = sl.plan(p, ds, config="cfg.yaml", dataset_profile=..., execution="site.yaml")
plan.explain()             # backend, stack, env, device, batch, partition, licenses, cost, why
run  = plan.run()          # -> Run
run.status(); run.wait(); rs = run.results(); run.cancel()
rs.to_frame()              # entities as index
sl.run(p, ds, ...)         # = sl.plan(...).run(); task or pipeline
sl.use(execution="laptop") # session default
plan = sl.plan(p, ds, placement="site.yaml", placement_hook="site.hooks:place")
plan.placement_request()   # placement-request@1.0: each class's needs; starts nothing
sl.resume(plan, placement="fixed.yaml")  # a run a site refused, continued from the store
```

- **A plan has two parts** ([ADR-004](adr/ADR-004-logical-plan.md)).
  - The **`LogicalPlan`** is the graph plus every resolution (model weight identities, catalogue
    defaults, profile slices, input manifest, reuse policy). Its hash is the run identity.
  - The **`Placement`** covers backend instance, env, device, batch and partition. It is recorded
    but never part of an identity.
  - Resuming is `resume(logical_plan_hash)` with a fresh placement.
- **Before running, a plan announces** the env builds it needs, its cost (wall time, GPU-hours,
  downloads) and its license set.
- **Laptop and cluster plans** for the same inputs share a `LogicalPlan` hash and differ only in
  placement (P-10).
- **The hardware probe needs no torch.** It extends `cuda_probe` and `reproduce/host.py`.
- **Placement and batching:**
  - GPU and CPU nodes are placed separately.
  - Nodes sharing a resident model are grouped.
  - Batching happens across records and obeys I-3.
  - Large arrays move by file or shared memory.

### 4.8 Identity (P-3, P-4, P-19)

**Identity v2** ([ADR-002](adr/ADR-002-identity-v2.md), P-38). Hashes establish exactness, and only
over facts that hash the same on every machine.

```
logical key = {schema, task, task_version, backend, backend_version,
               model weight identity, params (JCS),
               input identities (raw content bytes; upstream OUTPUT identity for derived data),
               declared profile slices,
               batch formation and chunk grid, when the backend declares them output-affecting}
```

- **Execution context, recorded per result and not keyed:** env lock, platform and wheel set;
  numerics class; decoder and resampler; driver stack; host; protocol identity.
- **Reuse policy, in the run config.** It decides whether a result produced in another context may
  be reused:
  - `exact`: same context;
  - `equivalent`: the default; contexts in a measured equivalence class for that backend, falling
    back to `exact` where nothing is measured;
  - `tolerant`: any context, with the result labelled.
- **Verify sampling** optionally recomputes a fraction of cross-context hits and feeds the
  equivalence data.
- **Not hashed:** function code, Python objects and environments.
- **Versions are declared.** A CI check fails a source change made without a version bump.

**Invariants.** These came from the adversarial review under P-35, and the owner may promote any of
them to a principle.

| Id | Invariant | Check |
|---|---|---|
| I-1 | **No ambient reads.** Everything a node reads reaches it through a declared, identified input. | perturbation contract: perturb every undeclared source (env vars, other profile keys, cache roots); output unchanged |
| I-2 | **Context and protocol identity are not in the key.** The execution context is recorded per result. The protocol identity (worker-runtime source hash plus wire version) is checked only at handshake. The worker runtime is an overlay on each env. | env tier: a release that changes only the worker runtime leaves keys unchanged |
| I-3 | **Batch invariance is declared and certified.** Otherwise batches form from canonical length buckets (bucket in the key) or batch size 1. Nondeterministic backends are labelled. | limits contract: batch of 1 against mixed batches, compared under the run config's thresholds (P2-95; amended 2026-11-10, P3-46) |
| I-4 | **Cross-context reuse follows the reuse policy.** Equivalence classes come only from the agreements verify sampling records, judged by the P2-95 comparisons under the run config's thresholds (amended 2026-11-10, P3-46; the tolerance profiles are retired, ADR-002 amendment 2026-11-02). | logic: `equivalent` with no measurement behaves as `exact`; limits: verify sampling records agreement |
| I-5 | **Early cutoff.** Derived inputs are identified by upstream output identity. A composite's identity is its `LogicalPlan` hash. | contract: an upstream change that yields identical output leaves downstream keys unchanged |
| I-6 | **`Absent` carries a cause class.** Only content-caused absence is cached. | contract: environment-caused absence is never read back from the cache |
| I-7 | **Shards are closed under the coarsest grouping level.** A group node's key includes a hash of its member manifest and it checks completeness. Chunkable tasks declare a chunk grid and receptive field as identity, and shards align to the grid. | logic: a split group fails planning; misaligned shards are refused |
| I-8 | **Services attest their identity** (engine version, model SHA, config) on every response, and the key uses the attested value. | limits: restarting a service with a new config changes keys |
| I-9 | **License taint propagates** along `wasDerivedFrom`. The policy is checked on everything consumed, including cache hits and fitted profiles. | contract: a non-commercial-derived artifact fails a permissive-only plan |

**One result store** replaces the stage cache, the result cache and the separate key schemes:
- layout `schema-<N>/<k[:2]>/<k>/`; the packed tier for small results is deferred (§6.4);
- atomic rename, first writer wins;
- failures are not cached;
- every entry carries a format version, and format changes migrate rather than wipe
  ([ADR-006](adr/ADR-006-formats.md)). A new key space is created only by an identity change.
- **Fetch-store paths fold fully.** Manifest paths compare by Unicode canonical caseless match, so `ß` and `ss`
  are one path and a manifest naming both is refused, even where NTFS would keep them apart.
- **Who can change a sealed entry.** A committed entry is read-only (files 0440, directory 2550), but
  its key directory is group-writable, so any member of the store's group can rename or remove a sealed
  entry, not rewrite its files. Read-only modes stop accidental writes; they are not a boundary between
  group members. A reader binds every entry to its address, so a moved entry is refused or recomputed,
  never served under the wrong key.

**One provenance store** (`ProvStore`, append-only, content-derived ids) is written around every
node with the attested identities. BEP028 export is how runs are published. `reproduce` becomes a
consumer of this store. Its model and format are W3C PROV, PROV-O in JSON-LD
([ADR-010](adr/ADR-010-w3c-prov.md)), implemented in Phase 2; until then the format is
`provenance@2.0` (ADR-006; amended 2026-11-10: the format as built is `provenance@3.0`, `kernel/formats.py:26`). Recorded values have a declared type, and the digest is total over it by
construction: pipelines record `-inf` dB for silence and nanosecond `mtime_ns` stamps, and evidence is
often typed `Any`, so totality cannot rest on the suites that happen to run. Any other value raises a
typed error at the boundary naming the attribute path and the type (H-R29, H-R30).

### 4.9 Execution (P-2, P-5, P-6, P-7)

`execution.md` holds the full design; this is the summary.

- **Executors:** `InProcess` (notebooks, tests) and `Pool` (queues of plan fragments in the run directory; amended 2026-11-10, `runtime/execution/pool.py:148`, `runtime/execution/executor.py:305`).
- **Substrates in 2.0:** local processes and Slurm. They start pool workers; they do not run the
  graph.
- **Coordination:** safety comes from idempotence, so a duplicate coordinator causes only duplicate
  work ([ADR-003](adr/ADR-003-storage-leases.md)). Queues are claimed oldest-first from index
  segments, and resident workers yield after a quantum.
- **Robustness:**
  - faults are typed at the source (content, resource, infrastructure), and only content faults
    charge an item ([ADR-009](adr/ADR-009-migration-kernel.md));
  - services are leased registry entries;
  - in 2.0 GPU memory uses static caps, with OOM treated as a resource fault (§6.4).

**pydra's role,** stated once here and used consistently elsewhere:
- **Route A.** senselab's graph format compiles to a pydra workflow, and a pydra Submitter runs it,
  with a pool worker plugin sending jobs to senselab's queues. senselab supplies each node's
  logical key, so pydra never hashes senselab code ([ADR-001](adr/ADR-001-graph-format.md)).
  pydra's pickle cache is not used once D1 and D2 land.
- **Version pinning.** pydra changes are used from the branch through `[tool.uv.sources]`, with
  the commit pinned in `uv.lock`, and released in 1.0 alphas.
- **Decision gate at the start of Phase 3.** It decides only the default executor, not the format.
  (Amended 2026-11-03, P3-1: K2 was delivered inside the gate, as Phase 3 Task 0; the gate passed, Route A.) If E1, D1, F2 (with F1), K1 and K2 (with G1) are not working on the branch, senselab builds its own graph runner behind the
  same `Executor` protocol: 2–4k lines, 3–5
  person-weeks, reusing `reproduce/dag.py` and `audio_analysis/contracts.py:991`
  `unrolled_contracts`.
- **Gate outcome (amended 2026-11-10, Task 21 Step 7; `reviews/phase3-exit-evidence.md`, Step 7).** The gate passed,
  Route A, at pydra `0c1bbcd9`, and no re-evaluation is due. As built, `Plan.run` always runs the plan through
  `PydraRunner` (`runtime/execution/run.py:963`, `:974`) and raises `MissingExtra` without the `pydra` extra of
  `senselab-core` (`run.py:941-942`; `packages/senselab-core/pyproject.toml:14`); `InProcess` and `Pool` are the
  `Executor`s beneath it (ADR-001 amendment 2026-11-05). senselab pins pydra at `c8541fc5` (`pyproject.toml:101`), the
  merge of #911; the branch head is `0e3bbbbd` (#912, atomic cache writes), four commits ahead. The pydra PR states were
  read on 2026-11-10 and not re-queried in the close-out. No ADR-001 change follows from the outcome: its 2026-11-05
  amendment already states Route A as built.
- **The rest of the pydra proposals are carried, not delivered (amended 2026-11-10).** A0, A2, B1, B2, C, D2, E2, G2,
  H0, H, I, J1 and J2 (Phase 3 Tasks 41-53) have no PR. Each is carried by a register row, R-238 to R-250, owned by the
  senselab pydra track. None blocks a senselab task, because Route A runs jobs on senselab's own queues (P3-52).
- **Citations.** pydra changes are cited by proposal id (A0…K2), from
  [proposal 0001](https://github.com/nipype/pydra/blob/enh/execution-extensions/proposals/0001-execution-extensions.md).
- **Why pydra:** `engine-choice.md`.

### 4.10 Surfaces for humans and agents (P-1, P-18, P-31)

- **Python:**
  - `import senselab as sl`, with lazy `sl.audio`, `sl.video`, `sl.text`, `sl.signal`,
    `sl.physio`, `sl.motion`, `sl.eeg`, `sl.eyetrack` and `sl.multimodal`;
  - top level: `plan`, `run`, `use`, `validate`, `describe`, `tasks`, `pipelines`, `models`,
    `Dataset`, `Pipeline`;
  - no side effects at import.
- **CLI:** inputs plus profiles, with no per-knob flags.
  - `senselab tasks | pipelines | describe <name> | models`;
  - `senselab plan|run <task|pipeline> <data> [--config] [--dataset-profile] [--execution]`;
  - `senselab runs | status | cancel <run>`;
  - `senselab prov <run> <query>`;
  - `senselab execute --pool <dir> --classes <list>` (worker).
- **MCP server (`senselab mcp`).** The same operations as JSON tools, with schemas generated
  from the declarations. It replaces DeepWiki lookups.
- **Discovery:** `describe` works on tasks, pipelines, datasets (`describe_dataset`: entities,
  counts, views, fields), profiles and executors. Port-type queries such as
  `tasks(accepts="Transcript")` are supported, and the graph format has a JSON Schema.
- **Errors:** one envelope, `{code, message, fix, field, suggestions}`.
  Every error `run_call` documents has one code (`unknown_task`, `inconsistent_inputs`, `content_fault`,
  `resource_fault`, `infrastructure_fault`, `worker_failed`, ...); `ConfiguredTask._run` maps them, and a test
  checks the table covers the `Raises:` section.
- **Constraints:** a task declaration carries `constraints` as data (`inputs_agree` on a property of two ports,
  `params_ordered` on two params). `describe()` renders them; the call path refuses a violation as
  `inconsistent_inputs` before the call is keyed.
- **Results:** inline up to a size cap; above it, a reference `{ref, shape, dtype, summary}`.
  Dataset-wide results are paginated.
- **Runs:** `run` returns a handle immediately. The tools `runs`, `status`, `progress`
  (done/failed/absent counts) and `cancel` manage it.
- **Provenance:** `query_provenance(run, select)` uses the ProvStore accessors (`generated_by`,
  `derived_from`, `uses_of`).
- **Safety:**
  - `run` requires a plan handle whose cost estimate the agent has acknowledged.
  - Policy and budget caps live in the execution profile, and the caller cannot override them.
  - Data roots are allowlisted.
  - Relaxing a policy (for example `on_missing: warn`) is a capability of a role, not a parameter.

### 4.10a Observability and trust

- **Observability** ([ADR-008](adr/ADR-008-observability.md)):
  - every attempt emits structured JSON-lines events to the run directory;
  - metrics (counts, durations, queue depth, hits per reuse policy, faults per class) are derived
    from the events;
  - `senselab status` and `senselab explain` read the events;
  - OpenTelemetry export is optional.
- **Trust and privacy** ([ADR-007](adr/ADR-007-trust-privacy.md)):
  - model sources are allowlisted in the execution profile, and remote code runs only in isolated
    envs with the network guard on after download;
  - MCP roles cannot add sources;
  - exports redact paths to entity-free labels;
  - stores are per project.

### 4.11 Across modalities (P-24)

- **Shared types and paths.** All modalities share the timeline, annotation, embedding, record,
  identity, cache, provenance, `Params`, plan and executor.
- **What stays per modality:** decoding, modality-specific DSP, domain decision pipelines, and
  the catalogue sections.
- **Bridges** are declared tasks whose input and output modalities differ:

  | Bridge | Examples |
  |---|---|
  | video → audio | demux; audio-visual target speaker extraction |
  | audio → text | ASR, forced alignment |
  | text → audio | TTS, voice cloning |
  | audio + text → decision | PII in speech, task-protocol checks |
  | video + audio → joint | face–voice association, turn-taking, conversation analysis |
  | any → text | ALM/VLM description |
  | physiological | ECG/PPG → respiration, accelerometer + PPG → motion-corrected pulse, video → rPPG |

  Bridge tasks live in `sl.multimodal`.
- **Environments are grouped by dependency set,** not by modality.
  - `scripts/env_grouping.py` (network, ORCD) proposes the fewest envs whose combined requirements resolve; a group
    is adopted by an entry in `data/env_grouping.yaml` (`env-grouping@1`), and `scripts/lock_envs.py` locks one env
    per group from the union of its members' requirements. An env in no group is its own group.
  - A backend still declares its own env; `runtime/envs.py` resolves it to its group's for the lock, the build
    and the license records. A group's build overlays the worker modules of every backend in it, so its members
    share one build and one interpreter; one lock builds one env kind, so a group of isolated and server backends
    is refused.
  - Merging changes the recorded execution context (the env's lock and its group, `driver.env_group`). Under the
    default `context` mode it never changes the key; under `keyed` the lock is a key input (owner decision 25), so
    adopting a group is a new key for each member. Reuse then follows the reuse policy (ADR-002).
  - A group shares one env, one build and one interpreter; each worker module still runs its own process, so a
    persistent worker serving several modalities, and the resident-memory saving it brings, are deferred (R-356).
  - A single vLLM or vLLM-omni service can answer ALM, VLM and text-LLM nodes, where the run config
    chooses it.

### 4.12 Core and the worker runtime (P-22)

| Piece | Runs | Python | Dependencies |
|---|---|---|---|
| `senselab_core` | host | non-EOL CPython (`>=3.11` at 2.0) | numpy, pydantic v2, … (section 5) |
| `senselab_worker` | inside every isolated env, as an overlay | whatever the lock needs (3.10–3.13 today) | stdlib + numpy `>=1.23` |

- **The worker runtime holds:** the wire codec, the `serve_in_venv` loop and handshake, plain-dict
  encoders, weight hashing, the per-worker model cache, typed errors, and provenance records as
  JSON.
- **Core holds:** validation, the planner, executors, the catalogue and the ProvStore.
- **Handshake.** It exchanges a wire-protocol version and the worker-runtime source hash (I-2). A
  mismatch refuses the connection; nothing is decoded.
- **Two implementations of weight hashing.** Core and worker both hash weights, so a
  cross-implementation golden test runs in the env tier.
- **Floor test.** The worker runtime has a floor test against the oldest Python and numpy in any
  lock, run from the built wheel.

### 4.13 Licenses (P-23)

- **The record:**
  ```python
  License(expression="CC-BY-NC-4.0", commercial_use="no", copyleft="none", attribution=True,
          gated=False, source="<card at resolved commit>",
          verified={"date": "2026-10-30", "how": "hf-card|pep639|manual"})
  ```
- **What carries a record:** models (from the card at the resolved commit), every locked package,
  transitive ones included (from PEP 639, the `License` field or classifiers; a harvested record
  counts), datasets (in the dataset profile), and senselab itself (Apache-2.0).
- **Derived artifacts** inherit the join of their sources' licenses (I-9).
- **Policy.** One schema: `license_policy: {allow: [license sets], on_missing: raise | warn}`.
  - License sets are named, versioned data: `permissive`, `weak-copyleft-ok`, `copyleft-ok`,
    `non-commercial-ok`, `gated-ok`. User-defined sets combined by union or intersection are
    deferred (§6.4).
  - The packaged default is `allow` = the union of the packaged sets, with `on_missing: raise`.
    Research runs are therefore never blocked by license *type*, only by a missing record.
- **Enforcement.**
  - The planner checks every node and every consumed artifact before running.
  - A `warn` relaxation is recorded in provenance, and results made under it are labelled.
  - `sl.licenses(plan)` reports the union and its flags, per node.
- **CI gate.** CI applies the run-time default to everything packaged at that phase: catalogue
  models and locks, transitive packages included. An unknown needs a dated manual record.
  Backfill happens per ported backend, from Phase 2.
- **Model-specific license findings** for new modalities are in `use-cases.md`.
- senselab reports licenses and enforces the user's policy. It does not interpret them legally.

### 4.14 Relation to scikit-learn, and `fit` (P-17)

**Adopted:**
- hyperparameters at construction;
- one uniform interface;
- immutability: `.with_params()` instead of `set_params`;
- `fit` for tasks that learn state.

**`fit` end to end:**
- `est.fit(inputs, labels=<declared input>)`.
  - `inputs` are records or upstream results.
  - `labels` are another task's results, or annotations in the dataset.
- It returns a new fitted object whose state is a **Profile artifact**: content-hashed, with an
  emitted derivation (inputs, labels, code version, config) and provenance.
- Any task may take `profile=<artifact>`. Dataset profiles refer to fitted artifacts by identity,
  so there is a single path, and the artifacts carry inherited licenses (I-9).

**Interop:**
- `sl.sklearn.SenselabTransformer(task)` wraps an array-valued task as a sklearn transformer. It
  runs in-process.
- `ResultSet.to_frame()` returns a frame indexed by record entities.

**Not adopted:**
- fit/transform/predict as the core verbs (most tasks are pretrained inference that change the
  type);
- `X` as an `(n_samples, n_features)` array;
- a linear `Pipeline`;
- mutable estimators;
- eager in-process execution.

### 4.15 Signal task tiers (P-26)

The taxonomy and tables are in `use-cases.md` §4.

1. **Generic, in `sl.signal`:** resample, filter, units, windowing, spectral and envelope
   features, activity and change-point detection, span algebra, QC, synchronisation (produces a
   `TimeMap`), embeddings, imputation. The 1.x audio DSP that is really generic moves here.
2. **Families with modality profiles:** one task per family, for example
   `sl.signal.detect_peaks(x, profile="ecg_rpeak")`. Profiles live in `data/` with derivations, and
   the default is chosen by channel `type`. `sl.physio.ecg_rpeaks` is sugar over the family task.
3. **Modality-specific:** `sl.audio`, `sl.video`, `sl.text`, `sl.physio`, `sl.motion`, `sl.eeg`
   (delegating to MNE/YASA), `sl.eyetrack`.

Inputs are typed `Signal[type ∈ {...}, units]`, so `tasks(accepts=...)` works for channels. QC
tasks emit SQI tracks and gap intervals, while non-wear and unusable-epoch labels are tasks that
take fitted profiles.

*Amended 2026-12-13 (Phase 4 Task 11a).* `signal.channels`, `filter`, `rescale`, `crop` and `place` are declared
(backend `numpy`, host), each keeping its input's class (`like`):
- **Port names.** *(2026-12-22: the registry no longer refuses two tasks of one kind and ports; R-390.)* It refused them (P-37), and `signal.resample`, `channels`,
  `filter` and `rescale` all read a series and give one. They differ by output port: `series`, `channels`, `filtered`,
  `rescaled`. `crop` gives `clips: list[RegularSeries]` and `place` gives `placed`.
- **`Timed`** is a port protocol (`kernel/results.py`): a result with `time_step_ns`, so `Intervals`, `Events` and
  `Transcript`. `like` may now name the element of a `list[T]` input, so `place(elements: list[Timed], spans)` gives
  the element type wired in. `input_model("Timed")` is None: no one model holds it.
- **Crop.** An element holds the samples in `[start, end)` widened by `pad_s`, stopped at the series' ends, cut with
  the kernel's exact frame arithmetic (the first sample at or after a time). It is its samples' identity, on a clock
  of its own (its identity) whose absolute start is the series' plus the widened start. Spans on a clock other than
  the series' anchor or identity clock are refused, as are spans before the series, after it or holding no sample.
  1.x truncated `int(start * rate)`, which put 0.29 s at sample 28 of 100 Hz (0.29 * 100 is 28.999999999999996) and
  dropped a sample at an off-grid end; the 2.x cut is exact in integer nanoseconds.
- **Place.** Element `i`'s times move by span `i`'s start onto the spans' clock (`rebind` with an offset map) and the
  elements join in order at the coarsest `time_step_ns`; a transcript's extent covers all of them. Values on some
  events only, a count other than the spans', mixed types and an empty list are refused.
- **Units.** `signal/data/units.yaml` holds families of units with their size in the family's base; only
  acceleration (`g`, `m/s^2`) until a recording type reads another. `rescale` refuses a unit outside the table or in
  another family. `ChannelInfo.units` is required, so no channel lacks units; the refusal is of units the table
  does not convert (full scale `FS`).
- **Filter.** Butterworth second-order sections run forward and backward (`sosfiltfilt`, explicit padding of
  `3 * (2 * sections + 1)` samples, refused when the series is not longer); the notch is a band-stop of half-width
  `notch_half_width * f0`; `detrend` removes a least-squares polynomial of degree `order`. Orders and the notch
  width are in `signal/data/filter.yaml`. scipy joins the root distribution's dependencies.
- **Channels.** `mean` and `vector_magnitude` give one channel (`mean`, `magnitude`) of the common type and units
  and refuse channels that differ; `rereference` subtracts the mean of the named channels from all and records the
  reference on each channel.

*Amended 2026-12-14 (Phase 4 Task 11b).* `signal.envelope` is declared (backend `numpy`, host), `like` its series input:
- **Methods.** `hilbert` is `|hilbert(x)|` per channel, smoothed by a sliding median of `smooth_s` seconds when given
  (`scipy.ndimage.median_filter`, ends padded with the nearest sample); `rms` is the root mean square over a window of
  `smooth_s`, requires one, and clamps the mean square at 0 (a running sum of zeros after sound is a hair negative).
  **1.x fix:** `MedianSmoothing` zero-padded the ends (`medfilt`), which read the first and last half-window low (3.47 dB
  in a probe); parity is compared away from the ends. 1.x's Butterworth and percentile smoothers are not carried: a
  Butterworth smoothing is `signal.filter` of the linear envelope, which cannot precede the decibel conversion.
- **Channels** are not averaged inside the task (1.x `analytic_envelope` averaged them); the mean is `signal.channels`.
- **Units.** `linear` is in the samples' units, so accelerometry keeps its class. `dbfs` is `20 log10` of the envelope,
  for full-scale (`FS`) samples only (`UnsupportedInput` otherwise), labelled `dBFS` on audio-typed channels. 1.x read
  `nan` where the envelope was below the input's resolution; a regular group holds no NaN, so such a sample reads
  `FLOOR_DBFS` = `20 log10(eps)` = -138.47 dBFS. That is a decision, not a limit of float32 (eps is the spacing at full
  scale; float32 expresses far smaller values); `FLOOR_DBFS` is public so a consumer masks floor-valued samples.
- **Open.** The result of a `dbfs` envelope is held as `Audio` (R-347). Triage's Butterworth and percentile dB
  smoothing has no 2.x composition (see C-2 and C-9 in `consolidation.md`).

*Amended 2026-12-14 (Phase 4 Task 11c).* `signal.windows` and `signal.spectrum` are declared (backend `numpy`, host):
- **Windows.** `Intervals` on the series' clock (a bare group's is its content identity), at the series' sample step,
  in integer nanoseconds from its first sample; the last end is the length floored, so `signal.crop` accepts it. `pin`
  (1.x `window_starts`) appends one window ending at the series' end; `fold` and `drop` (1.x squim `plan_windows`) tile
  the series, and a tail under `min_tail_s` joins the last window or is dropped. A series no longer than a window is one
  window. 1.x compared with float tolerances (`1e-9`, `1e-6`); 2.x is exact. **Not carried:** `align="events"`
  (centred windows on event times, 1.x `plan_centred_windows`, C-14, Phase 5) needs an optional `Events` input port,
  which a task cannot declare yet.
- **Spectrum.** One `Intervals` of the windows, its value columns named `<channel>.<measure>` or
  `<channel>.band_power.<band>` (channel, then measure, then band). Channels are not combined. The transform is a periodic Hann window on reflect-padded
  frames and its power is averaged over the window's frames (1.x `bin_power`); a window shorter than the transform is
  one transform of its own length. `band_power` is `10 log10` of the mean one-sided power spectral density in `[low, high)`, dB re units^2/Hz
  (fix round 1: 1.x gave the raw bin power, which scales with the transform length, so windows of different length and
  runs at other rates were not comparable); a band with no bin or no power reads `FLOOR_DBFS` (1.x `-inf`), and a band
  whose top edge is above Nyquist is refused with `UnsupportedInput`, packaged bands included, so `audio` `high` needs
  16 kHz and `accel` `tremor` 24 Hz. `rolloff_hz`, `dominant_hz` (DC excluded) and `spectral_entropy` (0 to 1,
  DC excluded) read 0 where there is no energy, because NaN would never equal itself in a verify comparison.
  `continuity` is the mean frame-to-frame cosine similarity of the log-magnitude spectrum (1.x returned the trace per
  sample, smoothed). `welch` bands are `bands` or the channel type's table; `ltas` are log-spaced from the type's low
  edge to Nyquist (1.x `band_profile`); `gammatone` is the mean level per ERB channel over the frames a window holds
  whole (1.x `gammatone_filterbank`; its `+1e-10` before the log, which put silence at -200 dB, is the shared floor).
  **1.x fixes:** the gammatone hop is rounded, not truncated, and the bank filters in second-order sections built from the analytic pole pair of scipy's coefficients (four copies of `r exp(+-j w)`) and the roots of the degree-4 numerator, not `lfilter` in `ba` form (1.x), which differs from the sections by up to 0.0061 dB of a channel's mean level at the 80 Hz channel (pole radius 0.991), nor `tf2sos`, whose root-finding on the degree-8 denominator is host-dependent: macOS against Linux, a channel's mean level differs by up to 0.126 dB under `tf2sos`, 3.1e-3 under `lfilter` and 7.9e-10 under the analytic sections, which is inside `intervals@3`'s `value` rule (rtol 1e-6).
- **Gammatone precision.** 1.x filtered in `ba` form, whose response error grows with the sample rate (38 dB in the
  response at 44.1 kHz); the sections of the analytic pole pair fix it, and a channel's mean level agrees with 1.x to
  0.0061 dB at 16 kHz.
- **Known limit.** On windows shorter than the 2 s accelerometry transform, the `locomotion` band (0.5 to 3 Hz) reads
  1 to 2 dB low, because the shorter transform's coarser bins put fewer and wider bins in it (review nit).
- **Value columns.** `Intervals` is `intervals@3`, which adds optional finite value columns (`values`, `value_names`,
  `value_units`; ADR-006 amendment 2026-12-14); `signal.spectrum` returns one `Intervals` of the windows with the
  measures as value columns, in dB, Hz or 1. `signal.place` joins value columns with their rows and refuses elements
  whose columns differ. The producers were bumped: `audio.diarize` 2, its `pyannote` backend 3, `signal.crop` 2 and
  `signal.place` 2.

*Amended 2026-12-14 (Phase 4 Task 12a).* `signal.activity`, `signal.spans`, `signal.qc` and `signal.summarize` are declared
(backend `numpy`, host):
- **Activity.** A one-channel track in, `Intervals` out: a span is a maximal run at or above `off_level` that holds a
  sample at or above `on_level`; spans apart by less than `min_gap_s` merge and spans shorter than `min_duration_s` drop,
  compared exactly in samples and integer ns (a decimal such as 0.3 is taken to the nearest ns, not as its float).
  `relative` makes both levels offsets above the track's `floor_percentile`. The `peak` value column is the largest value
  in the span. A `dBFS` sample at `FLOOR_DBFS` (R-347) is unmeasured: outside every span and out of the floor; a track with
  none measurable is a content fault. 1.x `propose_spans` is `on_level == off_level == k_db` with the longer of its
  separation and transition window as `min_gap_s`, less one sample; its walk and candidate merge are one gap rule.
  **1.x difference:** 1.x merged a gap shorter than the window, 2.x one of at most `min_gap_s`, the rule of `signal.spans`
  `merge_gaps` (one function, `series.merge_runs`), so a merge moved between `activity` and a pipeline changes nothing. Not carried: the
  `merged_proposals` count and 1.x's stop one sample short of the track's end.
- **Spans.** `spans: list[Intervals]` on one clock, at the coarsest `time_step_ns`. `union`, `intersect` and `subtract`
  are set operations on the times covered (an empty interval covers nothing) and give normal form: sorted, neither
  overlapping nor touching. `merge_gaps` joins intervals apart by at most `gap_s` and keeps empty ones as points;
  `min_duration` keeps whole rows with their labels and values. Each new interval carries the label of the first interval
  that contributed (of the first input for `intersect` and `subtract`) and no values. 1.x `group_extents_into_runs` is
  `merge_gaps` with no gap.
- **QC.** `signal.qc` gives four `Intervals` (labelled by channel index) and one of windows with value columns, no
  verdict. `gaps`: runs of exact zeros of at least `gap_min_s` (1.x dropouts); `flatline`: runs of one non-zero value of
  at least `flatline_min_s`; `clipping`: ClipDaT's runs at the channel's own extreme (1.x `detect_clip_events`; the
  event ends at its last sample within the near threshold), with a `polarity` value column of +1 or -1;
  `discontinuities`: the one-sample step `[i, i + 1)` larger than `discontinuity_local_factor` times the larger deviation
  of the `discontinuity_window_s` either side (1.x `disruption_extents`' jump times are their ends). `measures` are
  `snr_db` (mean frame variance over the `snr_noise_percentile` frame's, frames at float32's step squared left out; a
  window with none measurable reads `FLOOR_DBFS`, which `signal.summarize` masks), `line_noise_db` (the share of power within
  `line_half_width_hz` of `line_hz`, which must lie under Nyquist), `clipped_fraction` and `out_of_range_fraction` (beyond the
  type's `range` or the call's `valid_range`, converted to the channel's units), `at_range_fraction` (at or beyond it, to the type's tolerance, one int16 step on `FS` and else half a float32
  step: a saturated sensor reports its rail, which `out_of_range_fraction` cannot see; both are the default measures), per window of `window_s` (tiling the recording, the tail folded into
  the last) or over the whole recording. Frame powers are variances, so gravity is not signal. Bounds and minimum runs are
  per channel type in `signal/data/qc.yaml`, and a call sets its sensor's `valid_range`, `gap_min_s` and `flatline_min_s`.
  ClipDaT (`clipped_fraction`, `clipping`) is audio's: it measures against zero, so a resting accelerometer's gravity axis
  read 95 % clipped on quantised data; `clipped_fraction` is `UnsupportedInput` on a type with no `clip` entry and its
  `clipping` is `Absent` (content cause `not-measured`, never an empty set, which reads as none found; R-351, open). **1.x fixes:** a clip event ends at its last sample within the near threshold, where
  1.x's `end_sample` included the tolerated samples after it (4 samples, 40 ms at 100 Hz); ClipDaT's full scale is the
  type's `range` bound; the finders work in blocks with a halo of one discontinuity window, so peak memory is about
  1.3 times the float32 input (22 times before; measured on 300 s of 48 kHz mono).
  Not carried: `dc_offset`, `zero_crossing_rate` and clip runs at an absolute headroom (R-350).
- **Summarize.** `signal.summarize` takes `Intervals` with value columns and gives one `Intervals` of statistics
  (`mean`, `median`, `std` (population), `iqr`, `count`) per value column, named `<column>.<stat>`, over all rows or per
  label. A `dB` or `dBFS` reading at `FLOOR_DBFS` is unmeasured: left out of every statistic and of `count`; a group with
  none reads `FLOOR_DBFS` for `mean` and `median`, 0 for the rest. Intervals without value columns or rows are refused.
- **Contracts.** The generated contract's `Intervals` input carries one value column, and `list[Intervals]` is a wire
  input (two intervals on one clock), so tasks that read values and tasks that take lists are exercised.

*Amended 2026-12-14 (Phase 4 Task 12b).* `signal.synchronize`, `signal.impute`, `signal.regularize` and `signal.detect_peaks`
are declared (backend `numpy`, host), and the values of a node's profile slices reach its body:
- **Slice delivery.** `LogicalPlan.profile_slices` holds identities; the values are carried beside it, outside every
  hash. `resolve_bound` returns each task node's values by resolved name (`Resolved.slice_values`), a plan holds them
  (`Plan.slice_values`), `prepare` writes them to `plan.json` under `slices`, and `load_plan` reads them back and refuses a
  run directory whose value has not the identity its plan holds, so a resumed run never runs with another value. A job's
  `Call` carries its node's values (`slice_values`, not part of the key) and a request sends them as the param `slices`
  when the task declares any. `signal.*` workers find them under `inputs[series.SLICES]` (`series.declared_slice`); a
  slice a request did not send is a `LookupError`, an infrastructure gap. A one-shot `sl.call` has no dataset profile, so a
  task that declares a slice is called through `plan` (R-354). A task may declare a plan-time check of a slice
  (`task(slice_checks={slice: "module:function"})`): `function(value, params)` raising `LookupError` for a value the
  slice lacks is a `MissingProfileSlice`, raising `ValueError` for an entry it should not have an
  `InvalidProfileSlice`, once, when the plan is made. `unfitted(value)` and `UNFITTED` are the kernel's.
- **Synchronize.** `reference` and `other`, one channel each at one rate (`UnsupportedInput` otherwise: resample or take
  the mean first), give a `TimeMap` from `other`'s clock to `reference`'s. The reference is tiled into windows of
  `window_s`, each at least `max_offset_s` from either end and read with that margin of `other` on both sides, so a long
  recording is read a window at a time. A window's lag is the peak of the energy-normalised cross-correlation, refined by
  a parabola through its three samples. A window counts only when its series vary, its peak is inside the search range
  and not at either end, and its correlation is at least `min_correlation` (`data/synchronize.yaml`, 0.5); fewer than
  two windows (too short: `UnsupportedInput`) or fewer than two that count (`ContentFault` naming `max_offset_s`) give
  no drift. A line through the lags of the windows that count is the map:
  `t_ref = (t - alpha) / (1 + beta)` for lag `alpha + beta * t`, so `offset_ns` and `drift_ppm` are exact in that form.
  `uncertainty_ns` is the largest distance of a window's lag from the line, at least one sample step. A true lag beyond
  `max_offset_s` of broadband signal matches nowhere in range (the best lags of 600 s of noise at 1 s, 2.5 s and 1.2 s
  were interior and correlated 0.08 to 0.13), so no window counts. A signal that repeats itself, or holds a delayed
  copy of itself, has its lag only modulo the repeat: with a period inside the range an alias one period from the best
  correlates near 1; with a period beyond it (a 0.6 Hz tone at 1 s, breathing at 0.25 Hz) a lag past the range has one
  alias in range, unique there. A window therefore counts only when the lags at or above `max_sidelobe_ratio` (0.4) of
  its cross-correlation peak are one stretch and the reference window's own autocorrelation, over lags to half the
  window, has one stretch at that level too; a periodic window is refused in range as well. A repeat longer than half a
  window is not seen, so a window should be at least twice the longest period. With fewer than two windows that count
  the pair is refused with a `ContentFault` naming `max_offset_s` and the periodicity (R-355). Neither param has a
  default.
- **Impute.** `series` and `gaps` (`Intervals` on the series' clock; one beyond the series or on another clock is a
  `ContentFault`) give the series with its samples inside the gaps filled, and `filled`, an `Intervals` of the gaps that
  were. A gap holds the samples at or after its start and before its end; gaps that touch or overlap are one gap, and a gap of
  at most `max_gap_s` is filled by `linear` (the samples either side) or `hold` (the one before). A gap at the start, or at
  the end for `linear`, a longer gap and an unfilled gap are left as they are and are not in `filled`. With `by_channel` a
  gap's label is its channel index (as `signal.qc` labels them); otherwise a gap is in every channel. The result is of the
  series' class (`like`).
- **Regularize.** A recording of one irregular group (`UnsupportedInput` otherwise) gives `regular`, a recording at
  `rate` (accelerometry or audio by its channels; others are `UnsupportedInput`) whose first sample is at the first
  timestamp and whose grid ends at the last, on a clock of its own whose absolute start is the recording's plus the
  first timestamp, and `timemap`, from that clock to the recording's (offset: the first timestamp), so the result is
  placed in time. The grid is linearly interpolated from the
  channel's non-NaN samples, and `gaps`, an `Intervals` on `regular`'s clock labelled by channel index: each stretch longer
  than `max_gap_s` between two samples of a channel, or between the grid's start or end and its first or last sample.
  Samples inside a gap are the line across it and carry no information; nothing is zero-filled. A channel with no sample
  is a `ContentFault`. The grid times are exact integer ns. It is not `like=` its input: there is no `IrregularSeries`
  port type yet, so the input is a `Recording` and the output a `RegularSeries` (R-353); it keeps the clock.
- **Detect peaks.** `profile` (default `ecg_rpeak`; `default_profile(channel_type)` is the profile of a channel type, chosen
  when a node is built) names one of `signal/data/peak_profiles/{accel_step,ecg_rpeak}.yaml`: `channel_type`, `band`,
  `wlen_s`, `refractory_s`, `max_rate_hz` and `prominence`. One engine reads every profile: the series is band-passed in
  zero phase (`signal.filter`'s bandpass), `scipy.signal.find_peaks` keeps peaks at least `prominence` high within
  `wlen_s` and `refractory_s` apart, and a series with more than `max_rate_hz` peaks a second keeps the most
  prominent. It is read in blocks of 2^20 samples with a halo of the filter's settling length
  (`filter.settle_samples`: the impulse response of one pass to float32's resolution) and half `wlen_s`; each block gives
  the local maxima of its core that are `prominence` high within `wlen_s`, and the refractory rule then runs once over all
  of them (highest first, a removed peak removes no neighbour), so the peaks do not depend on the block size and memory is
  bounded; peaks are ordered by height at float32's resolution and then by position, so peaks within it of each
  other are ordered the same at every block size (measured: 0 of 140 block sizes differed on tied chains of beats
  at spacings 23, 30, 37 and 45 samples). `refractory_s` therefore applies among the peaks that pass the prominence (scipy applied it to every local
  maximum first, a rule that is not local: a chain of rising maxima under the spacing selected differently per block).
  A prominence without `wlen_s` searched to the next higher peak, which on equal heights is quadratic. `peaks` is an `Events` whose value is
  the band-limited amplitude, and `prominences` an `Events` at the same times; `Events` has one value column, so the two
  are two ports (R-352). The task declares `dataset.fitted.peaks.{profile}` with a plan-time check: the slice must give
  every value the profile leaves `null` (`prominence`; a missing one is a `MissingProfileSlice`), may override any other,
  and may give no key the profile lacks (an `InvalidProfileSlice`); a `null` at any depth is `Absent` (`unfitted`) at plan
  time (Task 8). The body runs the same check and refuses an unfitted value that reaches it (`ContentFault`). A series of several channels, or of another channel type than the profile's, is refused.
  `speech_syllable`, `cough_onset` and `breath` are not shipped (owner decision 33). 1.x has no peak detector the profiles
  replace: C-26's two members are not migrated or Phase 5.
- **Contracts.** A param that declares a `contract_probe` takes it whether or not it has a default, a declared slice
  has a sample value in `SLICE_PROBES` and travels as `slices` in every contract request, and `Recording` is a wire input
  (one irregular accelerometer channel). The contract `RegularSeries` input is white noise, which matches itself at one
  lag only, so a pair of them is synchronisable.

## 5. Packaging (P-13, P-22, P-25)

**Distributions.** One repo builds three distributions as a uv workspace:
- `packages/senselab-worker` (import `senselab_worker`);
- `packages/senselab-core` (import `senselab_core`);
- the root `senselab`, which holds backends, the catalogue and pipelines, and whose facade
  (`import senselab as sl`) imports from core.

**Versioning.**
- A single git tag and hatch-vcs with the repository root.
- An exact same-version pin between the three, written by a metadata hook. Workspace sources do
  not appear in published wheels.

**Core** depends on numpy, pydantic, pyyaml, xxhash, soundfile, huggingface-hub
(resolution only) and packaging; pyarrow is an extra. It holds:
- data types;
- declarations;
- catalogue;
- identity, store and provenance (`prov_store`, `prov_bep028`, `file_lock`);
- profiles and the planner;
- executors (`work_pool`, `fastio`, `vllm_server`, `uv_tools`);
- torch-free DSP.

**Backend modules** import heavy dependencies only inside their implementation. A test imports
every declaration with only core installed.

**Install.** senselab is installed into a venv from its lock (`uv sync --locked` or
`senselab env create`). In-process groups (`torch`, `video`, `nlp`) are lock-covered extras. The
locks for isolated envs ship as package data.

**Torch reach:** core is torch-free; the senselab venv is torch-free when every torch backend runs
isolated; senselab as a whole is not torch-free.

**Python floors.** The uv workspace locks one `requires-python`, so the worker's floor is tested
from the built wheel in a separate env.

**Release gate** (amended 2026-11-01, D-5). Until the first 2.x release, `scripts/release_gate.py`
checks, over `dist/` before upload:
- the version and tag grammar (ADR-006);
- that each distribution pins its siblings exactly (`==version`);
- that each distribution builds and installs from `dist/`.

Member-set completeness, sdist rebuild identity, strict `WHEEL`/`METADATA` parsing, per-floor installs,
cache isolation, import-every-module and the provenance vocabulary check (ADR-010; a contract test until then) are
specified at the first 2.x release.

**Fixture budget** (docs.md): at most 256 KB per committed file and 2 MB in total over `packages/`, checked
in pre-commit over the git index. A symlink or submodule fails.

**Workflow expressions.** A guard parses every `${{ }}` in the workflows and composite actions and
refuses one whose value an outsider could choose (`env.*`, pull-request text, an unknown function).
Only literals, trusted contexts and functions over them pass.

**Guards are the design's, not a list of past bypasses** (amended 2026-11-01, D-1). CI keeps the
import-linter contracts (layers, worker independence, `packages-not-1x`, `digests-are-tagged`; the digest
contracts cover the packages and the 2.x scripts only, and ruff excludes the 1.x scripts), the
identifier check (P-28), the fixture budget and the workflow-expression guard. It has no spelling-based
lint that chases in-repo bypasses, and no test whose only job is to make another test exist.

**Review during development** (D-1 as amended, P-31, `engineering.md`). Each change is reviewed against the
principles and the engineering checklist and compacted before it is committed. No model runs in CI.

## 6. Migration

### 6.1 Strategy (on the `2.x` line, P-14, P-27)

- **Phase 0:** tag a frozen 1.x commit. Running campaigns use it from a pinned checkout until
  their pipeline is ported.
- **Where the work happens** (amended 2026-11-01, D-6, D-7). 1.x is developed on `alpha`; 2.x on the
  `2.x` branch, with design decided in the docs PR (#617) and code in the code PR (#619). On the 2.x
  line `src/` is 1.x as it stands on `alpha`: 2.x never edits it.
- **One-way imports:** nothing in `packages/` imports 1.x (`packages-not-1x`). import-linter enforces
  this.
- **Moves are by use case, not rewires** (amended 2026-11-01, D-6). A module leaves `src/` only by a
  rename-only `git mv` commit into `packages/`, followed by a modify commit. 1.x callers are not
  rewired. There are no re-exports and no aliases.
- **Separate store.** New types live in `senselab_core`, and the 2.x result store uses a new
  schema directory. The full recompute is announced in advance.
- **1.x import side effects** stay until Phase 5.
- **Migrate by use case** ([ADR-009](adr/ADR-009-migration-kernel.md)).
  - Each use case moves end to end, with a dated coexistence budget.
  - A 1.x module is deleted when its last use case moves.
  - The phases below order the work, and the budgets bound the half-migrated time.
- **Kernel and runtime.** `senselab_core` is a small kernel (types, identity, graph format,
  serialisation) plus a runtime (planner, executors, store, provenance, observability), with the
  layering enforced by import-linter (ADR-009).

**Reconciling concurrent 1.x work (P-39)** (amended 2026-11-02, D-6, P2-35). 1.x development continues on
`alpha` after the Phase 0 freeze tag. 2.x does not port each `alpha` change as it lands: `src/` is the 1.x pool, and
it is refreshed by merging `alpha`.
- `migration-ledger.md` records, per area (task module, workflow, utility), the last `alpha` commit merged into the
  pool.
- Before a use case moves, `alpha` is merged into the 2.x line and the area's mark is set to the merged commit. The
  rename-only `git mv` commit then moves the files as they stand on `alpha`, so every 1.x change to them arrives
  with the move. The modify commit ports the behaviour onto the kernel and runtime, and adds a parity or benchmark
  case where a 1.x change altered outputs.
- The merge also runs:
  - at the start of every phase;
  - before any 1.x module is deleted, which is not allowed while its mark lags `alpha`;
  - after any 1.x fix that a running campaign depends on.
- Campaigns that need a 1.x fix move to a newer pinned 1.x commit. The freeze tag is only the starting mark.

**Consolidation inventory (P-37).** These are the known duplicates in 1.x. Each phase removes the
ones it touches, and Phase 5's exit requires the list to be empty. The rows below are infrastructure; the task
rows live in [`consolidation.md`](consolidation.md) (amended 2026-11-28, Phase 4 Task 1b). Each consolidation keeps one
engine with typed variants, never a flag per former caller.

| Behaviour | Copies today | One implementation in 2.x |
|---|---|---|
| Worker protocol | `call_in_venv`, about 20 one-shot scripts, `serve_in_venv`, 4 bespoke workers | `serve_in_venv` in the worker runtime |
| vLLM server | `vllm_server.py`, the PII reviewer's copy | `VllmServer` |
| In-process model cache | a class-level dict per backend | the runtime model cache |
| Device and dtype selection | per backend, with `DTYPE_MAP` mostly unused | the planner's placement plus backend tunables |
| Config load, merge and hash | audio_analysis and triage loaders | one profile loader |
| Result caches and keys | stage cache, result cache, `reproduce` step keys | one store, one logical key (ADR-002) |
| BIDS entity parsing | 6 regex copies | the BIDS adapter |
| Graph runners | triage runner, `reproduce/dag.py`, audio_analysis `run_pass` | one graph layer (§4.9) |
| Backend dispatch | `isinstance` plus prefix tables, duplicated in `model_for_task` | the registry |
| Parameter passing | `**kwargs`, `parameters`, named args, `config`, keyword-only args with no defaults | `Params` plus `backend_params` |
| Corpus drivers | 15 `extend_*.py` scripts | pipelines over a dataset |

### 6.2 Phases

Every phase ends with an adversarial round scoped to its new surfaces (P-35). Findings go into
`review-register.md`.

**Phase 1: core foundations.**
- Build:
  - the workspace and the three packages;
  - the worker runtime: codec, handshake per I-2, wire-protocol spec, and a floor test from the
    wheel;
  - `Signal` (with `Audio` as a Signal), the timeline, annotation and embedding types;
  - `Model`/`ResolvedModel`, core's replacement for `model_revision` and the sha constants;
  - the result store with the ADR-002 logical-key fields fixed, and the ProvStore writer;
  - the torch-free hardware probe;
  - the `License` record type, with no backfill yet;
  - the `fake` stack with its declared fault model, and the generated contract-test module.
- Exit:
  - the core-only job is green on Python 3.11 and 3.14 (P-13, P-22);
  - the identity, store and provenance tests pass without torch (P-3, P-4, P-19);
  - the worker floor test passes;
  - no 1.x rewire and no 1.x tests in 2.x: `src/` equals 1.x on `alpha`, and 2.x CI runs only
    `packages/` tests (amended 2026-11-01, D-6).

**Phase 2: tasks and backends.**
- Build:
  - task and backend declarations, `Params`, generated functions and schemas;
  - a minimal execution-profile resolver and `Env.server`;
  - the runtime catalogue;
  - one worker protocol and the model cache for the touched backends.
- Port, from existing backends only:
  - `speech_to_text`: HF Whisper on transformers (host), and CrisperWhisper on ct2 and
    transformers (isolated);
  - `diarize` (pyannote);
  - `speaker_embeddings` (speechbrain);
  - text PII review on vLLM and transformers;
  - one DSP primitive.
- Build provenance as W3C PROV ([ADR-010](adr/ADR-010-w3c-prov.md), amended 2026-11-01, D-4): the
  PROV-O JSON-LD store, the `senselab:` vocabulary, removal of the 1.x token families and helpers, and
  the export redaction ADR-007 requires.
- Build the benchmark harness, its data manifest and its smoke suite (H-R49).
- Backfill licenses for the ported backends. Run the env-grouping tool and record its proposal.
- Exit:
  - each two-stack call switches by execution profile alone (P-8);
  - an agent runs each task from `describe` output alone (P-1);
  - parity holds under the run config's thresholds (P-17, P2-95; amended 2026-11-10, P3-46: "measured tolerance profiles" is retired), on CPU and on one CUDA host.

**Phase 3: plans and executors.**
- Build:
  - the immutable `Plan`, `explain`, run lifecycle and `resume`;
  - `InProcess` and `Pool` on local and Slurm substrates;
  - plan-fragment items, the coordinator (idempotent, with an epoch file; ADR-003), and faults typed at the source (ADR-009);
  - cross-record batching under I-3;
  - a minimal BIDS adapter;
  - the `benchmarks/scale` ladder (P-7, P-33; its tables were dropped by R-252).
- The pydra gate is decided at the start of this phase (section 4.9). Owners of the pydra PRs
  (proposal 0001, nipype/pydra#891): **Phase 2 owns the gate prerequisites**, which must be
  working on the branch before Phase 3 starts: A1, D1, E1, F1, F2, G1, K1, K2 (amended 2026-11-03, P3-1: K2 moved into Phase 3 Task 0; amended 2026-11-02, P2-39: F1
  depends on A1 in the proposal, so A1 moves from Phase 3 to Phase 2). **Phase 3 owns the
  rest**: A0, A2, B1, B2, C, D2, E2, G2, H0, H, I, J1, J2 (amended 2026-11-10: none is delivered in Phase 3; R-238 to R-250 carry them, §4.9). The gate decision is Phase 3's
  first task. The dates are the owner's to set; none is set yet.
- Exit:
  - a 1,000-record BIDS `.map` runs on a laptop and on ORCD, with plans differing only in
    execution fields (P-10);
  - an interrupted run resumes from its plan hash and recomputes only what is missing (P-5).
- New integrations follow this phase: vLLM-omni and a vLLM ASR backend. They are accepted against
  the transformers stack on the same model, by the P2-95 comparisons under the run config's thresholds (amended
  2026-11-10, P3-46; `runtime/compare.py:1-7`, `runtime/data/run/default@1.yaml`).

**Phase 4: pipelines, datasets, signals.**
- Build:
  - `Pipeline` with ports, nesting, routing, loops and `Absent`;
  - full dataset adapters and profiles;
  - the merged config loader;
  - the generic `sl.signal` tier;
  - adoption of the env grouping (P-24).
- Port explore_conversation and health_measurements, and the general, non-duplicate audio tasks and
  backends they and other 1.x users need (owner decision 33, 2026-12-12).
- **audio_analysis is not migrated.** Its general computations become Phase 5 tasks; the rest
  duplicates 2.x tasks or is the workflow's glue (`consolidation.md`, `migration-ledger.md`).
- **Triage is not ported in Phase 4** (H-R48, H-R52 as amended; ADR-009; [`roadmap.md`](roadmap.md)).
  It is rebuilt later off the triage stack being updated to separate dataset config. Its decision
  layer stays on 1.x for running campaigns and is superseded by the flywheel (P-36).
- Video and the cross-modal pipeline are deferred, to be revisited.
- Exit:
  - one pipeline composed from the ported tasks runs on two dataset profiles (the public fixture and
    a constructed synthetic dataset) by changing only the dataset profile (P-12):
    - the synthetic dataset has a different entity scheme;
    - unfitted thresholds yield a typed `Absent` (shown by the planner's tests, since no ported
      pipeline reads a fitted slice);
    - every node runs or is typed-absent;
    - a static check finds no dataset names, task ids or sidecar fields in pipeline code;
  - pipelines nest unchanged (P-9);
  - one generic task runs unchanged on audio and on accelerometry (P-26).

**Phase 5: remaining tasks, surfaces, removal.**
- Port the remaining tasks. Build the MCP server, the CLI and the docs. Rewrite the tutorials as
  use-case tests.
- Delete 1.x: the `api.py` dispatch, wrapper classes, `SenselabDataset`, `call_in_venv`, bespoke
  workers, the second vLLM server, the stage cache, and the 15 `extend_*` drivers.
- Exit: no 1.x name remains (P-14), the consolidation inventory is empty (P-37), every ledger mark
  equals `alpha` (P-39), and the README
  quick start runs in CI.

`reproduce` migrates any time after Phase 3.

### 6.3 Effort (person-weeks with agents, from the feasibility review)

| Phase | Effort | Main risk |
|---|---|---|
| 1 | 3–4 | the worker floor and the handshake |
| 2 | 6–8 | CUDA parity, vLLM |
| 3 | 6–10 | plan-fragment pool, resume on NFS |
| 4 | 8–12 | dataset adapters and the general audio backends (audio_analysis not migrated, triage rebuilt later; owner decision 33) |
| 5 | 10–16 | about 30 tasks, MCP, tutorials |
| pydra PRs | 4–8, in parallel | E1/E2 (the State refactor) |
| fallback graph layer | 3–5, only if triggered | — |

### 6.4 Cut or deferred for 2.0 (R-53)

Each cut keeps its interface or hook, and is added when a measurement or a use case asks for it. Rows marked *proposed* weaken an owner principle and are not settled until the owner decides.

| Cut or deferred | 2.0 instead | Added when |
|---|---|---|
| Automatic env merging (P-24 grouping) | groups are adopted by an entry in `env_grouping.yaml` (owner decision 3), from the report `scripts/env_grouping.py` produces; none is merged without one | the env count or resident memory is measured as a problem |
| Packed store tier; GPU token arbiter | the plain store; static caps; OOM as a resource fault | the scale ladder shows inode or OOM pressure |
| User-defined license-set combinators (union, intersection) | the packaged named sets; taint propagation (I-9) stays in 2.0 | a user needs a custom set |
| pixi (conda-forge) envs | uv venvs only | the first R or Java backend is ported |
| `sl.eeg`, `sl.eyetrack`, `sl.motion` namespaces | `sl.signal` generic tasks only | the first task exists in that modality |
| `sl.sklearn` adapter | `ResultSet.to_frame()` | users ask for it |
| Route B (pydra runner/executor split) | Route A | pydra RFC 3.10 lands |
| Word-list prose lint | review and compaction during development (`engineering.md`, P-31) | — (replaced, not deferred) |

**Kept for 2.0:**
- the kernel and runtime;
- the graph format;
- the store and provenance;
- one worker protocol;
- `InProcess` and `Pool` on local and Slurm;
- the audio use cases;
- one cross-modal bridge;
- the MCP surface, which is generated from the schemas.

## 7. Builder decisions and design calls

**Left to the builder:**
- core's internal layout;
- generating functions at build time or at import (IDE completion and pdoc must see real
  signatures);
- the shared-memory mechanism;
- the JSON Schema dialect;
- the order of task ports in Phase 5.

**Design calls for the owner to check:**
- identity v2 (ADR-002) and invariants I-1..I-9 (section 4.8);
- in-process execution only inside a locked senselab venv that covers the backend (section 4.4);
- the run lifecycle and the single call shape (sections 4.2 and 4.7);
- `fit` producing Profile artifacts (section 4.14);
- the Phase 2 slice drawn from existing backends;
- parity under the run config's thresholds (P3-46, amended 2026-11-10); triage rebuilt later off the updated triage stack, with its decision layer left for the flywheel (owner decision 33);
- vLLM-omni and vLLM ASR as the only new integrations;
- the pydra gate at the start of Phase 3, with its fallback (section 4.9);
- the license CI gate equal to the run-time default (section 4.13);
- pixi envs for R and Java.

## 8. Owner answers (2026-10-30)

- **Graph runtime:** pydra, extended, with a fallback (section 4.9; `engine-choice.md`).
- **Where the work happens:** in place on `alpha`. Core is its own distribution (section 5).
  Amended 2026-11-01 (owner item 30, D-7): 2.x merges to the `2.x` branch, not `alpha` (§6.1).
- **Second dataset:** none exists, so genericity is shown by design (Phase 4 exit).
- **The keep, port and drop list** is accepted:
  - port the tutorials (`p.loop` only if a use case needs it);
  - replace `agentic_interface` with MCP;
  - keep the review-page and VLM tooling outside the package;
  - move ORCD scripts into site profiles, which are user files: senselab packages only generic profiles (P-42);
  - keep benchmarks as dev scripts.
- **Also:** locked isolated envs (P-25), signals (P-26), license sets with raise by default
  (P-23), process principles (P-27..P-29), testing tiers (P-30) and engineering standards
  (P-31..P-35).
- **Flywheel.** Triage's iteration on fixed recordings from one dataset is the brittleness the
  flywheel is meant to remove. It is a post-2.x roadmap goal that informs, not forces
  ([`roadmap.md`](roadmap.md), P-36). Triage is rebuilt after Phase 4 off the updated triage stack
  (owner decision 33); its decision layer is rebuilt later as the first flywheel application.
- **2026-10-30 follow-ups.**
  - vLLM-omni stays in 2.0: the cut was reverted, because P-8 names it and `VllmServer` already
    exists.
  - The default reuse policy is `equivalent` (P-38).
  - P-27..P-35 live in `engineering.md`.
  - Licenses: taint propagation (I-9) stays in 2.0, and user-defined set combinators are deferred.
  - Prose: word lists are replaced by advisory review from a small pinned model plus agent
    sharpening (P-31).
- **Docs and example data** (P-41): audiences, PR previews with a 2.x status page, and the
  fixture-versus-pulled-data policy are in [`docs.md`](docs.md).

## 9. Amendment log

Each change to a decision above after acceptance, one line each. Decisions D-n are in
[`decisions-2026-11-01.md`](decisions-2026-11-01.md); rulings H-R-n in [`rulings.md`](rulings.md);
R-n in [`review-register.md`](review-register.md).

- 2026-10-31: values immutable and digested at construction (R-102); source stamps bind content (R-103);
  signal NaN rules (H-R38); sealed-entry limits and caseless fetch paths (R-77, R-100); provenance values
  total by declared type (H-R29, H-R30); core drops `filelock`.
- 2026-11-01: release gate minimal until the first 2.x release (D-5, §5).
- 2026-11-01: guards cut back to the design (D-1, §5); review and compaction during development, not CI (owner item 39).
- 2026-11-01: provenance is W3C PROV, implemented in Phase 2 with the benchmark harness (D-4, H-R49, §4.8,
  §6.2).
- 2026-11-01: 2.x lives on `2.x`; `src/` is 1.x as on `alpha`, never edited by 2.x; Phase 1 exit has no
  1.x rewire or 1.x tests (D-6, D-7, §6.1, §6.2, §8).
- 2026-11-01: triage's tasks and pipelines port; its decision layer is superseded (H-R52, §6.2).
- 2026-11-01: a model's key is its weights' digest and its source is context; decoding and stamping live in `runtime/audio_io`; every 2.x CI job except `worker-floor` installs with `uv sync --locked` (H-R56, H-R57; ADR-002, ADR-009).
- 2026-11-02: Phase 2 spec pass: §6.1 reconciles `alpha` by merge (D-6, P2-35); A1 is a Phase 2 gate prerequisite
  (P2-39); the source-stamp conflict is closed (P2-21); backends are code paths and models are catalogue entries
  (P2-90, P2-47).
- 2026-11-03: the pydra gate passed at `0c1bbcd9` (Route A, §4.9); K2 was delivered in Phase 3 Task 0, not Phase 2 (P3-1, §4.9, §6.2; `reviews/phase3-gate/evidence.md`).
- 2026-11-03: a lease is a directory taken by `mkdir`, renewed by beat directories (ADR-003, owner item 58).
- 2026-11-08: a single unnamed record-bound input binds to the records' single input; the plan's `bind` records it (§ Binding, ADR-006; Phase 3 Task 21b).
- 2026-11-10: Phase 3 spec pass (Task 22a): the pydra gate outcome as built and the carried proposals (§4.9, §6.2); agreement is the P2-95 comparisons, not a measured tolerance (§4.8 I-3 and I-4, §6.2; P3-46); the pool executors are queues of plan fragments (§4.9).
- 2026-12-01: the §4.5 example runs on the built `Pipeline` builder: typed inputs, a crop to a list before the fan-out, `gather`, `cases` with ids, loops with a carry, `sl.packaged_pipelines` (Phase 4 Task 4); each `add` checks the candidate graph, O(n²) over a pipeline's nodes (R-331).
- 2026-12-11: a time a model produced on its frame grid compares within N frames of that grid, not within an absolute time (owner ruling): `transcript@3`, `intervals@2` and `events@2` carry `time_step_ns`, and comparison.yaml's `{close: frames, frames: 1}` reads it; the `close` identity buckets by the same step (§4.1, §4.8; ADR-006 amendment 2026-12-11; Phase 4 Task 4b-4).
- 2026-12-12: `close` is the default identity policy (Phase 4 Task 4b-4 Step 4); a frame tolerance is a hashed run-config threshold, `thresholds.<type>.frames`, 0 under an exact config (P2-95; ADR-006 amendment 2026-12-12).
- 2026-12-12: Phase 4 ports general, non-duplicate tasks: audio_analysis is not migrated, triage is rebuilt later off the updated triage stack (H-R52 amended), video and the cross-modal pipeline are deferred, and the P-12 exit runs on the public fixture and a synthetic cohort without B2AI (owner decision 33; §4.6, §6.2, §6.3, §7, §8).
- 2026-12-20: `ResultSet` reads each graph output in the shape its node runs: per record, per group keyed by the key's value (`groups`, `Group`), or once; a failed once job is a cause and a failure (`OnceJob`); a per-element root output is the plan-time issue `output_per_element` (§4.7; ADR-001; execution.md amendment 2026-12-20).

*Amended 2026-12-15 (Phase 4 Task 13, fix round 1).* `audio.voice_features` is declared (backends `praat`, `opensmile`,
each isolated):
- **Ports.** `audio` in; `features: Intervals` and `tracks: Recording` out. The output not asked for is `Absent`
  (`not-measured`). The optional `Intervals` input is not declared (no optional port exists, and the contract run feeds
  spans outside its audio); spans of a recording are `signal.crop`, then this task.
- **Missing values (owner, 2026-12-15).** `intervals@3` value columns may hold NaN, the canonical quiet NaN, meaning
  "missing for this row and column"; amended in place, never released. The comparison already reads NaN as absent, so a
  missing value agrees with a missing value and not with a number; `signal.summarize` leaves it out of every statistic
  and of `count`, and a group with none measured reads NaN in a column that is not a level.
- **Pitch from FCPE (owner, 2026-12-16; Task 13b, register R-366, which replaces the provisional 1.x narrowing of
  2026-12-15 and the opt-in widening `pitch_range_margin`, `pitch_range_widened`, both removed).** `praat` takes its f0
  from FCPE (torchfcpe, weights pinned by sha256): `f0_hz`, `f0_strength` (FCPE's latent peak), `mean_f0_hertz` and
  `std_f0_hertz`, voiced where the peak is over the backend param `fcpe_voicing_threshold` (0.3). The f0 track sits at
  FCPE's own 10 ms frames, frame k at k * 10 ms; a `hop_length_s` with an f0 track feature is refused at plan time
  (`Offers.fixed`). Praat measures the other groups over the range [p1 / 1.2, p99 * 1.2] of FCPE's voiced f0 inside the
  search range, clipped to 50 to 600 Hz; where none lies inside it, or the range is not ordered, the range is 1.x's
  narrowing, and `pitch_range_from_fcpe` records which. A given `f0_range_hz` is used exactly by Praat and does not
  touch FCPE: the f0 track and mean are over all of FCPE's voiced frames, and `pitch_frames_outside_range` counts those
  outside the given range (R-363). FCPE runs in chunks of `fcpe_chunk_s` with `fcpe_overlap_s` of context, so its memory
  does not grow with the item. `praat` is backend version 4; its env holds torch and torchfcpe beside parselmouth (its
  own env group, P-24).
- **Summary.** One row `[0, length)` on the audio's clock, one named column with a unit per feature. `praat` offers the
  37 summary names of 1.x's composite, each group measured on its own: a feature Praat leaves undefined is NaN, as in
  1.x, and the f0 range is derived only for the groups that read it. A given `f0_range_hz` is echoed in
  `pitch_floor` and `pitch_ceiling`; `pitch_frames`, `pitch_range_fell_back` and `pitch_range_from_fcpe` are then NaN. `opensmile` offers the 88
  eGeMAPSv02 functionals.
- **Tracks (owner, 2026-12-15).** `praat` gives one `recording@3.0` of irregular groups in whole ns (1.x's shape):
  `f0` (`f0_hz`, `f0_strength`, at FCPE's frames), `hnr` (`hnr_db`) and `formants` (`f1_hz`..`f4_hz`, `b1_hz`..`b4_hz`),
  the last two at Praat's own frame times. A frame with no value is NaN; Praat's 0 Hz and -200 dB placeholders are not values.
- **Plan-time.** `BackendSpec.offers` (`Offers(param, by, values, fixed)`) lists, for each value of `output`, the
  `features` a backend gives, and `unsupported()` names a feature outside it, so a typo fails at plan time; a `fixed`
  entry limits another param where a named feature is chosen (the `praat` f0 track and `hop_length_s`). `opensmile` fixes its
  framing: `supports` refuses `output="track"`, an f0 range, a window or a hop.
- **Licenses (owner, 2026-12-15: ship opensmile, flagged).** `praat-parselmouth` is GPL-3.0-or-later in its own env.
  The `opensmile` wheel's license file is the audEERING Research License (`LicenseRef-audEERING-Research`, in the
  non-commercial group; `commercial_use: no`), recorded by a policy `overrides` entry over the package classifier,
  which reads MIT; a policy that refuses the id refuses the backend at plan time. The GPL and research allowances are
  `env-lock/praat` and `env-lock/opensmile` only. `praat` is the default backend; the reference lists each backend's
  env license, commercial use and copyleft.
