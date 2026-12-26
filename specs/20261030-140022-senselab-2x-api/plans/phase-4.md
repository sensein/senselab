# senselab 2.x Phase 4 Implementation Plan: pipelines, datasets, signals

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Compose declared tasks into nestable pipelines with routing, loops and typed absence, run them over any
dataset through dataset profiles, and port the audio use cases onto them, so that:
- `sl.Pipeline` builds a `graph@2.0` document (ports, nesting, `map`/`gather`, `over=`, ordered-case routes, loops,
  `Absent`) that compiles to a pydra workflow and runs on the warm pool exactly as a single task does;
- one loader reads run configs, dataset profiles and execution profiles as `name:version` layers;
- datasets are full BIDS trees or in-memory mappings, with every dataset fact in a dataset profile;
- the generic `sl.signal` tier runs unchanged on audio and on accelerometry;
- explore_conversation, health_measurements, audio_analysis, triage's measurement tasks and one cross-modal pipeline
  run as 2.x pipelines, and backends share environments by the computed grouping (P-24);
- duplicate tasks, and variants written as separate functions that differ only by model, backend or parameters, are
  merged into one task with typed parameters, each merge proven by parity at every former variant's configuration
  (P-37's consolidation inventory, emptied by Phase 5's exit).

**Architecture:**
- **pydra does the graph work.** senselab already drives pydra's `GraphRunner` and runs jobs on its `WarmPool`
  (execution.md amendments route-B S1b..S4). Phase 4 compiles the new constructs onto what pydra
  `integration/senselab-r3` provides (all verified at `d8fdeaa5`): nested workflows; `when=`/`unless=` gates and
  `select(n)` for routes; `workflow.loop` (a runtime while-loop) for loops; `Absent` with `propagate`/`accept`/`drop`/
  `fill`; split over upstream outputs with partial state; `plan()` for node states; `batched=` with a probed batch;
  `workers_per_device`. Where senselab needs something pydra lacks, the plan names a pydra follow-up (§ pydra
  follow-ups), not a senselab workaround.
- **Every edge keys on content, under a named identity policy** (owner decisions 9, 14, 15). An input's identity is
  the content identity of its value (`kernel/identity.content_identity`, the rule `bind_input` applies to a graph
  input today), taken at the precision the policy in force declares for its type; candidates found under that key are
  confirmed by the type's registered comparison (the confirm, in the store's reuse verdict on the lease holder). A value near a quantisation boundary may
  miss and rerun; it never wrongly hits. Policies (`bytes`, `close`, user-registered) are chosen in config or the
  API, are part of every key and are recorded in provenance. pydra splits over list outputs and names elements; its
  own digest never enters a senselab key (Tasks 4b-1..4b-3, 4c, ADR-002). Keys below a node not yet run are unknown at plan
  time, so `plan()` and `explain` report those nodes `deferred`.
- **The kernel gains data, not behaviour:** `Absent` with its cause class, `graph@2.0`, the `Pipeline` builder (it only
  builds a `Graph`), `DatasetProfile`, `Accelerometry`, `Video`. It still does no I/O (ADR-009).
- **The runtime gains** the compiler for the new constructs (`runtime/execution/runner.py`), the merged loader
  (`runtime/layers.py`), the dataset adapters, the series reader and the env-group resolution.
- **Every task is namespaced** (`audio.*`, `text.*`, `signal.*`, `labels.*`, `multimodal.*`; owner decision 10).
  Pipelines are builder modules under `senselab.pipelines`.

**Tech stack:** as Phase 3; pydra `integration/senselab-r3` at `d8fdeaa5` (Task 0); scipy for `sl.signal`; new
isolated envs for NeMo, Qwen3-ASR, TensorFlow (YAMNet), parselmouth, openSMILE and PyAV.

**Spec:** `design.md` §4.1, §4.5, §4.6, §4.11, §4.15, §6.1, §6.2 (Phase 4 and its exit), §6.4; ADR-001, 002, 005,
006, 009, 010 (as amended); `execution.md` (amendments route-B S1b..S4); `route-b.md`; `roadmap.md`;
`migration-ledger.md`; `use-cases.md` §1, §4, §5.2; `user-scenarios.md` UX-11, UX-26; `principles.md`;
`engineering.md` (P-27..P-40); `rulings.md`; `review-register.md` rows scheduled below; `plans/phase-3.md` rulings
P3-1..P3-52, which bind here unless a P4 ruling supersedes one; the architect pre-flight of this plan (2026-11-28),
whose blocking and important findings this revision resolves.

**Placeholders.** `$SENSELAB_2X_IMPL` the code worktree, `$SENSELAB_2X_SPEC` the spec worktree, `$PYDRA_EXT` the pydra
worktree, `$SCRATCH` the cluster scratch root, `$CPU_PARTITION`, `$GPU_PARTITION` (typed H100), `$SHARED_HF_HOME`,
`$B2AI_BIDS_ROOT` the controlled B2AI BIDS tree on the cluster, `$B2AI_PROFILE` the B2AI dataset profile file supplied
by b2aiprep, `T` the pinned SHA of the 1.x triage stack top (Task 1). No identifier, user name or personal path is
written into code, data or specs (P-28).

**Branches** (P-27). Code: `2x/phase-4`, cut from `2.x` after Task 0 merges, → `2.x`. Spec: `2x/phase-4-spec` → `2.x`
(this plan, ADR amendments, register rows, ledger, `consolidation.md`, `STATE.md`). Provisional 1.x reference:
`2x/alpha-stack-ref` (Task 1; never merged into `2.x`). pydra follow-ups: per-PR branches in `$PYDRA_EXT` onto
`integration/senselab-r3`.

## Global Constraints

- **Interpreters are uv-managed only:** `--python-preference only-managed` and a named version on every
  interpreter-selecting `uv venv`, in senselab and in pydra work.
- **Default Python is 3.13** (owner items 54, 55); 3.11-3.14 nightly and on a `full-matrix` label.
- **No backwards compatibility** (P-14): `graph@1.0`, the four bare task names and every retired profile format are
  refused with a typed error naming the replacement; no shims, aliases or readers of old formats.
- **One implementation per behaviour** (P-37, P-32): one graph compiler, one profile loader, one Absent type, one BIDS
  parser, one reuse walker, and one task per behaviour as `consolidation.md` (Task 1b) groups them. A port implements a
  group's single replacement, never a member. A variant is a typed parameter, a backend or a profile. A replacement
  never calls another task (a composition is a pipeline), and a parameter that only reshapes a model's output is its
  own task, so changing it never reruns the model. A former member's hard-coded constants become documented settings:
  `Params` defaults or `data/` values with derivations (P-17).
- **One identity rule** (ADR-002 as amended in Task 4b-2): every input keys on its content identity under the identity
  policy in force (`bytes`, `close` or user-registered, chosen in config or the API; the key carries the policy slice
  of the job's input types); the confirm (never `VERIFY`, which stays verify sampling) checks a candidate's inputs;
  candidates are confirmed by the type's registered comparison; a type without one uses exact canonical bytes.
- **Rationale lives in specs** (P-21, P-31): docstrings say what and how; no register, round or ruling id outside
  `specs/`.
- **Thresholds and budgets are data with a derivation** (P-17): grids, windows, peak profiles, QC bounds, fitted
  thresholds. A value fitted on one dataset lives in that dataset's profile, never in a packaged default.
- **Dataset knowledge only in dataset profiles and adapters** (P-12): task and pipeline code reads dataset facts only
  through declared profile slices and the bound `protocol` view; Task 8's check enforces it structurally.
- **Agreement is a standard comparison** (P2-95): hash equality, exact equality or `isclose` under run-config
  thresholds. Parity runs against the 1.x reference merged by Task 1 (P-39), or, for the triage area, against the
  provisional mark `T`; every parity evidence line names the mark it ran against.
- **Ports rewrite; they do not move** (ADR-009, P3-31): a 1.x module whose 1.x importers stay (triage's decision layer,
  tutorials, scripts, other 1.x tasks) is not `git mv`'d; its replacement is written in `packages/` and the ledger
  names the source module and mark. A module is moved only when every importer has moved; at planning none in Phase 4
  qualifies.
- **Licenses are transparent and the user's policy decides** (P-23); every new backend and env carries its license
  record in the PR that adds it (GPL parselmouth, audEERING openSMILE and NVIDIA model licenses included).
- **Weights pinned by commit** (P-4, P-16); every new catalogue entry has a 40-hex revision.
- **A backend submitted through the batched class has a passing batch-invariance run** (Task 0b's generated test, on
  its own env, ORCD H100); without one it goes through the unbatched class.
- **Order of work in every task** (P2-34): implement and run the local tests → review and compact by the named
  reviewer (a different model and context, P-40) → commit and push; CI green → ORCD at that SHA. Evidence is cited
  `<sha> <job id> <summary line>`.
- **GitHub CI is the quick gate:** `detect`, `pre-commit`, `core-only`, `core-pydra`, `senselab-lean`, `core-limits`,
  `source-digests`, `pr-models`, `core-env`, `licenses`, `worker-floor`. Pipeline tests walk a plan, so they run in
  `core-pydra`. CI is not the exit's heavy evidence (owner decision 13); that is an ORCD run at the head.
- **Local machine** (P-29): logic, contract and bounded model-free limits only, `uv run --no-sync`, scoped to the
  changed files, serial, never `pytest -n auto`, never `uv sync`, no new venvs, no model or dataset downloads.
- **ORCD** (P2-33): every model, backend env, GPU, Slurm, multi-node and dataset run; an agent submits from a pinned
  SHA and the main thread holds the wait. H100 by default; A100 only as overflow.
- **Tiers** (`testing.md`): exactly one of `logic`, `contract`, `limits`, `env`, `usecase`. A pipeline run on public
  data is `usecase` (it populates the tier R-265 found empty). Measured times are recorded evidence, never asserted.
- **Commits** (P-27): one per unit of work; each task's last code commit has green CI and records the implementer and
  reviewer models.

### ORCD job shape (every `orcd` step)

- **Before every `sbatch`:** the `orcd-remote` skill's submit plan (`--plan`): earliest realistic start, typed GPU,
  healthy nodes, allocation guard. No node-name exclusions.
- **Checkout:** a fresh clone from GitHub per campaign at the pushed SHA (`$SCRATCH/senselab-2x/<sha>/`), never reset
  while jobs run from it; `git log origin/2x/phase-4..HEAD` empty before `sbatch`.
- **CPU:** `#SBATCH -p $CPU_PARTITION -c 8 --mem=32G -t 02:00:00`.
- **GPU:** `#SBATCH -p $GPU_PARTITION --gres=gpu:h100:1 -c 8 --mem=64G -t 04:00:00`.
- **Environment:** `PATH="$HOME/.local/bin:$PATH"`; `LD_LIBRARY_PATH="$HOME/ffmpeg/lib:${LD_LIBRARY_PATH:-}"`;
  `HF_HOME=$SHARED_HF_HOME`; `HF_TOKEN` from the user's token file; `SENSELAB_RUN_ID=slurm-$SLURM_JOB_ID`;
  `SENSELAB_CACHE=$SCRATCH/senselab-2x-cache`; `UV_CACHE_DIR=$SCRATCH/uv-cache`; execution profile `orcd` (a site
  file, P-42).
- **Steps:** `benchmarks/exit/orcd/step-prepare.sh` fills the shared uv cache; `step-tier.sh` runs a tier, serial, each
  test bounded (120 s CPU, 300 s GPU).
- **Evidence:** `COMPLETED` is not evidence: check elapsed time, grep the summary line, record `<sha> <job id>
  <summary>`. A step that measures a property names the number it must show before it runs. Timing counts only from
  an idle node.

## Review Focus

1. **A resumed run takes the branch and the rounds it took.** A route's gates and a loop's `until` are stored results;
   a resume with one plan hash re-executes neither, and a changed predicate implementation is a new plan hash, not a
   silent re-route. Pinned in Task 6b (`test_resume_takes_recorded_branch`) and Task 6c
   (`test_resume_replays_loop_rounds_from_store`).
2. **Environment-caused absence is never served from the store.** An `Absent` of class `environment` is recomputed on
   resume and the recomputed result replaces it; a content one (`unfitted`, `not-routed`, `no-speech`) is served.
   Pinned in Task 2 (`test_environment_absent_never_served`, `test_recompute_commits_over_unserved_environment_entry`)
   and Task 6a (`test_environment_absent_recomputed_on_resume`).
3. **A dataset profile change re-plans only what reads it.** Changing a fitted threshold, a sidecar mapping or one task
   protocol entry changes the keys of the nodes that read that slice, field or protocol and no other. Pinned in Task 8
   (`test_threshold_change_rekeys_only_its_readers`, `test_protocol_entry_change_rekeys_only_that_tasks_records`).
4. **A real BIDS tree is read as stated.** Every file of a requested extension is a record or counted as ignored with a
   reason; directory and filename entities agree; derivatives never become raw records. Pinned in Task 9
   (`test_every_requested_file_is_record_or_ignored`, `test_derivatives_never_raw_records`).
5. **A nested or mapped pipeline keys per element.** A pipeline used as a node gives each inner node the key it has when
   run alone on the same inputs, and a nested pipeline mapped over records or segments has a distinct checksum per
   element; an element keys as the same value does as a graph input. Pinned in Task 4c
   (`test_element_identity_equals_graph_input_identity`), Task 5 (`test_nested_node_keys_equal_standalone`,
   `test_mapped_nested_pipeline_elements_have_distinct_checksums`) and Task 31 Step 3.
6. **A merge silently changes one variant's defaults.** A member called with its old arguments must give its old
   outputs; a default that differs from a member's former default is listed in that group's row and passed explicitly
   in the member's parity configuration. Pinned in every merge task by `test_member_<name>_parity` (one per former
   member, at its recorded configuration) and `test_defaults_declared_per_member` (Task 1b's `members.yaml` against
   the merged task's `Params` defaults).
7. **A backend that is not batch-invariant is batched.** The probed batch size is not in the key and changes call by
   call, so a variant output would make what is stored depend on scheduling. Pinned by Task 0b's generated
   `test_batch_invariant_<backend>` (outputs at size 1 and each probed size equal under run-config thresholds), required
   in every backend task (13, 14, 16, 17, 18, 19, 27d, 29b).
8. **A near-equal value never wrongly hits, and a policy never serves a stricter one.** Content keys quantise at a
   type's precision and confirm by comparison, so a boundary value misses and reruns, a value under the right key that
   fails the comparison is skipped and reruns, and a `close` result never serves a `bytes` lookup. Pinned in Task 4b-3
   (`test_boundary_value_misses_never_wrong_hit`, `test_bytes_policy_never_served_close_result`,
   `test_float_output_within_tolerance_reuses_downstream`).

## File Structure

```
packages/senselab-core/src/senselab_core/
  kernel/absent.py                 # Absent, AbsentClass, AbsentMode (absent@1.0)               Task 2
  kernel/graph.py                  # graph@2.0: node kinds task|pipeline|route|loop, over=      Task 3
  kernel/pipeline.py               # Pipeline builder, Composable protocol, listing()           Task 4
  kernel/declare.py                # TaskSpec.absent, backend capabilities, slice kinds         Tasks 1b, 2, 8
  kernel/dataset.py                # Dataset.groups(), Dataset.layers(), IgnoredReason           Task 9
  kernel/dataset_profile.py        # DatasetProfile (dataset-profile@1.0), TaskProtocol, views   Task 8
  kernel/signals.py                # Accelerometry(Recording)                                    Task 10
  kernel/media.py                  # Video (a stamped container; frames not decoded)             Task 29b
  runtime/layers.py                # load_profile(): the one loader for run, dataset, execution  Task 7
  runtime/profiles.py, call.py     # ExecutionProfile and RunConfigFile read through layers.py   Task 7
  runtime/planner.py               # plans pipelines; unfitted slices become constant Absents    Tasks 5, 6a, 8
  runtime/bids.py, datasets.py     # full BIDS, frames, HF datasets, mappings                    Task 9
  runtime/series_io.py, stamping.py # open_series(); one stamping implementation                 Task 10
  kernel/identity.py               # content_identity, IdentityPolicy, canonical forms          Task 4b-1
  runtime/identity_policies.py, data/identity_policies.yaml, data/comparison.yaml  # bytes, close  Tasks 4b-1, 4b-3
  runtime/keys.py                  # policy slice in the key, lookup_keys                        Tasks 4b-2, 4b-3
  runtime/execution/executor.py    # ResultRef port/element identities, scalars, entry_key, UpstreamRef.item  Tasks 4b-2, 4c
  runtime/execution/portable.py    # inputs context section, the confirm, cross-policy reads     Tasks 4b-2, 4b-3
  runtime/execution/fragments.py, outputs.py   # element-keyed jobs, one-element read            Task 4c
  runtime/execution/hashing.py     # pydra serializers yielding content identities              Task 4c
  runtime/servable.py              # Servable.CONFIRM                                            Task 4b-3
  benchmarks/identity/noise.py     # cross-hardware noise per type                               Task 4b-3
  runtime/execution/runner.py      # compile_plan(): elements, collect, nesting, groups, routes, loops  Tasks 4b-2, 4c, 5, 6a-6c
  runtime/execution/absence.py     # kernel Absent <-> pydra Absent; reuse rule for absence      Tasks 2, 6a
  runtime/execution/warm.py        # batched WorkerCall, workers_per_device                      Task 0b
  runtime/explain.py, plan_reads.py # one reuse walker over pydra plan() and the store           Task 5
  runtime/envs.py                  # a backend's env resolves to its group                       Task 12c
  testing/contracts.py             # generated batch-invariance test                             Task 0b
packages/senselab/src/senselab/
  __init__.py                      # sl.Pipeline, sl.validate(pipeline|graph|json), sl.Dataset.*
  _api/declarations.py             # audio.speech_to_text, audio.diarize, audio.embeddings, text.pii_spans  Task 1b
  signal/{channels,filter,rescale,crop,place}.py                                               Task 11a
  signal/envelope.py                                                                           Task 11b
  signal/{windows,spectrum}.py                                                                 Task 11c
  signal/{activity,spans,qc,summarize}.py                                                      Task 12a
  signal/{synchronize,impute,regularize,peaks}.py, signal/data/peak_profiles/                  Task 12b
  labels/{membership,ontology,protocol}.py                                                     Tasks 16, 28
  audio/tasks/voice_features/      # praat and opensmile backends                                Task 13
  audio/tasks/embeddings/          # speechbrain (moved in 1b), transformers (Task 14)          Tasks 1b, 14
  audio/tasks/classify/            # transformers (AST, emotion models), yamnet                  Task 16
  audio/tasks/enhancement/, forced_alignment/                                                  Tasks 17, 19
  audio/tasks/speaker_diarization/sortformer*, speech_to_text/{canary_qwen,qwen_asr}*          Tasks 18, 19
  audio/tasks/{word_consensus,background_floor,speaker_enrollment}/                            Tasks 20a-20c
  audio/tasks/uncertainty/         # per-axis votes, the fold                                    Tasks 21, 22a
  audio/tasks/triage/              # triage measurement tasks                                    Tasks 25a-27d
  audio/tasks/redact/                                                                          Task 29a
  multimodal/demux.py                                                                          Task 29b
  pipelines/{explore_conversation,health_measurements,voice_activity,audio_analysis,adaptive,
             voice_measurements,speech_pii}.py                                                 Tasks 15, 19b, 22b, 23, 28, 29c
  data/catalogue.yaml, env_licenses.yaml, env_locks/, env_grouping.yaml
packages/*/tests/...               # mirrors the above
packages/senselab/tests/consolidation/members.yaml  # each former member's configuration and source digest  Task 1b
packages/senselab-core/tests/lint/{consolidation_inventory,dataset_coupling}_test.py           Tasks 1b, 8
tests/fixtures/profiles/{adult-speech-fixture,synthetic-cohort}/   # neutral dataset profiles   Task 24
specs/.../consolidation.md         # the task-level consolidation inventory (spec branch)        Task 1b
scripts/check_dataset_coupling.py  # P-12 structural check and deny-list                         Task 8
benchmarks/manifests/accelerometry.yaml   # the public accelerometry recording                   Task 10
```

**Execution order** (dependencies are authoritative): 0 → 1 → 1b (Steps 1-4) · 0 → 7 → 0b · 2 → 3 → 1b Step 5 · 3 →
4 → 4b-1 → 4b-2 (also 7) → 4c → 5 → 6a → 6b → 6c · 4b-2 → 4b-3 (before 15) · 7 → 8 → 9, 10 · 10 → 11a → 11b → 11c → 12a → 12b · 12c (after 0b, before any new env) ·
13 (1b, 12c), 14 (1b, 11c, 12c) → 15 (5, 9, 11a, 12a) · 16, 17, 18, 19 (0b, 1b, 12c) · 19b (5, 12a) · 20a, 20b (12a),
20c (14) → 21 (19b) → 22a → 22b (5, 14, 16, 17, 18, 19) → 23 (6c) · 24 (8, 1) → 25a (12b, 20b) → 25b → 26a (20a) → 26b
→ 27a (13, 17) → 27b → 27c (16, 17) → 27d → 28 (6b) · 29a (1b) → 29b (12c) → 29c (5, 6a) · 30 (13-19, 29b) · 31 → 32
→ 33 → 34. Nothing in the order waits on an unmerged 1.x PR.

---

### Task 0: Land the pydra repin (#662) and the warm-pool measurements

**Model:** opus implements (the PR's author continues); fresh opus reviews. **Tier:** contract, ORCD. **Implements:**
route-b.md §5 (the pin moves with every integration merge); R-233, R-235, R-264 re-measured on the warm pool.
**Depends on:** nothing.

PR #662 repins senselab to pydra `integration/senselab-r3` @`d8fdeaa5` (which carries the E16 fix) and declares
pydra's protocol members.

- [ ] **Step 1:** the pin is `[tool.uv.sources] pydra = { git = "https://github.com/nipype/pydra", rev = "d8fdeaa5…" }`
  (the full 40-hex SHA), with `uv lock` and `env_licenses.yaml`; delete what the repin makes unnecessary, each removal
  with the test that fails when its reason is gone (route-b.md §5). `digest_contract_test` passes unchanged, or the PR
  bumps the affected tags.
- [ ] **Step 2:** CI green at the head, `core-pydra` included.
- [ ] **Step 3 (ORCD, CPU and H100):** full packages suite, every tier, serial; env builds for every shipped lock.
  Must show: every populated tier passes, 0 env build failures.
- [ ] **Step 4 (ORCD, H100):** `benchmarks/exit/orcd/step-batch.sh` (from #662): per-item time of the speechbrain
  embeddings worker at request sizes 1, 4, 16, 64 and under pydra's `probe_batch`; every output equal to the record's
  size-1 output under the run-config thresholds. Record the table in `execution.md` amendment "route-B S4".
- [ ] **Step 5 (ORCD, CPU, same campaign):** `fake.echo` and `signal.resample` at 10² and 10⁴ items on the warm pool,
  recording the polls and waits of each warm call and the time it spends outside its own work (R-233), each pool
  worker's peak RSS (R-235) and per-item time for items of 1 and 8 jobs (R-264). Must show, for each row to close: each
  of 10² calls claimed and reported within the polls the backoff schedules, no wait longer than its step or its listing
  cost asks, the seconds reported only (R-233, #844); peak RSS at 10⁴ within 1.2× of 10² (R-235); per-job slope below
  the per-item spread (R-264). A row that fails becomes pydra follow-up F7, F8 or F9 with the numbers.
- [ ] **Step 6:** mark #662 ready; merge `--no-ff` into `2.x`; cut `2x/phase-4` from that head. Spec commit on
  `2x/phase-4-spec`: register rows R-233, R-235, R-264 closed or re-pointed with `<sha> <job id>`; `STATE.md` log line.

### Task 1: P-39 reconciliation and the provisional triage reference

**Model:** sonnet implements; haiku verifies each ledger line against `git log`. **Tier:** none (merge, spec).
**Implements:** P-39; owner decision 2 (no hard wait on the 1.x triage stack); the owner request on open 1.x work.
**Depends on:** Task 0. Repeated before Tasks 15 and 24, whenever a PR in § Open 1.x work merges, and in Task 31.

- [ ] **Step 1:** `git fetch origin alpha`; merge `origin/alpha` into `2x/phase-4` (`src/` takes `alpha`'s side; the
  2.x `uv.lock` and workflows keep 2.x's side). Record the merged head as each ledger row's mark.
- [ ] **Step 2:** for every commit since `c4bb902b` under `src`, `scripts`, `tutorials`, add a ledger line
  `<commit> → <2.x handling>` naming the Phase 4 task that carries it, or "none, not ported" with the reason.
- [ ] **Step 3 (provisional reference):** `T` is #642's head SHA, recorded in the ledger (it carries every stack PR's
  `src/` and #639's removals; the stack lacks only spec commits on #607's head). Create `2x/alpha-stack-ref` from the
  merged head plus `T`; it is never merged into `2.x`. The ledger's triage row gets the provisional mark `T`. Tasks 1b,
  8, 13, 16, 20a-20c, 24-29a take triage-member parity against `T`; every parity evidence line names its mark and the
  lock the 1.x reference ran under (Step 1 keeps the 2.x `uv.lock`).
- [ ] **Step 4 (on a stack merge, repeatable):** when the stack merges into `alpha`, redo Step 1, diff `T` against the
  merged head under `audio/workflows/triage/` and `scripts/`, and rerun the parity step of each task whose members'
  source digests (`members.yaml`) changed; set the triage mark to the merged head. This step is never on the exit's
  critical path: until it runs, evidence names `T`.
- [ ] **Step 5:** update the ledger's "Open 1.x work" section to the current PR states; commit `chore(2x): P-39
  reconciliation at Phase 4 start` (code) and the ledger commit (spec); push.

### Task 1b: The task consolidation inventory, the classification, and the namespace

**Model:** opus builds the inventory and classification (judgement) and the rename commit; two haiku verifiers, each on
a disjoint half, check every member's file:line and every "distinct" verdict; fresh opus reviews the rename. **Tier:**
none (spec), then logic and contract. **Implements:** P-37, P-31, P-32, P-17, design §6.1; ledger "Moving a use case"
(classification of audio_analysis and triage); owner decisions 6, 8, 10. **Depends on:** Task 1. Every later port and
merge task reads its output.

**Files:** create `specs/20261030-140022-senselab-2x-api/consolidation.md` (design §6.1's table keeps the
infrastructure rows and links here for tasks), `packages/senselab/tests/consolidation/members.yaml`,
`packages/senselab-core/src/senselab_core/testing/consolidation.py`,
`packages/senselab-core/tests/lint/consolidation_inventory_test.py`; modify `packages/senselab/src/senselab/_api/
declarations.py`, `audio/tasks/speaker_embeddings/` → `audio/tasks/embeddings/`, the generated API, catalogue,
`describe` output, metrics callers, tests.

- [ ] **Step 1 (spec, read-only scan):** inventory every declared 2.x task and every public task function of the 1.x
  areas Phase 4 ports: `src/senselab/audio/tasks/*` at the Task 1 mark, `audio/workflows/audio_analysis/` (81 files and
  `adaptive/`), `explore_conversation.py`, `health_measurements/`, and `audio/workflows/triage/` at `T`. Two members are
  one group when they compute the same output type from the same input type and differ only by model, backend,
  parameters, window, units or a constant. Start from § Consolidation groups; a candidate found distinct is kept with
  the reason. Group rules: a replacement never calls another task; a parameter that only reshapes a model's output is a
  separate task.
- [ ] **Step 2 (spec):** one row per group in `consolidation.md`: id, members (file:line each), the single replacement
  (task name and version), its `Params` and backends, each member's former defaults and constants and where each now
  lives, the identity consequence (a new task name or version re-keys every member; old entries are never served,
  P-14), the parity tests (`test_member_<name>_parity` per member), the owning task, status. Also recorded: future
  time-series foundation-model embeddings will be backends of `audio.embeddings`' sibling `signal.embeddings`, not of
  `audio.embeddings` (owner decision 6), so C-1 is not re-keyed for them.
- [ ] **Step 3 (spec):** the classification tables in `migration-ledger.md`: every audio_analysis module and every
  triage module at `T` classed `task` (naming its C-n group when a member), `pipeline`, `plot` (not ported in Phase 4:
  plots, `labelstudio.py`, `layout.py`, the review page), `drop` (superseded by the 2.x runtime: `io.py`, `keys.py`,
  `stage_io.py`, `stage_context.py`, `run_config.py`, caches) or `decision layer`, with its reason. The row groups that
  Tasks 21-22b and 25a-27d port are named here; a task whose rows differ from this plan's list is amended in the same
  spec commit.
- [ ] **Step 4:** `members.yaml`: per group, per member, the configuration that reproduces it (`task`, `params`,
  `backend`, `model`), the 1.x call it replaces, its reference mark and the sha256 of its source file at that mark.
- [ ] **Step 5 (one commit, owner decision 10 with C-1; runs once Task 3 has merged, before any Phase 4 parity run
  writes a store):** rename the four shipped tasks: `speech_to_text` →
  `audio.speech_to_text`, `diarize` → `audio.diarize`, `pii_spans` → `text.pii_spans`, `speaker_embeddings` →
  `audio.embeddings` with its final `Params` (`layers: Literal["output", "last", "all"] | tuple[int, ...] = "output"`,
  `pool: Literal["mean", "none"] = "mean"`, `window_s: float | None`, `hop_s: float | None`, the current speechbrain
  defaults kept) and per-backend capability declarations (`BackendSpec.supports: Mapping[str, tuple[object, ...]]`;
  speechbrain supports `layers=("output",)`; a plan with an unsupported value is refused naming the backend). The same
  commit bumps `signal.resample` to version 2 with its output declared `like="series"` (Task 3's type-preserving
  ports), so every re-key of a shipped task lands once. Tests:
  `test_bare_task_names_refused_naming_replacement`, `test_member_speaker_embeddings_parity` (Phase 3's recorded
  outputs at its parity configuration), `test_unsupported_layers_refused_at_plan`.
- [ ] **Step 6: Failing test, then implement:** `consolidation_inventory_test.py`:
  `test_every_open_group_names_an_owner_task`, `test_closed_group_members_absent_from_registry`,
  `test_open_group_count_never_increases`, `test_member_source_digest_matches_reference` (a changed member source
  reopens its group). Run `uv run --no-sync pytest packages/senselab-core/tests/lint/consolidation_inventory_test.py
  packages/senselab/tests/api_test.py -m "logic or contract"`.
- [ ] **Step 7:** review, compact, commit the spec on `2x/phase-4-spec` and the code on `2x/phase-4`; push; CI green.
  design §6.1 amendment: task rows live in `consolidation.md`.

### Task 2: `Absent` and its cause class (I-6)

**Model:** sonnet implements; opus reviews (identity). **Tier:** logic, contract. **Implements:** design §4.5
(Absence), I-6, H-4; ADR-006 row. **Depends on:** Task 0.

**Files:** create `kernel/absent.py`, `runtime/execution/absence.py`, `runtime/data/absent_causes.yaml`; modify
`kernel/declare.py`, `kernel/formats.py`, `runtime/execution/portable.py`, `runtime/execution/outputs.py`,
`senselab_worker/codec.py`; tests `kernel/absent_test.py`, `runtime/execution/absence_test.py`.

**Interfaces:**
- `AbsentClass = Literal["content", "environment"]`; `AbsentMode = Literal["propagate", "accept", "drop", "fill"]`.
- `Absent(Formatted)`: `format = "absent@1.0"`, `cause_class: AbsentClass`, `cause: NonEmptyStr` (vocabulary in
  `absent_causes.yaml`: `unfitted`, `not-routed`, `no-speech`, `out-of-protocol` are content; `awaiting-review`,
  `resource-unavailable` are environment), `source: str | None` (provenance only, excluded from the digest).
  Registered in `DIGEST_TAGS`.
- `TaskSpec.absent: Mapping[str, AbsentMode]`, one entry per input port that is not `propagate`; declared as
  `@task(..., absent={"port": "accept"})`; a `fill` mode names its fill value in the task's `Params`.
- `absence.to_pydra(a) -> pydra.engine.absent.Absent` with cause `"<class>:<cause>"`; `from_pydra(p) -> Absent`;
  pydra's `not-routed` is content class.
- The reuse rule never serves an entry any of whose outputs holds an `environment` Absent.

- [ ] **Step 1: Failing tests:** `test_absent_digest_ignores_source`, `test_unknown_cause_refused_naming_vocabulary`,
  `test_absent_round_trips_wire_and_pydra`, `test_environment_absent_never_served`, `test_content_absent_served`,
  `test_fill_mode_requires_fill_param`, `test_recompute_commits_over_unserved_environment_entry` (the entry pydra wrote
  and senselab refuses is replaced by the recomputed result; if pydra keeps the first writer, this test fails and F1
  blocks this task).
- [ ] **Step 2: Implement; run** `uv run --no-sync pytest packages/senselab-core/tests/kernel/absent_test.py packages/senselab-core/tests/runtime/execution/absence_test.py -m "logic or contract"`.
- [ ] **Step 3:** review, compact, commit `feat(core): typed Absent with a cause class`; push; CI green. Spec: ADR-006
  row `absent@1.0`.

### Task 3: `graph@2.0`: nesting, ordered-case routes, loops, `over=`, element fan-out

**Model:** opus implements (kernel format); fresh opus reviews; fable architecture review of the format only.
**Tier:** logic, contract. **Implements:** design §4.5, ADR-001 (amendment), P-9; owner decisions 11, 12. **Depends
on:** Task 2.

**Files:** modify `kernel/graph.py`, `kernel/formats.py` (`GRAPH_FORMAT = "graph@2.0"`),
`runtime/data/graph@2.0.schema.json` (regenerated by `scripts/generate_graph_schema.py`; `graph@1.0.schema.json`
deleted); tests `kernel/graph_test.py`.

**Interfaces:**
- `Node.kind: Literal["task", "pipeline", "route", "loop"] = "task"`.
  - `pipeline`: `graph: Graph` inline.
  - `route`: `cases: tuple[RouteCase, ...]` (≥ 1; `RouteCase{when: PortRef (a bool output), graph: Graph}`, first true
    case wins), `otherwise: Graph | None`; every case and `otherwise` declare the same output names and types; with no
    `otherwise`, no true case gives `Absent(content, not-routed)` outputs.
  - `loop`: `body: Graph`, `until: PortName` (a body output typed `bool`), `carry: Mapping[PortName, PortName]` (body
    input ← previous round's body output), `max_rounds: int | None` (≥ 1, a safety stop); outputs are the body's plus
    `rounds: int`, `converged: bool`, `stopped: Literal["until", "max-rounds", "cycle", "absent"]` (pydra's reason).
- **Fan-in:** `Edge.kind` gains `collect`: several edges into one `list[T]` input port, each with `position: int`
  (distinct, dense from 0); the port's value is the sources in position order; its input identity is `gather_identity`
  over the sources' port identities in that order. `Graph._check_structure` allows several edges into a port only when
  all are `collect`.
- **Type-preserving outputs:** a `TaskSpec` output may declare `like="<input port>"` (or `list[like]`): its port type
  in a graph is the concrete type wired into that input, resolved by `validate`; the worker returns the input's class.
  So `signal.resample` of an `Audio` feeds an `Audio` port.
- `Node.over: str | None`: a dataset grouping key; the node runs once per group, its record-bound inputs gathered per
  group in record order.
- `Graph.input_absent: Mapping[PortName, AbsentMode]` (default `propagate`).
- A `map` over a node's `list[T]` output is allowed (a split over an upstream output); `nested_fan_out` remains only
  for a `map` that would split a node twice over one source.
- New issue codes: `route_outputs_differ`, `until_not_bool`, `carry_unknown_port`, `unknown_grouping_key` (checked at
  plan time against the dataset's entities).
- `graph_digest` covers nested graphs; node ids are unique per level; a nested node's path id is `<outer>/<inner>`.

- [ ] **Step 1: Failing tests:** `test_graph_1_refused_naming_migration`, `test_nested_graph_round_trips_lossless`,
  `test_route_cases_must_declare_equal_outputs`, `test_route_first_true_case_order_is_kept`,
  `test_loop_until_must_be_bool_output`, `test_loop_carry_names_ports`, `test_map_over_list_output_validates`,
  `test_nested_digest_changes_with_inner_params`, `test_schema_validates_every_example`, `test_collect_orders_by_position`,
  `test_collect_identity_changes_with_order`, `test_two_plain_edges_into_one_port_refused`,
  `test_resample_of_audio_feeds_audio_port`, `test_crop_of_audio_maps_into_speech_to_text` (fake declarations),
  `test_loop_stopped_is_a_reason`.
- [ ] **Step 2: Implement; run** `uv run --no-sync pytest packages/senselab-core/tests/kernel/graph_test.py -m "logic or contract"`.
- [ ] **Step 3:** review, compact, commit `feat(core): graph@2.0 with nesting, routes, loops and groups`; push; CI
  green. Spec: ADR-001 amendment (routes are ordered cases compiled to `when=` and `select(n)`, two-way is the two-case
  form; loops are pydra's `workflow.loop` and senselab's requirements of them are § Loop requirements; `over`; element
  fan-out; `collect`; `like=`), ADR-006 row.

### Task 4: The `Pipeline` builder

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract. **Implements:** design §4.5 (example), P-9
(listing without running), ruling P4-1. **Depends on:** Task 3.

**Files:** create `kernel/pipeline.py`; modify `packages/senselab/src/senselab/__init__.py`, `_api/describe.py`,
`_api/facade.py`; tests `kernel/pipeline_test.py`, `packages/senselab/tests/facade_test.py`.

**Interfaces:**
- `Composable` (kernel protocol): `spec: TaskSpec`, `params: Params`, `backend_params`, `model: str | None`. Every
  `ConfiguredTask` and every `Pipeline` satisfies it.
- `Pipeline(name: str)`; `input(name: str, type: str) -> Port`; `add(node: Composable, *, id: str | None = None, over:
  str | None = None, **inputs: Port | Mapped | Gathered | list[Port]) -> NodeRef` (a `list[Port]` builds `collect`
  edges in list order); `map(port: Port) -> Mapped`; `gather(port: Port)
  -> Gathered`; `route(when: Port, then: "Pipeline", otherwise: "Pipeline | None" = None, **inputs) -> NodeRef` (the
  two-case form); `cases(*cases: tuple[Port, "Pipeline"], otherwise: "Pipeline | None" = None, **inputs) -> NodeRef`;
  `loop(body: "Pipeline", *, until: str, carry: Mapping[str, str], max_rounds: int | None = None, **inputs) -> NodeRef`;
  `output(**ports: Port) -> None`; `graph() -> Graph`; `Pipeline.from_graph(name, graph) -> Pipeline`; `listing() ->
  str`; `spec -> TaskSpec`.
- `NodeRef.out.<port>` returns a `Port`; an unknown port raises at the call with close-match suggestions.
- `sl.validate(target: Pipeline | Graph | str | Path) -> list[GraphIssue]`, no planning.

- [ ] **Step 1: Failing tests:** `test_design_example_builds_and_validates`, `test_pipeline_is_composable_node`,
  `test_from_graph_round_trips`, `test_list_into_item_port_without_map_is_type_error`, `test_unknown_port_suggests`,
  `test_listing_shows_each_level_without_running`, `test_route_is_two_case_form_of_cases`,
  `test_list_of_ports_builds_collect_edges`,
  `test_describe_lists_packaged_pipelines`.
- [ ] **Step 2: Implement; run** `uv run --no-sync pytest packages/senselab-core/tests/kernel/pipeline_test.py packages/senselab/tests/facade_test.py -m "logic or contract"`.
- [ ] **Step 3:** review, compact, commit `feat(core): Pipeline builder`; push; CI green.

### Task 4b-1: The identity kernel: content identity, identity policies, canonical forms

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract. **Implements:** owner decisions 14 and 15 (the
kernel half): per-type canonical forms at declared precision, registered comparisons, named identity policies; the
identity projection that P-14 needs. **Depends on:** Task 4.

**Files:** `kernel/identity.py`, `runtime/compare.py`, `runtime/data/comparison.yaml` (`comparison@1.1`),
`runtime/identity_policies.py`, `runtime/data/identity_policies.yaml` (`identity-policies@1.0`), `runtime/call.py`
(`bind_input` calls `content_identity`), `tests/lint/comparison_identity_test.py`; tests `kernel/identity_test.py`,
`runtime/identity_policies_test.py`.

**Interfaces:**
- `content_identity(value: object, entry: TypeIdentity | None = None) -> InputIdentity`: the rule `bind_input` applies
  today (`runtime/call.py:462-466`), moved to the kernel; with an entry, `content:` + sha256 of `canonical_form(value,
  entry)`. A decoded source keeps its byte identity under every policy (ADR-002 source rule).
- `exact_digest(value) -> str`: sha256 of the value's exact canonical bytes after the identity projection; recorded per
  input on every entry (Task 4b-2).
- `IdentityPolicy(Formatted)`, `format = "identity-policy@1.0"`: `name: str`, `types: Mapping[str, TypeIdentity]` (by
  kernel type `<name>@<major>`); a type without an entry is `canonical: "exact"`. `TypeIdentity(Frozen)`: `canonical:
  Literal["exact", "quantised", "sketch"]`, `precision: Mapping[str, Grid]` (field pattern → grid; the key),
  `sketch: str | None` (a registered per-type function name), `sketch_params: Mapping[str, int | float]`,
  `comparison: str | None` (a `comparison.yaml` type entry
  or a user-registered one; the confirm), `thresholds: Mapping[str, Threshold]` (the confirm's tolerances, kept apart
  from `precision`). `Grid(Frozen){step: float, relative: float}`.
- **Bucket rule, stated once:** for a float field the bucket of `x` is `floor(x / step)` while `|x| <= step / relative`,
  and the signed index `sign(x) · (S + floor(log(|x| · relative / step) / log(1 + relative)))` above it (`S` the seam
  index), so a mixed threshold keeps its relative bound; an integer field (e.g. `*_ns`) uses integer floor division by
  an integer step offset by half a step, so edges never sit on frame multiples; NaN is its own bucket; `-0.0` is `0.0`;
  indices are Python ints (no overflow). The canonical form holds bucket indices, not rounded floats.
- **`sketch`:** a registered per-type function returning a short tuple of numbers, then quantised by `precision`;
  structure fields (sample rate, channel count, sample count, dtype) are always kept exactly. Packaged: `recording@3`
  and `audio@3` sketch as per-channel block RMS in dB over `sketch_params.blocks` blocks plus the structure fields; the
  comparison stays the full per-sample one, so the confirm decides. `TypeIdentity.sketch_params: Mapping[str, int |
  float]` holds the sketch's parameters, is in the policy slice digest (a change re-keys) and has its derivation in
  `config-derivations.md`.
- **Identity projection:** `comparison@1.1` adds a per-type `identity_ignore: [<field pattern>, ...]`; `audio@3`,
  `recording@3`: `[identity, anchor.*]`. `canonical_form`, `exact_digest` and the confirm drop those fields; verify
  sampling and parity keep the full table. The lint requires every type with an `identity` leaf to list it.
- **Packaged policies** (names disjoint from `ReusePolicy`, owner decision 15 as renamed): `bytes` (every type
  `exact`) and `close` (per-type precisions from Task 4b-3's measurement; until 4b-3 lands, `close` is not shipped and
  the default is `bytes`). `register_identity_policy(policy)` and `register_comparison(type, rules)` (the
  `comparison.yaml` rule language) for user policies and types.
- **Registration checks:** a policy entry is refused when, for a type a loop carries (declared in the kernel's type
  registry), its canonical form is `sketch` or its precision is coarser than its comparison, because the L3 stop is
  pydra's checksum comparison with no senselab hook (pydra follow-up F13 only if such a type is needed). Twins are not
  a reason: senselab serves a twin only on equal exact inputs (Task 4b-2). `IdentityPolicy.expected_hit_rate(type,
  noise) -> float` reports `prod_i (1 - |d_i| / step_i)` from recorded noise.

- [ ] **Step 1: Failing tests:** `test_content_identity_equals_bind_input_rule`, `test_file_backed_identity_ignores_path`,
  `test_source_identity_is_bytes_under_every_policy`, `test_mixed_threshold_uses_relative_grid_above_the_seam`,
  `test_bucket_edges_not_on_frame_multiples`, `test_nan_and_negative_zero_canonical`, `test_large_value_bucket_no_overflow`,
  `test_sketch_keeps_structure_fields_exact`, `test_sketch_params_in_key_slice`,
  `test_close_audio_identity_ignores_bytes_identity_field`,
  `test_confirm_ignores_anchor` (two equal-sample elements at two spans compare equal),
  `test_type_without_comparison_uses_exact_bytes`, `test_coarse_policy_refused_for_carried_type`,
  `test_policy_reports_expected_hit_rate_per_type`, `test_identity_leaf_listed_in_identity_ignore` (lint).
- [ ] **Step 2: Implement; run** `uv run --no-sync pytest packages/senselab-core/tests/kernel/identity_test.py packages/senselab-core/tests/runtime/identity_policies_test.py packages/senselab-core/tests/lint/comparison_identity_test.py -m "logic or contract"`.
- [ ] **Step 3:** review, compact, commit `feat(core): identity kernel, policies and canonical forms`; push; CI green.
  Spec: ADR-006 rows `identity-policy@1.0`, `identity-policies@1.0`, `comparison@1.1`.

### Task 4b-2: Content keys on every edge, under `bytes`

**Model:** opus implements (keys, store); fable reviews (ADR-002). **Tier:** logic, contract (`core-pydra`).
**Implements:** owner decision 14 on every edge, under the `bytes` policy; the key slice; the entry address that holds
a rerun beside a refused candidate. **Depends on:** Tasks 4b-1, 7.

**What blocks it today (verified at `origin/2.x` `cb1a40f7`):** `runtime/execution/runner.py:243-244`
(`_NodeKey.identities`) keys a feed by `port_output_identity(key_digest, port)`, and nothing records an output's
content; a store address is `(checksum, context fingerprint)` and holds one entry (`store.py:1281-1333`), so two inputs
in one bucket could not both be stored.

**Files:** `runtime/keys.py`, `runtime/execution/runner.py` (`_NodeKey.identities`, `served_ref`),
`runtime/execution/executor.py` (`ResultRef.port_identities`, `ResultRef.entry_key`), `runtime/execution/portable.py`
(context sections, `ranked`), `senselab_worker/codec.py` (the worker writes port identities), `runtime/provenance.py`;
tests `runtime/execution/content_keys_test.py`, `runtime/keys_test.py`.

**Interfaces:**
- The worker writes, for every output port, its `content_identity` under the run's policy slice, into `ResultRef.port_identities`
  and into the entry's recorded `senselab` context section beside `output` (so a chase reads `context.json` only).
- `_NodeKey.identities` takes every input's identity from the source result's `port_identities` (a `collect` port is
  `gather_identity` over its sources' entries in position order); graph inputs take `content_identity` at bind time.
  `port_output_identity` is deleted.
- **The key slice:** the logical key's identity component is the digest of the `TypeIdentity` entries for the job's
  input port types (element and `collect` member types included); an all-`exact` slice is one constant with no policy
  name. So a job whose inputs are all sources or exact-form types has one key under every policy. The policy's name
  and full digest go to provenance only (`senselab:identityPolicy`, beside `senselab:reusePolicy`).
- **The entry address:** a new fingerprinted context section `inputs` holds the digest of the job's per-port exact
  digests. An entry's address is `(quantised key, execution context + inputs)`: equal exact inputs in one context are
  the own address (the existing one-`lstat` probe, served as today); a different input in the same bucket gets its own
  address. `ranked()` admits by the execution context with `inputs` removed and orders equal-`inputs` entries first.
- The recorded `senselab` section gains, per input port, the exact digest, the policy identity and the locator
  (`UpstreamRef` with item, or `source` for a graph input).
- `ResultRef.entry_key: Hex64`, the checksum the entry is stored under; equal to `key_digest` except on a cross-policy
  serve (Task 4b-3); `UpstreamRef.key_digest` is filled from it.
- Twins: senselab, not pydra, serves twins (`runner.py:517`, `:554`, `_Batch.served`). `_served(doc, twin=True)`
  serves the first job's entry only when the twin's exact `inputs` digest equals the first job's; otherwise it returns
  None and the job goes to the pool (`runner.py:587-611`), where Task 4b-3's confirm decides against the first job's
  committed entry (`SERVE`, or run and store at its own address).
- ADR-002 amendment: one identity rule, content under the identity policy; the key carries the policy slice of the
  job's input types; the entry address carries the exact inputs; twin sharing is by exact inputs; the identity policy
  decides the L3 stop only, so it can change which rounds run, not only reuse; keys below a node not yet run are unknown at plan time.

- [ ] **Step 1: Failing tests:** `test_every_result_records_port_identities`, `test_recomputed_equal_output_cuts_off_downstream`,
  `test_source_only_job_has_one_key_under_every_policy`, `test_policy_change_for_unread_type_does_not_rekey`,
  `test_policy_name_is_not_in_the_key`, `test_refused_candidate_rerun_is_stored_beside_it` (fake `close` entry),
  `test_second_lookup_of_refused_value_is_served_exact`, `test_twin_with_other_exact_digest_is_sent_to_the_pool`,
  `test_pydra_hash_change_does_not_rekey` (monkeypatched `hash_object`), `test_outputs_independent_of_input_anchor`
  (generated contract, fake tasks), `test_inputs_locators_recorded`.
- [ ] **Step 2: Implement; run** `uv run --no-sync pytest packages/senselab-core/tests/runtime/execution/content_keys_test.py packages/senselab-core/tests/runtime/keys_test.py -m "logic or contract"` (CI `core-pydra`).
- [ ] **Step 3:** review, compact, commit `feat(core): content keys on every edge`; push; CI green. Spec: ADR-002
  amendment; the store identity tag bumped (every key changes once; P-14).

### Task 4b-3: The `close` policy: measured precision, the confirm, cross-policy serving

**Model:** opus implements; fable reviews (ADR-010, store semantics). **Tier:** logic, contract, ORCD. **Implements:**
owner decisions 14 and 15 (non-exact policies, user policies, cross-policy serving); pydra follow-up F12. **Depends
on:** Task 4b-2. Lands before Task 15.

**Files:** `runtime/data/identity_policies.yaml` (`close`), `config-derivations.md`, `runtime/servable.py`
(`Servable.CONFIRM`), `runtime/execution/portable.py` (`SenselabReuse.verdict`, `serving`), `runtime/keys.py`
(`lookup_keys`), `runtime/execution/runner.py`, `runtime/provenance.py`, `benchmarks/identity/noise.py`; tests
`runtime/execution/confirm_test.py`, `runtime/execution/cross_policy_test.py`.

- [ ] **Step 0 (ORCD, H100 and a CPU partition):** `benchmarks/identity/noise.py` runs the Phase 3 fixtures through
  every shipped backend on both classes and records per-type, per-field noise `d_i` in `config-derivations.md`. Each
  packaged `close` precision is the smallest step with `prod_i (1 - |d_i| / step) >= F`, the floor written in the
  derivation; a type that no per-coordinate step brings above `F` (sample arrays) is `sketch`. Must show: every packaged
  type's expected hit rate at or above `F`.
- **The confirm** (named `confirm` everywhere; `VERIFY` keeps its one meaning, verify sampling): in
  `SenselabReuse.verdict`, after the license rule, an entry with equal `inputs` follows today's rule (`SERVE` or a
  sampled `VERIFY`); any other candidate under the key is confirmed by the type's comparison (`compare.py`, the policy's
  thresholds, the identity projection) between the current input value and the entry's recorded input, both read
  through their locators → `SERVE` or `SKIP` (never `REFUSE`). It runs only in the process holding the job's lease (the
  pool worker's `find`); the coordinator's `serving()` serves equal-`inputs` entries only and sends everything else to
  the pool. A recorded input that cannot be read is `SKIP`. `identity.max_candidates` (run config, with derivation)
  bounds candidates confirmed per lookup; beyond it the lookup is a miss.
- **A verify-sampled job that agrees** under the run's identity policy hands on the stored entry (`entry_key`, output
  identity, port identities) and records the fresh entry as evidence; on disagreement, or under `bytes`, the fresh one.
- **Cross-policy serving:** `lookup_keys(doc) -> tuple[LogicalKey, ...]`, the job's key and then its key under each
  `serve_from` policy, used by both lookup paths. On the worker path it needs pydra follow-up F12
  (`PortableStore.find(job, also=<checksums>)`, each alias ranked and read under its own checksum and shard); until F12
  merges, `serve_from` is honoured on the coordinator path only and the register row names F12. A result matched under
  a policy is never served to a stricter one (by key construction). Port identities under the serving run's policy are
  computed once by the serving process and written to a sidecar `port-identities/<output identity>/<slice digest>.json`.
- ADR-010 amendment: every execution and reuse records `senselab:identityPolicy` (name and digest); a confirmed reuse
  records `senselab:confirmedBy` with, per input port, the current exact digest, the entry's exact digest, the
  comparison, the thresholds and the entry address.

- [ ] **Step 1: Failing tests:** `test_float_output_within_tolerance_reuses_downstream` (once per packaged type),
  `test_boundary_value_misses_never_wrong_hit` (against a type whose precision is coarser than its comparison: a value
  in the next bucket misses; a value in the key's bucket outside the comparison is skipped and reruns),
  `test_confirm_skips_to_next_candidate`, `test_coordinator_never_decodes_to_confirm` (recorded store reads),
  `test_unreadable_recorded_input_is_a_miss`, `test_max_candidates_bounds_confirms`,
  `test_verify_sampling_still_runs_and_compares_outputs`, `test_agreeing_verify_does_not_rekey_downstream`,
  `test_bytes_policy_never_served_close_result`, `test_bytes_result_serves_close_lookup_when_plan_allows`,
  `test_serve_from_empty_refuses_bytes_result_under_close`, `test_unequal_twin_is_confirmed_or_runs` (two fake records
  with one sketch and different samples get different results),
  `test_cross_policy_served_result_is_read_downstream`, `test_cross_policy_serve_on_a_pool_worker` (marked for F12),
  `test_cross_policy_port_identities_are_the_runs_policy`, `test_user_registered_policy_changes_keys`,
  `test_policy_recorded_in_provenance`, `test_confirm_recorded_with_both_digests_and_thresholds`.
- [ ] **Step 2: Implement; run** `uv run --no-sync pytest packages/senselab-core/tests/runtime/execution/confirm_test.py packages/senselab-core/tests/runtime/execution/cross_policy_test.py -m "logic or contract"` (CI `core-pydra`).
- [ ] **Step 3:** review, compact, commit `feat(core): the close identity policy, the confirm and cross-policy serving`;
  push; CI green; the default policy becomes `close`. Spec: ADR-010 amendment; register row for F12.

### Task 4c: Element splits, result scalars, and the one-element read (R-208)

**Model:** opus implements (wire); fresh opus reviews. **Tier:** logic, contract (`core-pydra`). **Implements:** owner
decision 9; R-208 in full (element identity, item index on `UpstreamRef`, the worker reads one item, elements named by
source item); the gate values routes and loops read (L7). **Depends on:** Task 4b-2.

**What blocks it today:**
1. `runtime/execution/runner.py:276-282` (`_node_class`): every compiled node has one output, `REF: Any`. pydra splits
   only over a list value and reads a gate or `until` only as a `bool` or `Absent` (`pydra/engine/loop.py:177-199`,
   `GateTypeError`).
2. `runtime/execution/executor.py:286-291`: `Fragment`'s validators require every `output:` input to be a key digest and
   port; `UpstreamRef` has no item. `JobRef.element` is the flat `state_index` (`runner.py:356-358`), which pydra
   assigns to a partial node only when it is sealed.

**Files:** `runtime/execution/executor.py` (`ResultRef`, `ElementRef`, `UpstreamRef`, `Fragment` validators, `JobRef`),
`runtime/execution/fragments.py`, `runtime/execution/outputs.py` (one-element read), `runtime/execution/portable.py`,
`senselab_worker/codec.py`, `runtime/execution/runner.py` (`_node_class`), `runtime/execution/hashing.py`; tests
`runtime/execution/element_identity_test.py`, `runtime/execution/one_element_read_test.py`.

**Interfaces:**
- `ResultRef` gains, beside Task 4b-2's `port_identities`, `element_identities: Mapping[str, tuple[InputIdentity,
  ...]]` (each `list[T]` port) and `scalars: Mapping[str, bool | Absent]` (each `bool` port), written by the worker and
  into the entry's recorded `senselab` section. `ElementRef(Frozen){key_digest: str, port: str, index: int, identity:
  InputIdentity}` holds no `ResultRef`.
- `UpstreamRef.item: int | None`. `Fragment` accepts a `content:` input backed by an `UpstreamRef` (with an item for an
  element) and checks the value read has the identity the key names; the worker reads one element from the stored list
  (`outputs.read_element`), never the whole list.
- `JobRef.element` of an element-split job is pydra's state key `(row, item)`, stable while the node is open.
- `_node_class` exposes, besides `REF`, a typed `bool` output per `bool` port (filled from `scalars`) and an
  `elements_<port>` output per mapped `list[T]` port (a tuple of `ElementRef`), over which a `map` compiles to pydra's
  split over an upstream output. `register_kernel_hashes()` registers pydra serializers for kernel values and
  `ElementRef` that yield the bytes of their `content_identity`; `hash_object`'s output never enters a senselab key.
- **The anchor rule (P4-14, confirmed):** an element's identity is its samples under the policy (the identity
  projection drops `identity` and `anchor.*`), as for a graph input; equal-sample elements at different spans share one
  job; `signal.place` (Task 11a) restores the parent clock. Elements of one list with equal exact inputs are twins and run once
  (R-305 closed for this case); unequal elements under one key go to the confirm. ADR-010: provenance records the `ElementRef` an element job read.

- [ ] **Step 1: Failing tests:** `test_element_identity_equals_graph_input_identity`,
  `test_equal_samples_at_two_spans_share_one_job`, `test_worker_reads_one_element_without_decoding_the_list` (recorded
  store reads), `test_fragment_refuses_element_with_other_identity`, `test_element_job_named_by_row_and_item`,
  `test_gate_output_is_bool_in_coordinator`, `test_absent_gate_reaches_pydra_as_absent`.
- [ ] **Step 2: Implement; run** `uv run --no-sync pytest packages/senselab-core/tests/runtime/execution/element_identity_test.py packages/senselab-core/tests/runtime/execution/one_element_read_test.py -m "logic or contract"` (CI `core-pydra`).
- [ ] **Step 3:** review, compact, commit `feat(core): element splits, result scalars and one-element reads`; push; CI
  green. Spec: ADR-010 amendment; R-208 closed; R-305 updated.

### Task 5: Compile nesting, element splits and groups; one reuse walker

**Model:** opus implements; fresh opus reviews (keys). **Tier:** logic, contract (`core-pydra`). **Implements:** design
§4.5, §4.7; P-9, P-10; R-305 checked; ruling P4-13. **Depends on:** Task 4c.

**Files:** modify `runtime/execution/runner.py` (`compile_plan`, `_wired`, `SenselabStore`), `runtime/planner.py`,
`kernel/plan.py`, `runtime/explain.py`, `runtime/execution/plan_reads.py`; tests
`runtime/execution/{runner_nesting,runner_groups}_test.py`, `runtime/explain_test.py`.

**Interfaces:**
- A `pipeline` node compiles to a pydra nested workflow whose supplied checksum is `digest(plan hash, node path, input
  identities)`, a function of its inputs like `_node_checksum`, never a constant; each inner node keeps the senselab key
  it has when the inner graph is planned alone on the same inputs.
- `over=k` compiles to a split over the plan's group index (`Plan.groups[k]: tuple[tuple[int, ...], ...]`, record rows
  per group value, sorted), each group's record-bound inputs gathered.
- An element split nests under `records.row`: an element-split node with record-bound side inputs (language,
  `protocol`) reads them at its record; a `gather` over an element split combines over the element field within each
  record, in item order (today `compile_plan` combines only over `records.row`, `runner.py:318-320`).
- A `collect` port is one pydra input holding the sources' references in position order; its identity is Task 3's.
- **One reuse walker:** `SenselabStore.expected_hits(checksums)` asks the run's `PortableStore` through the reuse rule;
  `Plan.explain()` takes node states (`deferred`, `looping`, `gated`, `absent`) and counts from pydra `plan()` over
  that store, and the counting in `plan_reads.py` and `explain.item_lines` that this replaces is deleted. Under content
  keys (Task 4b-2) `explain` chases through stored results by reading each entry's recorded `senselab` section
  (`port_identities`, `element_identities`, `scalars`; `context.json` only, no output documents) when `serving()` can
  name the entry (workers on this host, or `reuse: tolerant, verify: 0`), and reports `deferred` otherwise; it never
  confirms, so a job whose only candidates need a confirm is `deferred`. Routes, loops and element splits not yet run
  are `deferred`. If pydra `plan()` cannot ask supplied checksums for
  unreleased elements, this is pydra follow-up F11 and `explain` shows those nodes `deferred`.

- [ ] **Step 1: Failing tests:** `test_nested_node_keys_equal_standalone`, `test_nested_pipeline_reused_across_uses`,
  `test_mapped_nested_pipeline_elements_have_distinct_checksums`, `test_map_over_segments_runs_per_segment` (fake
  diarize → fake crop → map → fake ASR, 3 records), `test_partial_split_fails_only_its_element`,
  `test_over_participant_gathers_each_group_in_record_order`, `test_unknown_grouping_key_refused_at_plan`,
  `test_explain_counts_from_store_through_plan`, `test_downstream_of_split_is_deferred`,
  `test_keys_below_unrun_node_deferred`, `test_explain_chases_stored_results_from_context_only` (recorded reads),
  `test_explain_defers_when_serving_context_unknown`,
  `test_gather_over_elements_is_per_record_in_item_order`, `test_element_split_with_record_bound_side_input`,
  `test_collect_runs_once_all_sources_done`, `test_equal_inputs_in_one_item_execute_once` (R-305 for records: pydra
  settles the twin; if not, the test records the count and R-305 stays open with owner).
- [ ] **Step 2: Implement; run** the three test files with `-m "logic or contract"` (CI `core-pydra`).
- [ ] **Step 3:** review, compact, commit `feat(core): compile nested pipelines, element splits and groups`; push; CI
  green.

### Task 6a: Compile absence

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract (`core-pydra`). **Implements:** design §4.5
(absence), I-6, H-4. **Depends on:** Task 5.

**Files:** modify `runtime/execution/runner.py`, `runtime/execution/absence.py`, `runtime/planner.py`; tests
`runtime/execution/runner_absent_test.py`.

**Interfaces:** a task's `TaskSpec.absent` becomes each pydra input field's `absent=`; a worker's returned kernel
`Absent` is converted by `absence.to_pydra`; a plan-time `unfitted` node (Task 8) compiles to a pydra constant `Absent`
output, so propagation is pydra's and no planner pass walks descendants.

- [ ] **Step 1: Failing tests:** `test_absent_propagates_without_dispatch`, `test_accept_mode_passes_absent`,
  `test_drop_mode_gathers_present_only`, `test_absent_not_accepted_fails_typed`, `test_unfitted_is_a_pydra_constant`,
  `test_environment_absent_recomputed_on_resume`, `test_content_absent_reused_on_resume`.
- [ ] **Step 2–3:** implement; run with `-m "logic or contract"`; review, compact, commit `feat(core): compile absence`;
  push; CI green.

**Amendment 2026-12-09 (as built):** a node's port input holds a reference, so pydra applies `propagate`, `accept` and
`drop` to the reference an absent port gives (a pydra `Absent`, its source the job and port), and senselab's worker
read refuses an `Absent` held inside a value for a port that does not accept one (`absence.check_accepted`, a
`ContentFault`). `fill` is refused at plan (`NotRunYet`): its fill is a value, and the port reads references. An
absent job is logged as event kind `absent` (`run-event@7`), and a stored entry records its absent ports
(`senselab-identity@7`); ADR-006 has both. Files beyond the list: `compiler`, `nodes`, `events`, `portable`, `warm`,
`executor`, `fragments`, `job`, `plan_walk`, `kernel/formats`. `explain` counts a job pydra completes absent as an
`absent` outcome. pydra reports no node of a senselab plan absent as a whole, so a round naming one is refused
(`AbsentNodeFound`). Accept mode runs on the vendored pydra at r18 (ADR-009): G-34 checks an accepted `Absent` field of
a record-checksummed task against the job's record, and G-35 runs that check before the commit, so each accepting job
is computed once, `finished`, and `explain` counts it `computed`.

**Hard dependency of Task 8 and Task 6b:** an accepted `Absent` that no job stored (a plan-time unfitted node's, a
gate's) has no entry to read and fails `AbsentUnstored`, and an accepted one a job stored is found by the pydra
`Absent`'s `source`, which pydra documents as provenance only. Before Task 8's unfitted producer or Task 6b's gates
land, an accepted `Absent` needs a value path into the worker that is not keyed on `source`.

### Task 6b: Compile routes; branch resume

**Model:** opus implements; fresh opus reviews; fable reviews the resume semantics only. **Tier:** logic, contract
(`core-pydra`). **Implements:** design §4.5 (routing), ADR-001, P-5 for routed pipelines. **Depends on:** Task 6a.

**Interfaces:** case `k`'s subgraph nodes are added with `when=<case k gate>` and `unless=` each earlier gate, where a
gate is the predicate node's typed `bool` output (Task 4c, filled from the stored result's `scalars`; an `Absent` gate
reaches pydra as `Absent`); outputs merge through `select(n)` (`n` = cases plus `otherwise`). A gate is a stored result,
so a resume reads it from the store.

- [ ] **Step 1: Failing tests:** `test_route_runs_only_first_true_case`, `test_route_without_otherwise_gives_not_routed`,
  `test_resume_takes_recorded_branch`, `test_route_branch_ids_in_provenance`.
- [ ] **Step 2–3:** implement; run `runtime/execution/runner_route_test.py` and `resume_test.py`; review, compact,
  commit `feat(core): compile routes`; push; CI green. Spec: ADR-010 amendment (branch ids in activity names).

**Amendment 2026-12-09/10 (as built):**

- **The hard dependency is met first.** An accepted `Absent` reaches the worker as its value (`AbsentRead`,
  `plan-fragment@10`, ADR-006), and is never found by `Absent.source`. `AbsentUnstored` is gone. When a job stored the
  `Absent`, a reader's provenance names that job's output.
- **Routes.** They compile onto pydra r20 as the ADR-001 amendment says:
  - `when=` the case's own gate and `unless=[earlier gates]`;
  - a `select(n)` merge;
  - the owner's gate rule, under which an `Absent` gate propagates whatever its class.

  Branch ids are in activity names (ADR-010).
- **Gates and waiting.** A gated node waits on its gates (`Leaf.gates`, used by `awaiting` and by explain's
  deferral). A gate whose split does not pair with its branch is refused at plan, as is an `over` read of a route.
- **The explain matrix** gains `route`, `route_unrouted` and `route_env_gate`, each run cold, partly warm and warm.
  The environment gate's route is deferred on every store.
- **Not read:** `Round.loops`, since no loop compiles until Task 6c.
- **G-39 and G-41.** pydra's `add(unless=[...])` and its `select` follow one ordered gate rule (r20, ADR-009). The
  fold senselab first built from `select` is removed.

### Task 6c: Compile loops; round resume

**Model:** opus implements; fresh opus reviews. **Tier:** logic, contract (`core-pydra`). **Implements:** design §4.5
(loops), owner decision 12 (§ Loop requirements). **Depends on:** Task 6b.

**Interfaces:** a `loop` node compiles to `workflow.loop(body, until=, carry=, max_rounds=)`; `until` is the body's
typed `bool` output (Task 4c); a round body's supplied checksum is `digest(plan hash, loop node path, input
identities)` with no round index (carried inputs keyed by content, Task 4b-2), so a repeated round repeats its checksum;
`r<k>` appears only in event and provenance ids (`<loop>/r<k>/<node>`). `stopped` is pydra's reason. senselab adds no
convergence logic; `until` is a declared task's result.

- [ ] **Step 1: Failing tests:** one per loop requirement: `test_loop_stops_on_until` (L1),
  `test_loop_max_rounds_reports_max_rounds` (L2), `test_loop_cycle_stop_reports_cycle` (L3: pydra's repeat stop fires
  because carried identities are content and no round index is in the checksum),
  `test_loop_round_checksums_distinct_when_carry_changes` (L4), `test_carry_of_non_list_port_keys_by_content`, `test_resume_replays_loop_rounds_from_store` (L5),
  `test_loop_rounds_have_distinct_event_ids` (L6).
- [ ] **Step 2–3:** implement; run `runtime/execution/runner_loop_test.py` and `resume_test.py`; review, compact,
  commit `feat(core): compile loops`; push; CI green. A failing requirement that senselab's keys do not cause becomes a
  pydra follow-up with that test as its reproduction.

**Amendment 2026-12-11 (as built):**

- **No checksum is supplied.** The round body is the nested workflow class a pipeline compiles to, and pydra's
  `workflow.loop` keys each round on its record (decision 20). L1-L6 hold on pydra r20 with no pydra follow-up.
- **Absent `until`.** Each loop output is a `select(2)` on `converged`, so an `Absent` `until` is the loop's output
  with its class and cause (the owner's propagate rule of Task 6b).
- **Round ids** are `<loop>/r<k>/<node>` (ADR-001, ADR-010 amendments). The driver reads `Round.loops`; each
  element's rounds and stop are a `loop` event (`run-event@8.0`), a `senselab:LoopEnd` activity (`senselab-vocab@2.1`),
  `Output.loops` and `RunOutcome.loops`.
- **Gates are named.** Every stateful upstream of a branch node, its gates included, is in its scalar zip (pydra G-31
  V-1); a classifier-gated route over 13 records and the 4d-8 guard on route and loop plans pin it.
- **The explain matrix** gains `loop`, `loop_absent_until` and `loop_max_rounds`, each cold, partly warm and warm. A
  body node is deferred while its loop may run another round, which explain cannot always tell: the agreement test
  allows that and nothing else.
- **Module budget.** `kernel/rounds.py` holds the round paths, `graph_form.read_graph` the document reader, and
  `runtime/execution/outcomes.py` the `ResultRef` of a pool outcome, so `graph.py` and `runner.py` stay under 1200
  lines.

### Task 7: The merged config loader, `execution-profile@7.0`

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract. **Implements:** design §4.6 (three profile
kinds), P-17, P-18, P-42; R-282 (owner ruling: exclusions are a floor), R-320; ruling P4-7; the `identity` section of
owner decision 15. **Depends on:** Task 0.

**Files:** create `runtime/layers.py`; modify `runtime/config.py` (keeps `load_yaml`, loses `merge_over`),
`runtime/profiles.py`, `runtime/call.py`, `runtime/keys.py`, `runtime/data/profiles/{laptop,slurm}.yaml`,
`scripts/check_config_derivations.py`, `config-derivations.md`; tests `runtime/layers_test.py`,
`runtime/profiles_test.py`.

**Interfaces:**
- `ProfileKind = Literal["run", "dataset", "execution"]`; `ProfileRef.parse("name:version") -> ProfileRef`.
- `load_profile(kind: ProfileKind, source: str | Path, *, overrides: Mapping[str, Any] | None = None) -> LoadedProfile`:
  a `name:version` resolves to a packaged profile, a path to a user file; layers are packaged default → `extends:`
  chain → the file → `overrides`.
- Merge: mappings deep-merge; lists replace, except keys a kind's schema marks additive (every `*.exclude`), which
  take the union (R-282).
- `LoadedProfile(Frozen)`: `kind`, `ref`, `document: FrozenMapping`, `layers: tuple[str, ...]`, `digest() -> str` (over
  `document` only).
- `execution-profile@7.0`: `extends`, additive exclusions, and `classes.<name>.workers_per_device: int = 1` (≥ 1; wired
  by Task 0b). One bump; `@6.x` is refused naming the new keys; every packaged and site profile is re-tagged once.
- Variables: only `${VAR}` and `${VAR:-default}` expand; a bare `$VAR` stays text (R-320 N-4); the dead unset branch
  goes (N-6).
- The run config gains an `identity` section (owner decision 15), schema only here, semantics in Tasks 4b-1..4b-3: `policy: str
  = "bytes"` (`"close"` once Task 4b-3 lands), `max_candidates: int` (with derivation), `policies: Mapping[str, <identity-policy@1.0 body>]` (user-registered, merged over the packaged
  `identity-policies@1.0`), `serve_from: tuple[str, ...] | None` (None = the policy's default). It is merged like any
  run-config key, so the choice is in `config_hash` and in each node's run slice.

- [ ] **Step 1: Failing tests:** `test_extends_chain_merges_in_order`, `test_extends_cycle_refused`,
  `test_exclusions_are_a_floor`, `test_digest_ignores_layer_paths`, `test_bare_dollar_not_expanded`,
  `test_execution_profile_loads_through_layers`, `test_run_config_loads_through_layers`,
  `test_profile_6x_refused_naming_new_keys`, `test_packaged_key_without_derivation_fails_check`,
  `test_identity_section_merges_user_policies_into_config_hash`.
- [ ] **Step 2: Implement; run** `uv run --no-sync pytest packages/senselab-core/tests/runtime/layers_test.py packages/senselab-core/tests/runtime/profiles_test.py packages/senselab-core/tests/lint/check_config_derivations_test.py -m "logic or contract"`.
- [ ] **Step 3:** review, compact, commit `feat(core): one loader for run, dataset and execution profiles`; push; CI
  green. Spec: ADR-004 sentence on exclusions (R-282 closed), R-320 closed.

### Task 0b: Batched calls, `workers_per_device`, the batch-invariance contract (R-327, R-328)

**Model:** opus implements; fresh opus reviews (execution semantics). **Tier:** logic, contract, ORCD H100.
**Implements:** R-327, R-328; R-257 and R-258 checked against pydra's bisection. **Depends on:** Tasks 0, 7.

**Files:** modify `runtime/execution/warm.py`, `runtime/execution/providers.py`, `testing/contracts.py`; tests
`runtime/execution/{warm_batch,warm_pool}_test.py`.

**Interfaces:**
- `WorkerCall` is defined with pydra's `batched=` and no constant `batch`, so `MeasuredFit` probes N per residency,
  hardware and class. A backend whose formation is `keyed` (I-3), or whose batch-invariance run is missing or failed
  (`catalogue.batch_invariance: {<backend>: <evidence sha and job>}`), is submitted through the unbatched class, one job
  per request; the class is chosen at submit.
- `workers_per_device` from `execution-profile@7.0` reaches pydra's `WorkerClass.workers_per_device`.
- The contract-test generator emits `test_batch_invariant_<backend>` for every backend: outputs at size 1 and at each
  probed size equal under run-config thresholds, run on the backend's env (tier `env`, ORCD H100).

- [ ] **Step 1: Failing tests (local, fake stack):** `test_invariant_backend_submits_batched_class`,
  `test_keyed_backend_one_job_per_request`, `test_backend_without_invariance_evidence_unbatched`,
  `test_batched_outputs_equal_single_outputs` (64 items), `test_resource_fault_at_load_not_bisected` (R-257),
  `test_mixed_content_and_oom_request_resends_resource_items` (R-258), `test_workers_per_device_reaches_worker_class`,
  `test_generator_emits_batch_invariance_per_backend`.
- [ ] **Step 2:** if pydra's bisection fails R-257 or R-258, that test is `xfail(strict=True)` naming F5 or F6 and the
  rule is written in `execution.md` (amendment "Phase 4 batching"); senselab adds no bisection of its own.
- [ ] **Step 3: Implement; run** `uv run --no-sync pytest packages/senselab-core/tests/runtime/execution/warm_batch_test.py -m "logic or contract"`.
- [ ] **Step 4 (ORCD H100):** the batch-invariance tests of the shipped backends; Task 0 Step 4 rerun through the
  batched class; must show per-item time at the probed N below size 1 and every output equal to size 1.
  `workers_per_device` stays 1 in packaged profiles; its derivation names this measurement.
- [ ] **Step 5:** review, compact, commit `feat(core): batched worker calls, workers per device, batch invariance`; CI
  green; merge; register R-327, R-328 closed; R-257, R-258 closed or re-pointed to F5, F6.

### Task 8: Dataset profiles, the protocol view, and the P-12 check

**Model:** opus implements (keying); fresh opus reviews. **Tier:** logic, contract. **Implements:** design §4.6, P-12,
I-1, UX-11, UX-26; rulings P4-5, P4-6. **Depends on:** Task 7.

**Files:** create `kernel/dataset_profile.py`, `scripts/check_dataset_coupling.py`; modify `kernel/declare.py`,
`runtime/planner.py`, `runtime/keys.py`, `runtime/datasets.py`; tests `kernel/dataset_profile_test.py`,
`runtime/planner_profile_test.py`, `tests/lint/dataset_coupling_test.py`.

**Interfaces:**
- `DatasetProfile(Formatted)`, `format = "dataset-profile@1.0"`, loaded by `load_profile("dataset", ...)`:
  `entities: Mapping[str, EntitySpec]` (`EntitySpec{source: str, level: int}`), `sidecar: Mapping[str, str]` (canonical
  field → sidecar key path), `views: Mapping[str, ViewSpec]` (`ViewSpec{suffix: str, kind: str, layout: SeriesLayout |
  None}`: how a record's file becomes a typed input), with `SeriesLayout(Frozen)` defined here (`time_column: str |
  None`, `columns: Mapping[str, ChannelInfo]`, `rate: float | None`, `clock_id: str`; Task 10's reader consumes it), `tasks: Mapping[str, TaskProtocol]`,
  `lexicons: Mapping[str, ArtifactRef]`, `cohort: Mapping[str, JsonValue]`, `fitted: Mapping[str, float | None]` (`None`
  = unfitted), `artifacts: Mapping[str, ArtifactRef]`.
- `TaskProtocol(Formatted)`: `kind: str`, `expected_text_field: str | None`, `lexicon: str | None`, `categories:
  tuple[str, ...]`, `traits: Mapping[str, JsonValue]`. Field names are fixed here, from the 1.x stack's task list at `T`
  (#627), renamed where a 2.x name exists; Task 1 Step 4 diffs them on merge.
- **The protocol view:** the adapter adds a record view `protocol` = `DatasetProfile.protocol_of(record)` (a
  `TaskProtocol`, or `Absent(content, out-of-protocol)`), whose input identity is `content_identity` of the `TaskProtocol`;
  a task takes it as an ordinary input port.
- A task declares `profile_slices=("dataset.fitted.<group>", ...)`; the slice is in its key (I-1). A declared slice
  holding `None` makes that node `Absent(content, unfitted)` for every record at plan time, compiled as a constant
  (Task 6a), recorded in the plan and listed by `explain`.
- `check_dataset_coupling.py`: (a) structural (AST, all of `packages/*/src`): no subscript or attribute read of a
  record's `entities` or `sidecar` with a literal key in task or pipeline modules; dataset facts reach code only as
  declared slices or the `protocol` view; (b) a deny-list of profile names, task ids and sidecar key paths (not entity
  sources, not `kind` values) from the fixture profiles in CI and from any profile passed with `--profile` (the B2AI one
  on ORCD and in b2aiprep's CI).

- [ ] **Step 1: Failing tests:** `test_threshold_change_rekeys_only_its_readers`,
  `test_sidecar_mapping_change_rekeys_only_readers`, `test_protocol_entry_change_rekeys_only_that_tasks_records`,
  `test_unfitted_slice_plans_absent_without_job`, `test_record_outside_protocol_is_out_of_protocol_absent`,
  `test_undeclared_slice_read_raises`, `test_coupling_check_flags_literal_sidecar_read`,
  `test_coupling_check_flags_profile_task_id`, `test_coupling_check_clean_on_packages`.
- [ ] **Step 2: Implement; run** the three test files with `-m "logic or contract"`.
- [ ] **Step 3:** review, compact, commit `feat(core): dataset profiles, the protocol view and the coupling check`;
  push; CI green. Spec: ADR-006 row `dataset-profile@1.0`; P-12's check names the script.

### Task 9: Full dataset adapters

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract. **Implements:** design §4.6 (adapters), P-11,
I-7, H-6; R-281. **Depends on:** Task 8.

**Files:** modify `kernel/dataset.py`, `runtime/bids.py`, `runtime/datasets.py`; tests `runtime/{bids,datasets}_test.py`,
`runtime/bids_tree_fixture.py`.

**Interfaces:**
- `IgnoredReason = Literal["outside-grammar", "derivative", "symlink-out-of-root", "entity-mismatch", "caseless-collision",
  "unreadable"]`; `BidsDataset.ignored: Mapping[IgnoredReason, tuple[str, ...]]`.
- `bids_dataset(root, *, profile: DatasetProfile | None = None, datatype=None, suffix=None, extensions=(".wav", ".flac"))`:
  `fullmatch` names; a filename entity equals its directory's; sidecar fields through `profile.sidecar`; entities,
  levels and views from the profile (BIDS defaults without one); the `protocol` view when the profile has `tasks`.
- `Dataset.groups(by: str) -> Iterator[tuple[str, Dataset]]` (sorted, closed under `by`, I-7);
  `Dataset.layers() -> Mapping[str, Dataset]` (BIDS `derivatives/<pipeline>/` as annotation layers, never raw records).
- `datasets.from_frame(frame, *, id_column="id")`, `datasets.from_hf(dataset, *, columns: Mapping[str, str])`,
  `datasets.from_mapping(mapping)`; pandas and `datasets` imported lazily.

- [ ] **Step 1: Failing tests:** `test_every_requested_file_is_record_or_ignored`, `test_fullmatch_names`,
  `test_filename_entity_must_equal_directory`, `test_derivatives_never_raw_records`, `test_layers_expose_derivatives`,
  `test_groups_closed_under_level`, `test_sidecar_read_through_profile_mapping`, `test_protocol_view_bound_per_record`,
  `test_same_pipeline_runs_on_bids_and_frame` (P-11).
- [ ] **Step 2–3:** implement; run `runtime/bids_test.py runtime/datasets_test.py`; review, compact, commit
  `feat(core): full BIDS, frame, HF and mapping datasets`; push; CI green. R-281 closed.

### Task 10: Accelerometry, the series reader, a public recording

**Model:** sonnet implements; opus reviews (ADR-005). **Tier:** logic, contract. **Implements:** design §4.1, §4.15,
ADR-005, P-26. **Depends on:** Task 8.

**Files:** modify `kernel/signals.py`; create `runtime/series_io.py`, `runtime/stamping.py` (the chunked stamp moved
from `audio_io`, one implementation), `runtime/data/units.yaml`, `benchmarks/manifests/accelerometry.yaml`; tests
`kernel/signals_test.py`, `runtime/series_io_test.py`; `testing/synth.py` gains `accelerometry(seconds, rate, seed,
tone_hz=None)`.

**Interfaces:**
- `Accelerometry(Recording)`: one regular group, channels of `type="accel"`, units `g` or `m/s^2`, 1 or 3 channels.
- `open_series(path: Path, layout: SeriesLayout, *, kind: type[Recording]) -> Recording` for CSV and Parquet, stamped
  by `stamping.stamp`.
- The manifest names one public raw accelerometry recording with its license and sha256 (candidate: one subject's
  raw signals from the UCI HAR dataset, CC BY 4.0; the task verifies the license before committing the entry).

- [ ] **Step 1: Failing tests:** `test_accelerometry_units_validated`, `test_accelerometry_refuses_nan`,
  `test_series_csv_regular_and_irregular`, `test_series_parquet_round_trip`, `test_series_rewrite_is_stale`,
  `test_one_stamping_implementation`.
- [ ] **Step 2–3:** implement; run the two test files; review, compact, commit `feat(core): accelerometry and a series
  reader`; push; CI green. Spec: ADR-005 amendment.

### Task 11a: Merge C-13: preprocessing as `signal.*`, and `signal.crop`

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract. **Implements:** design §4.15 tier 1 (filter,
units, channel ops); merge C-13; the slicing path B-1 lacked. **Depends on:** Tasks 1b, 10.

**Files:** create `signal/{channels,filter,rescale,crop}.py`, `signal/data/filter.yaml`; scipy added to the root
`pyproject.toml` with its license record; tests under `packages/senselab/tests/signal/`.

**Interfaces** (each `@task(name="signal.<name>", version="1", kind="transform")`, backend `numpy` on stack `dsp`, host,
as `signal.resample`):
- `signal.filter`: Params `kind: Literal["lowpass", "highpass", "bandpass", "bandstop", "notch", "detrend"]`,
  `cutoff_hz: tuple[float, ...]`, `order: int`; zero-phase SOS.
- `signal.rescale`: Params `to_units: str` (from `units.yaml`); refuses a channel without units.
- `signal.channels`: Params `op: Literal["select", "vector_magnitude", "mean", "rereference"]`, `channels: tuple[str,
  ...]`.
- `signal.crop`: `RegularSeries` + `Intervals` → `list[like=series]` (one per interval, in interval order; each
  element's identity is its samples, its anchor the parent clock and the span's start, provenance its parent and span,
  ADR-002); Params `pad_s: float = 0.0`.
- `signal.place`: `list[T]` + `Intervals` → `T` for timed kernel results (`Transcript`, `Intervals`, `Events`), each
  element's times shifted by its span's start onto the parent clock and concatenated (the consumer side of the anchor
  rule, P4-14); output `like` its element type.
- Every output above is declared `like=` its series input, so an `Audio` stays an `Audio`.

- [ ] **Step 1: Failing tests:** known-answer tests (a notch's attenuation at the line frequency, a vector magnitude),
  `test_crop_elements_keep_input_class`, `test_place_rebases_by_span`, `test_crop_then_place_round_trips_times`, contract tests, `test_member_<name>_parity` for each C-13 member (1.x
  `preprocessing` functions, outputs recorded at the Task 1 mark on synthetic input),
  `test_defaults_declared_per_member`.
- [ ] **Step 2–3:** implement; run `packages/senselab/tests/signal`; review, compact, commit; push; CI green; C-13
  closed.

### Task 11b: Merge C-2: `signal.envelope`

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract. **Implements:** merge C-2. **Depends on:** Task
11a.

**Interfaces:** `signal.envelope` (`RegularSeries` → `RegularSeries` track); Params `method: Literal["hilbert",
"rms"]`, `smooth_s: float`, `units: Literal["linear", "dbfs"]`.

- [ ] **Step 1–3:** known-answer test (a step's envelope); `test_member_<name>_parity` for the 1.x `analytic_envelope`,
  `hilbert_envelope_dbfs`, `envelope_dbfs`, `analytic_magnitude`; `test_defaults_declared_per_member`; contract tests;
  review, commit, CI green; C-2 closed.

### Task 11c: Merge C-3: `signal.windows` and `signal.spectrum`

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract. **Implements:** design §4.15 (windowing,
spectral features); merge C-3; the P-26 exit test. **Depends on:** Task 11b.

**Interfaces:**
- `signal.windows`: series → `Intervals` on a grid; Params `length_s`, `hop_s`, `align: Literal["start", "events"]`.
- `signal.spectrum`: series + `Intervals` → `Intervals` with value columns; Params `representation: Literal["welch",
  "ltas", "gammatone"]`, `measures: tuple[Literal["band_power", "spectral_entropy", "dominant_hz", "rolloff_hz",
  "continuity"], ...]`, `bands: Mapping[str, tuple[float, float]] | None` (no default bands in code; a modality's
  bands come from `signal/data/spectrum.yaml`, chosen by channel `type`).

- [ ] **Step 1–3:** known-answer tests (a tone's band power); `test_spectrum_runs_unchanged_on_audio_and_accelerometry`
  (one task object; a planted tone's band power on synthetic accelerometry and on synthetic audio);
  `test_member_<name>_parity` for the 1.x `band_profile` functions, `gammatone_filterbank`, `spectral_continuity`;
  `test_defaults_declared_per_member`; contract tests; review, commit, CI green; C-3 closed.

### Task 12a: Merge C-4: activity, span algebra, QC; `signal.summarize`

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract. **Implements:** design §4.15 tier 1 (activity,
span algebra, QC as measures, statistics over windows); merge C-4. **Depends on:** Task 11c.

**Interfaces:**
- `signal.activity`: track → `Intervals`; Params `on_level`, `off_level`, `relative: bool`, `min_duration_s`,
  `min_gap_s`.
- `signal.spans`: `Intervals` (+ `Intervals`) → `Intervals`; Params `op: Literal["union", "intersect", "subtract",
  "merge_gaps", "min_duration"]`, `gap_s`, `duration_s`.
- `signal.qc`: series → `Intervals` (gaps, flatline, clipping) and per-window `snr_db`, `line_noise_db`,
  `clipped_fraction`, `out_of_range_fraction`; bounds in `signal/data/qc.yaml` per channel type; no verdict.
- `signal.summarize`: `Intervals` with value columns (+ `over=` a grouping key) → `Intervals` of statistics per
  column; Params `stats: tuple[Literal["mean", "median", "std", "iqr", "count"], ...]`.

- [ ] **Step 1–3:** `test_activity_hysteresis_no_chatter`, `test_span_algebra_properties` (hypothesis),
  `test_qc_finds_planted_clip_flatline_gap`, `test_qc_emits_measures_not_labels`, `test_summarize_per_group`;
  `test_member_<name>_parity` for the 1.x `spans`, `disruptions`, `clipping` functions;
  `test_defaults_declared_per_member`; contract tests; review, commit, CI green; C-4 closed.

### Task 12b: Synchronisation, gaps, and the peak family

**Model:** sonnet implements; opus reviews (TimeMap semantics). **Tier:** logic, contract. **Implements:** design
§4.15 tiers 1 and 2, ADR-005. **Depends on:** Task 12a.

**Interfaces:**
- `signal.synchronize`: two series → `TimeMap` (offset and drift by windowed cross-correlation, with uncertainty).
- `signal.impute`: series + gap `Intervals` → series + `Intervals` of what was imputed; Params `method:
  Literal["linear", "hold"]`, `max_gap_s`.
- `signal.regularize`: an irregular group → regular at `rate`; gaps beyond `max_gap_s` are `Intervals`, never zero.
  `impute` and `regularize` outputs are declared `like=` their series input.
- `signal.detect_peaks`: series → `Events` with amplitude and prominence; Params `profile: str | None` (default by
  channel `type`; profiles in `signal/data/peak_profiles/{speech_syllable,cough_onset,breath,accel_step,ecg_rpeak}.yaml`
  with band, refractory period, prominence and rate prior); a value a dataset must fit is `null` in the packaged profile
  and read from `dataset.fitted.peaks.<profile>`.

- [ ] **Step 1–3:** `test_synchronize_recovers_planted_offset_and_drift`, `test_impute_records_what_was_imputed`,
  `test_regularize_never_zero_fills`, `test_detect_peaks_profile_by_channel_type`, `test_unfitted_peak_value_is_absent`,
  `test_detect_peaks_one_engine_all_profiles`; contract tests; review, commit, CI green.

### Task 12c: Environment grouping mechanism (P-24)

**Model:** sonnet implements; opus reviews (env identity). **Tier:** logic, contract. **Implements:** design §4.11,
P-24, owner decision 3 (mechanism early). **Depends on:** Task 0b. Every task that adds an env (13, 14, 16-19, 27d,
29b) uses it.

**Files:** `data/env_grouping.yaml` (`env-grouping@1`) becomes an input of `scripts/lock_envs.py` (one lock per group);
`runtime/envs.py` resolves a backend's env to its group's; each backend's recorded execution context names the group
env. A new backend joins a group by an entry in `env_grouping.yaml` when `scripts/env_grouping.py` (ORCD, network)
shows the union resolves, else its own group.

- [ ] **Step 1–3:** `test_backend_env_resolves_to_group`, `test_group_change_changes_recorded_context_not_key`,
  `test_group_lock_covers_every_member_requirement`; implement; review, commit, CI green. Spec: design §6.4 row
  amended (owner decision 3), §4.11.

### Task 13: Merge C-5: voice features (Praat, openSMILE, 1.x phonation tracks)

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract, env (ORCD). **Implements:** merge C-5; P-23.
**Depends on:** Tasks 1b, 12c.

**Files:** written in `packages/senselab/src/senselab/audio/tasks/voice_features/{praat,praat_backend,opensmile,
opensmile_backend}.py` from the 1.x `features_extraction/praat_parselmouth.py`, `opensmile.py` and `phonation/` (not
moved: triage, tutorials, scripts and utils import them); env groups for `praat` and `opensmile`; catalogue and
license records; ledger names each source and mark.

**Interfaces:** `audio.voice_features` (`Audio` + optional `Intervals` → `Intervals` with value columns, or a
`RegularSeries` per feature when `output="track"`); Params `features: tuple[str, ...] | None` (validated at plan time
against the chosen backend's declared feature list), `output: Literal["summary", "track"]`, `f0_range_hz: tuple[float,
float] | None` (None = derived per recording, as 1.x `derive_f0_range`), `win_length_s`, `hop_length_s`; backends
`praat` (parselmouth, GPL-3.0 record) and `opensmile` (eGeMAPS, audEERING LicenseRef). The backend is the feature-set
choice.

- [ ] **Step 1–3:** contract tests; `test_praat_known_tone_f0`, `test_egemaps_columns_stable`,
  `test_feature_not_offered_by_backend_refused`; `test_member_<name>_parity` per C-5 member (at the Task 1 mark; the
  triage `voice_phonation` member at `T`) on the LibriSpeech fixture (ORCD); `test_batch_invariant_praat`,
  `test_batch_invariant_opensmile`; `test_defaults_declared_per_member`; review, commit, CI green; C-5 closed.

### Task 14: C-1 completed: SSL embeddings as a backend of `audio.embeddings`

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract, env (ORCD H100). **Implements:** C-1 (owner
decision 8); alpha PR #649's behaviour. **Depends on:** Tasks 1b, 11c, 12c.

**Files:** `audio/tasks/embeddings/{transformers,transformers_backend}.py` written from the 1.x `ssl_embeddings/` (not
moved); `audio/tasks/embeddings/windowing.py` deleted, windows from `signal.windows` (one windowing engine; the
speechbrain outputs stay byte-equal, so no key changes).

**Interfaces:** the `transformers` backend declares `supports={"layers": ("last", "all", <int tuples>), "pool": ("mean",
"none")}`; encoder-decoder models use the encoder only (#649).

- [ ] **Step 1–3:** contract tests; `test_encoder_decoder_uses_encoder_only` (tiny config, no download);
  `test_member_ssl_embeddings_parity` (1.x, ORCD, cpu and H100); `test_speechbrain_outputs_unchanged_by_signal_windows`;
  `test_batch_invariant_transformers_embeddings`; review, commit, CI green; C-1 closed; ledger (if #649 is open, the row
  names the PR head SHA and Task 1 reconciles on merge).

### Task 15: explore_conversation and health_measurements as pipelines

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract, usecase (ORCD). **Implements:** design §6.2,
P-9, P-11. **Depends on:** Tasks 5, 9, 11a, 12a, 13, 14.

**Files:** `pipelines/explore_conversation.py`, `pipelines/health_measurements.py`, written from the 1.x modules
(not moved; tutorials import them); tests `packages/senselab/tests/pipelines/`.

**Interfaces:** each module exposes `build(config: LoadedProfile | None = None) -> Pipeline`, models and windows from
the run config (`run.pipelines.<name>`):
- explore_conversation: `signal.resample` → `signal.channels(mean)` → `audio.diarize` → `signal.crop(turns)` →
  `map` → `audio.speech_to_text`, `audio.embeddings` (speaker model; and SSL model, a second node of the same task),
  `audio.voice_features` → `gather` per record → `signal.place` (transcripts and feature intervals back on the
  recording's clock). Every edge validates through `like=` (an `Audio` in, `Audio` elements out).
- health_measurements: `audio.voice_features(praat)` per record, then `signal.summarize` with `over=` the dataset's
  top grouping level.

- [ ] **Step 1–3:** `test_explore_conversation_graph_validates`, `test_health_measurements_graph_validates`, both
  end to end on the fake stack (logic); usecase on a two-speaker mix of two LibriSpeech fixture utterances and on the
  LibriSpeech BIDS fixture (ORCD, CPU and H100): every node completes; outputs compared to the 1.x workflow on the same
  inputs under run-config thresholds; review, commit, CI green; ledger rows.

### Task 16: Merge C-6: `audio.classify` (scores) and the label tasks

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract, env (ORCD). **Implements:** merge C-6.
**Depends on:** Tasks 0b, 1b, 12c.

**Files:** written from 1.x `classification/` and triage `label_membership.py`, `classifier_ontology.py` at `T` (not
moved): `audio/tasks/classify/{transformers,transformers_backend,yamnet,yamnet_backend}.py`, `audio/tasks/classify/
data/yamnet_class_names.json`, `labels/{membership,ontology}.py`, `labels/data/ontologies/`; YAMNet env (TensorFlow);
catalogue pinned by commit.

**Interfaces:**
- `audio.classify` (`Audio` → `Intervals` with every label's score per window); Params `win_length_s`, `hop_length_s`;
  backends `transformers` (AST and emotion models by `model`, host) and `yamnet` (tf, isolated). Scene and emotion
  recognition are model choices.
- `labels.membership` (`Intervals` of scores → `Intervals` of member labels); Params `top_k: int | None`, `floor: float |
  None`. Host task; changing it never reruns the model.
- `labels.ontology` (`Intervals` → `Intervals` with labels mapped); Params `map: str` (a file in `labels/data/
  ontologies/`).

- [ ] **Step 1–3:** contract tests; `test_member_<name>_parity` per C-6 member (1.x `classify_audios` with AST, YAMNet
  and an emotion model at the Task 1 mark; triage label membership and ontology at `T`) on the fixture (ORCD);
  `test_membership_change_does_not_rekey_classify`; `test_batch_invariant_ast`, `test_batch_invariant_yamnet`;
  `test_defaults_declared_per_member`; review, commit, CI green; C-6 closed.

### Task 17: Speech enhancement (SepFormer)

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract, env (ORCD H100). **Implements:**
audio_analysis's enhanced pass. **Depends on:** Tasks 0b, 1b, 12c.

**Files:** `audio/tasks/enhancement/{speechbrain,speechbrain_backend}.py` written from 1.x `speech_enhancement/` (not
moved), in the speechbrain env group.

**Interfaces:** `audio.enhance` (`Audio` → outputs `enhanced: Audio` and `residual: Audio`, both the input's rate and
length; the residual is input minus enhanced); backend `sepformer`. Both ports exist from version 1, so the triage
residual readers (Tasks 27a, 27c) add no version.

- [ ] **Step 1–3:** contract tests (length and rate preserved; `test_residual_plus_enhanced_is_input`); ORCD parity against 1.x on the fixture;
  `test_batch_invariant_sepformer`; review, commit, CI green, ledger rows.

### Task 18: The NeMo stack: Sortformer and Canary-Qwen (C-7)

**Model:** sonnet implements; opus reviews (env and license). **Tier:** contract, env (ORCD H100). **Implements:**
audio_analysis's second diarizer and second ASR; P-8; C-7 (a model or stack is a backend, never a task). **Depends
on:** Tasks 0b, 1b, 12c.

**Files:** env group `nemo` (lock excludes the quarantined `lightning` 2.6.2 and 2.6.3); backends of `audio.diarize`
(`speaker_diarization/sortformer*.py`) and of `audio.speech_to_text` (`speech_to_text/canary_qwen*.py`), written from
the 1.x subprocess workers; catalogue, env and model license records.

- [ ] **Step 1–3:** contract tests; `test_no_task_per_backend`; ORCD: env build, parity against 1.x on the fixture (DER
  for Sortformer, WER and word times for Canary-Qwen) under run-config thresholds; `test_batch_invariant_sortformer`,
  `test_batch_invariant_canary_qwen`; review, commit, CI green, ledger rows.

### Task 19: Qwen3-ASR and `audio.align` (Qwen3 aligner, MMS) (C-7)

**Model:** sonnet implements; opus reviews. **Tier:** contract, env (ORCD H100). **Implements:** audio_analysis's third
ASR and its alignment stage; C-7. **Depends on:** Tasks 0b, 1b, 12c.

**Files:** env group `qwen-asr`; backends `speech_to_text/qwen_asr*.py`; task `audio.align` in
`audio/tasks/forced_alignment/` with backends `qwen-aligner` (qwen-asr group) and `mms` (transformers, host, the
per-language adapter pinned by commit). Whether `audio.align` runs after a recognizer with native word times is a run
config choice, not a second path.

**Interfaces:** `audio.align` (`Audio` + `Transcript` → `Transcript` with word spans); Params `language: Language |
None`.

- [ ] **Step 1–3:** contract tests; ORCD parity against 1.x for Qwen3-ASR and both aligners (word boundary error under
  run-config thresholds); `test_batch_invariant_qwen_asr`, `test_batch_invariant_qwen_aligner`,
  `test_batch_invariant_mms`; review, commit, CI green, ledger rows.

### Task 19b: Merge C-11: voice activity as pipelines

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract, env (ORCD). **Implements:** merge C-11: the 1.x
`detect_human_voice_activity_in_audios`, audio_analysis's speech-presence evidence and the energy detector become
compositions, not a task. **Depends on:** Tasks 5, 12a.

**Files:** `pipelines/voice_activity.py`: `build(config) -> Pipeline`, branching in Python on the run config's
`strategy` (configuration known at build time, so not a route): `diarization` = `audio.diarize` →
`signal.spans(union)`; `energy` = `signal.envelope` → `signal.activity` (profile in `data/`). No `audio.voice_activity`
task.

- [ ] **Step 1–3:** `test_member_<name>_parity` per C-11 member on the fixture (ORCD for the diarization strategy);
  `test_diarization_vad_reuses_pipeline_diarize` (inside a larger pipeline, diarization runs once);
  `test_defaults_declared_per_member`; review, commit, CI green; C-11 closed.

### Task 20a: Merge C-8: `audio.word_consensus`

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract. **Implements:** merge C-8. **Depends on:** Task
1b.

**Interfaces:** `audio.word_consensus` (`hypotheses: list[Transcript]`, fed by `collect` edges from each recognizer node,
→ `Transcript` with per-word agreement and member
confidence); Params `grouping: Literal["sequence", "time"]`, `similarity: Literal["phonemic", "orthographic"]`,
`timing: Literal["consensus", "arbitrate"]`, `calibrator: str | None` (a fitted artifact by identity).

- [ ] **Step 1–3:** `test_member_<name>_parity` per member (1.x `fuse_word_streams`, audio_analysis word fusion at the
  Task 1 mark; triage `consensus`, `word_arbitration` at `T`) on recorded fixture hypotheses;
  `test_defaults_declared_per_member`; contract tests; review, commit, CI green; C-8 closed.

### Task 20b: Merge C-9: `audio.background_floor`

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract. **Implements:** merge C-9. **Depends on:** Task
12a.

**Interfaces:** `audio.background_floor` (`Audio` + optional speech `Intervals` → `Intervals` with floor level, hum
frequency and power, impulse events); Params `scope: Literal["recording", "residual", "session"]` (session runs with
`over=` the session key), `exclude: Literal["none", "speech"]`; bounds in `data/` with derivations.

- [ ] **Step 1–3:** `test_member_<name>_parity` per member (1.x `global_floor_dbfs`; audio_analysis `noise_floor`,
  `floors`; triage `background_model`, `session_background` at `T`);
  `test_background_floor_on_planted_hum_and_noise`; `test_defaults_declared_per_member`; contract tests; review, commit,
  CI green; C-9 closed.

### Task 20c: Merge C-10: speaker enrollment and similarity

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract, env (ORCD). **Implements:** merge C-10.
**Depends on:** Task 14.

**Interfaces:** `audio.speaker_enrollment` (`list[Embedding]` (+ `Intervals`) → `Embedding`, run `over=` the
participant key); Params `aggregate: Literal["mean", "medoid"]`, `min_speech_s`. `audio.speaker_similarity`
(`Embedding` × `Embedding` → `Annotation` with a score); Params `measure: Literal["cosine", "centred_cosine"]`.

- [ ] **Step 1–3:** `test_member_<name>_parity` per member (1.x `estimate_speaker_embedding_from_audios`,
  `speaker_verification`, `centred_cosine_similarity`, audio_analysis `speaker_identity`; triage `enrollment` at `T`);
  `test_enrollment_vector_from_n_recordings`; `test_defaults_declared_per_member`; contract tests; review, commit, CI
  green; C-10 closed.

### Task 21: audio_analysis L1: one vote task per axis

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract. **Implements:** audio_analysis `doc.md` (one
grid, four axes, one voter per model), Task 1b's L1 row group. **Depends on:** Tasks 19b, 20a-20c.

**Files:** written from the `task`-classed L1 modules (not moved); `audio/tasks/uncertainty/{grid,votes}.py`: one grid
engine (a library function, not a task) and four tasks; the grid (0.1 s window and hop) and each axis's parameters in
the run config with derivations from `doc.md`.

**Interfaces** (each → `Intervals` on the run-config grid with `uncertainty`, `epistemic_uncertainty`, `confidence`,
`variability` and the voter in `producer`; a bucket no evidence reaches has no row, never `0.0`):
- `audio.uncertainty.speech_presence(activity: list[Intervals], words: list[Transcript])`;
- `audio.uncertainty.speaker(turns: list[Intervals], embeddings: list[Embedding])`;
- `audio.uncertainty.asr(consensus: Transcript, hypotheses: list[Transcript])`;
- `audio.uncertainty.background_mask(scene: list[Intervals], floor: Intervals, words: list[Transcript])`.

Every `list[...]` port above is fed by `collect` edges, one per voter node, in run-config voter order.

- [ ] **Step 1–3:** `test_every_axis_on_one_grid`, `test_no_vote_where_no_evidence`,
  `test_votes_match_1x_on_fixture` (per axis, recorded 1.x outputs under thresholds); contract tests; review, commit,
  CI green.

### Task 22a: audio_analysis L2: the fold

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract. **Implements:** `fuse.py`, `reliability.py`,
`support.py`, `aggregators.py` as Task 1b's L2 row group. **Depends on:** Task 21.

**Interfaces:** `audio.uncertainty.fold(votes: list[Intervals]` (`collect` from the vote nodes), stability: list[Intervals] | None, support:
list[Intervals] | None) -> Intervals` per axis with `triage_score`; Params `aggregator: Literal["min", "mean", ...]`
from the run config.

- [ ] **Step 1–3:** `test_fold_aggregator_from_run_config`, `test_unmeasured_factor_carries_full_weight`,
  `test_fold_matches_1x_on_fixture`; contract tests; review, commit, CI green.

### Task 22b: The analysis pipeline (one pass nested twice)

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract, usecase (ORCD H100). **Implements:** P-9; the
port of `scripts/analyze_audio.py`'s run. **Depends on:** Tasks 5, 14, 16, 17, 18, 19, 22a.

**Files:** `pipelines/audio_analysis.py`: `pass_pipeline(config) -> Pipeline` (diarizers, ASRs, `audio.word_consensus`,
embeddings, `audio.classify`, alignment, background floor, the four vote tasks) and `build(config) -> Pipeline` (the
pass on raw audio, the same pass on `audio.enhance`'s output, then the fold over both). Built on the fake stack first,
so backends arrive as configuration.

- [ ] **Step 1–3:** `test_pass_nested_twice_keys_equal_standalone`, fake-stack end-to-end run (logic); ORCD usecase on
  the public fixture against `scripts/analyze_audio.py` at the Task 1 mark: every axis row equal under thresholds;
  review, commit, CI green; ledger rows.

### Task 23: The adaptive loop as `p.loop`

**Model:** opus implements (loop semantics); fresh opus reviews. **Tier:** logic, contract, usecase (ORCD).
**Implements:** audio_analysis `adaptive/` as a loop whose rounds are recorded (design §4.5; owner answer: `p.loop`
when a use case needs it). **Depends on:** Tasks 6c, 22b.

**Files:** `pipelines/adaptive.py`: `build(config) -> Pipeline` whose body reads the previous round's fold, picks
interventions (`audio.uncertainty.interventions`, a task), runs them through routes, refolds and outputs `done: bool`
from `audio.uncertainty.converged` (a task holding the policy's fixed-point rule); `max_rounds` from the run config.

- [ ] **Step 1–3:** `test_round_k_reads_round_k_minus_1_fold`, `test_loop_converges_on_fixture_policy`,
  `test_resume_mid_loop_replays_rounds`; ORCD usecase against `scripts/adaptive_loop.py` on the fixture (same rounds,
  same interventions); review, commit, CI green; the policy digest moves to a registered tag (ledger "Untagged
  digests").

### Task 24: Triage: the b2ai-voice and synthetic profiles

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract. **Implements:** design §6.2 (B2AI coupling in a
`b2ai-voice` dataset profile and task protocol), P-12; owner decision 1. **Depends on:** Tasks 1, 8.

- [ ] **Step 1 (cross-repo deliverable):** a b2aiprep PR, authorised by the owner, adds the `b2ai-voice` profile
  (`dataset-profile@1.0`): entities, sidecar mapping (per-recording stimulus text and speech type), views, the task
  protocol from the 1.x profile's task list at `T` (48 entries), lexicons, cohort conditions and every fitted value with
  the run it came from. senselab ships none of it; its tests use `tests/fixtures/profiles/adult-speech-fixture/`
  (neutral names).
- [ ] **Step 2:** `tests/fixtures/profiles/synthetic-cohort/` and `testing/synth_cohort.py`: another entity scheme
  (`participant`, `visit`, `activity`), another task protocol (four families with other ids), `fitted` values `null`;
  recordings synthesised (tones, noise, a two-voice mix) as an in-memory dataset and as a BIDS-like tree.
- [ ] **Step 3:** `test_both_fixture_profiles_load`, `test_synthetic_has_disjoint_task_ids_and_entities`,
  `test_coupling_check_clean_with_both_profiles`; review, commit, CI green.

### Task 25a: Triage signal-level measures: admit checks and background

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract. **Implements:** triage rows `nodes/admit.py`,
`nodes/background.py`. **Depends on:** Tasks 12b, 20b, 24.

**Files:** `audio/tasks/triage/` profiles only: admit checks are `signal.qc` profiles (`signal/data/qc.yaml` entries
for decode, all-zero, constant and changing-bytes); background wiring is `audio.background_floor` with values from the
profile's `fitted` section (#628's split of method and numbers).

- [ ] **Step 1–3:** parity against the 1.x modules at `T` on the fixture profile; synthetic profile: every check runs
  or is `Absent(content, unfitted)`; review, commit, CI green, ledger rows.

### Task 25b: Triage signal-level measures: airway

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract. **Implements:** triage rows `breath_pattern.py`,
`cough_pattern.py`, `nodes/airway_task.py` (measurement part). **Depends on:** Task 25a.

**Interfaces:** breath and cough onsets are `signal.detect_peaks` (`breath`, `cough_onset` profiles) over
`signal.envelope` of `signal.filter` (band from the profile); the breath train is `signal.spans` over the onsets.

- [ ] **Step 1–3:** parity at `T` on the fixture profile; `test_unfitted_cough_rise_is_absent_on_synthetic`; review,
  commit, CI green, ledger rows.

### Task 26a: Triage protocol measures: extent, events, content

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract. **Implements:** triage rows `task_extent.py`,
`task_events.py`, `task_content.py`. **Depends on:** Tasks 20a, 25b.

**Interfaces:** `audio.task_extent(transcript: Transcript, events: Intervals, protocol: TaskProtocol) -> Intervals`;
`audio.task_events(audio: Audio, floor: Intervals, protocol: TaskProtocol) -> Intervals`;
`audio.task_content(transcript: Transcript, events: Intervals, protocol: TaskProtocol) -> Intervals`. `protocol` is the
record's bound view (Task 8).

- [ ] **Step 1–3:** parity at `T` on the fixture profile; synthetic: runs or `out-of-protocol`; contract tests;
  review, commit, CI green, ledger rows.

### Task 26b: Triage transcript measures

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract. **Implements:** triage rows `stimulus.py`,
`task_lexicon.py`, `task_speech.py`, `residue.py`, `finding_placement.py`, `task_audio.py`. **Depends on:** Task 26a.

**Interfaces:** `audio.stimulus_alignment(transcript, protocol) -> Intervals`; `text.task_lexicon(protocol) ->
TextSpans`; `audio.task_speech(transcript, extent, protocol) -> Intervals`; `text.residue(transcript, protocol) ->
TextSpans`; `audio.finding_placement(findings: Intervals, transcript) -> Intervals`; `task_audio` is `signal.crop` over
the extent (no task).

- [ ] **Step 1–3:** parity at `T` per task; synthetic runs or is typed-absent; contract tests; review, commit, CI
  green, ledger rows.

### Task 27a: Triage voice measures: speaker share and phonation

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract. **Implements:** triage rows `speaker_share.py`,
`voice_phonation.py` (over `audio.voice_features`, C-5). **Depends on:** Tasks 13, 17, 26b.

**Interfaces:** `audio.speaker_share(turns: Intervals, extent: Intervals) -> Intervals`; phonation attempt is
`audio.voice_features(features=("f0", "hnr", "cpp"), output="track")` over the input and `audio.enhance`'s `enhanced` and `residual` ports,
then `signal.activity` for phonation continuity (disordered phonation is measured, not flagged).

- [ ] **Step 1–3:** parity at `T`; synthetic runs or is typed-absent; review, commit, CI green, ledger rows.

### Task 27b: Triage syllable-train measures

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract. **Implements:** triage rows `nodes/ddk.py`,
`ddk_task.py` (measurement part). **Depends on:** Task 27a.

**Interfaces:** syllable events are `signal.detect_peaks(profile="speech_syllable")` over `signal.envelope`; rate and
regularity are `audio.event_rhythm(events: Events, extent: Intervals) -> Intervals` (inter-event interval statistics).

- [ ] **Step 1–3:** parity at `T`; synthetic runs or is typed-absent; review, commit, CI green, ledger rows.

### Task 27c: Triage classifier measures

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract, env (ORCD). **Implements:** triage rows
`nodes/taxonomy.py`, `background_speech.py`. **Depends on:** Tasks 16, 17, 27b.

**Interfaces:** taxonomy is `labels.ontology` over `audio.classify` scores, consolidated by `labels.consolidate(scores:
list[Intervals]) -> Intervals` (`collect` from the classifier nodes); background speech is `audio.classify(yamnet)` on
`audio.enhance`'s `residual` port, then `labels.membership`.

- [ ] **Step 1–3:** parity at `T`; review, commit, CI green, ledger rows.

### Task 27d: Triage quality measures and SQUIM

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract, env (ORCD H100). **Implements:** triage rows
`quality_join.py`, `task_squim.py`, `nodes/quality.py` (measurement part). **Depends on:** Task 27c.

**Interfaces:** `audio.quality_join(floor: Intervals, extent: Intervals) -> Intervals`; `audio.squim` (`Audio` +
`Intervals` → `Intervals` with STOI, PESQ, SI-SDR estimates per window), backend `squim` (torchaudio, env group per
Task 12c).

- [ ] **Step 1–3:** parity at `T`; `test_batch_invariant_squim`; contract tests; review, commit, CI green, ledger rows.

### Task 28: The voice measurement pipeline (the exit pipeline)

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract, usecase (ORCD). **Implements:** design §6.2
Phase 4 exit, P-12. **Depends on:** Tasks 6b, 27d.

**Files:** `labels/protocol.py` (`labels.protocol_kind(protocol: TaskProtocol) -> bool`, Params `kind: str`, one
parameterised predicate task); `pipelines/voice_measurements.py`: `build(config) -> Pipeline`, the triage measurement
chain (admit QC → background → diarize, ASR ×n → word consensus → extent and events → voice, airway and syllable
measures → quality → PII), with one ordered-case route on protocol kind (one case per kind the run config lists),
nothing dataset-specific in code.

- [ ] **Step 1–3:** Task 8's check on this module; fake-stack end-to-end on both fixture profiles (logic); review,
  commit, CI green; ledger: triage `pipeline` rows the chain covers.

### Task 29a: Merge C-12: `audio.redact`

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract. **Implements:** merge C-12. **Depends on:**
Task 1b.

**Interfaces:** `audio.redact` (`Audio` + `TextSpans` + `Transcript` → `Audio` with `Intervals` masked); Params
`pad_s`, `merge_gap_s`, `mask: Literal["silence", "tone", "noise"]`. The 1.x `detect_pii_in_audios` becomes the
`speech_pii` pipeline (Task 29c), not a task.

- [ ] **Step 1–3:** `test_member_<name>_parity` per member (1.x `plan_redactions`/`apply_redactions` at the Task 1
  mark; triage `nodes/redact` at `T`); `test_defaults_declared_per_member`; contract tests; review, commit, CI green;
  C-12 closed.

### Task 29b: `Video` and `multimodal.demux`

**Model:** sonnet implements; opus reviews (ADR-005). **Tier:** logic, contract, env (ORCD). **Implements:** design
§4.11 (bridges in `sl.multimodal`), owner decision 5. **Depends on:** Task 12c.

**Files:** `kernel/media.py` (`Video(Recording)`: a stamped container with stream metadata; frames not decoded);
`multimodal/demux.py` (`multimodal.demux`: `Video` → `Audio` on the video's clock, backend `pyav`, env group per Task
12c).

- [ ] **Step 1–3:** `test_demux_audio_shares_video_clock`, `test_video_stamp_detects_rewrite`, contract tests;
  `test_batch_invariant_pyav`; review, commit, CI green; spec ADR-005 amendment.

### Task 29c: The cross-modal pipeline `speech_pii`; R-268

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract, usecase (ORCD H100). **Implements:** P-24's
check (no conversion code between nodes), design §6.4 (one cross-modal bridge), R-268. **Depends on:** Tasks 5, 6a,
29a, 29b.

**Files:** `pipelines/speech_pii.py` (`multimodal.demux` → `signal.resample` → `audio.speech_to_text` →
`text.pii_spans` → `audio.redact`, spans on the video's clock); `text/tasks/pii_spans/transformers.py` loads the w4a16
checkpoint without dequantising, or the profile prefers the `vllm` stack for `text.pii_spans`, whichever the ORCD
measurement supports.

- [ ] **Step 1–3:** `test_speech_pii_has_no_conversion_nodes` (every edge joins equal kernel types once `like=` is resolved: the demuxed
  `Audio` stays `Audio` through `signal.resample`); usecase on a public
  CC-licensed clip (docs.md fixture policy); ORCD peak GPU memory of `text.pii_spans` recorded (must show ≤ 40 GiB on
  H100 for the transformers path, or the profile routes to vllm); review, commit, CI green; R-268 closed.

### Task 30: Environment grouping and identity-noise measurements

**Model:** sonnet implements (ORCD submission); opus reviews. **Tier:** env (ORCD). **Implements:** owner decision 3
(measurement late); the `close` precisions rederived over every shipped backend. **Depends on:** Tasks 4b-3, 13-19,
27d, 29b.

- [ ] **Step 1 (ORCD):** `scripts/env_grouping.py` over every lock; env count and per-worker resident memory of the
  audio_analysis pipeline with the grouping and with one env per backend, on one H100 node. Must show fewer envs and
  every member's parity test passing in its group env. The numbers go into `env_grouping.yaml`'s derivation.
- [ ] **Step 2 (ORCD, H100 and a CPU partition):** `benchmarks/identity/noise.py` rerun over every shipped backend
  (the Phase 4 types included: enhanced audio, NeMo and Qwen outputs, the new signal and label types); the `close`
  precisions and sketch parameters rederived from the new noise in `config-derivations.md` (a policy-slice change, so
  the affected keys change once). Must show every packaged type at or above floor `F`.
- [ ] **Step 3:** commit; spec: design §4.11 measured line.

### Task 31: Phase 4 exit checks

**Model:** sonnet implements; opus reviews; the P-1 check uses a fresh sonnet agent with no repository access.
**Tier:** all. **Depends on:** Tasks 0-30.

- [ ] **Step 1 (quick gate):** `2x-tests` green at the head of `2x/phase-4`, `core-pydra` included. Not part of the
  heavy evidence (owner decision 13).
- [ ] **Step 2 (P-12, ORCD H100):** a manifest of 200 B2AI recordings across every task family, its hash fixed before
  the run; `voice_measurements.build()` planned and run on it under `$B2AI_PROFILE` (its digest recorded), and on the
  synthetic cohort under `synthetic-cohort`, changing only the dataset profile: the two graph digests are equal; every
  node of every record completes or is a typed `Absent`; each typed content fault is a failure, explained per element
  in the evidence; the synthetic run's unfitted values yield `Absent(content, unfitted)` with no job formed;
  `check_dataset_coupling.py --profile $B2AI_PROFILE` finds nothing in `packages/`. Must show 0 unexplained failed
  elements on both runs.
- [ ] **Step 3 (P-9):** the audio_analysis pass pipeline run standalone, then nested in `audio_analysis.build()` on
  the same inputs: the run's events show every inner node of the nested run served from the store (keys computed at
  run time). `explain` after the standalone run counts every inner node as a reuse on a host session and reports
  `deferred` on a remote one (Task 5's one rule).
- [ ] **Step 4 (P-26):** `signal.spectrum` and `signal.activity` as one task object on the LibriSpeech fixture and on
  the manifest's public accelerometry recording read through `open_series`; a planted tone's band power on synthetic
  accelerometry matches its known value under run-config thresholds.
- [ ] **Step 5 (P-10, P-5, ORCD):** `explore_conversation` over 1000 LibriSpeech records planned under `laptop` and
  `orcd`: one plan hash, placement-only diff (the plan hash covers graph, manifest, pins, profile slices and the
  identity policy, none of which needs a run; job keys below the roots are `deferred` in both); interrupted at a third
  and resumed: the resume's events show executions = elements with no committed result, everything else served, no ref
  resolution. Cross-hardware: the same 100 records run on an H100 node, then rerun on a CPU node under `close`, reuse
  policy `equivalent`, `verify: 0`, with the diarizer forced to recompute (`rerun`): jobs below edges whose type Task
  4b-3's derivation gives a hit rate at or above its floor are served (exact `inputs` or confirmed, recorded with the
  comparisons that matched); the jobs below other edges are listed in advance as expected reruns. Then `pipelines/adaptive.py` on the fixture interrupted mid-loop and resumed: routes and rounds
  replayed from the store.
- [ ] **Step 5b (batching, ORCD H100):** on Step 5's run, model loads per residency (must equal the residency count)
  and per-item time at the probed batch against batch 1, recorded.
- [ ] **Step 5c (content cutoffs, evidence):** on the Step 2 and Step 5 runs, count per node the jobs whose inputs were
  served because a recomputed upstream gave content equal under the policy (cutoffs), and the confirm skips
  and boundary misses; recorded as evidence.
- [ ] **Step 6 (the heavy run, ORCD, CPU and H100, at the head):** the full packages suite, every tier, serial; env
  builds for every shipped lock and group; R-306's provenance read and write cost at 10× Step 5's size, recorded.
- [ ] **Step 7 (P-1):** the fresh agent receives only `sl.describe()` output and a dataset path, composes a two-node
  pipeline as `graph@2.0` JSON, `sl.validate` returns no issue and `sl.plan(...).run()` runs it.
- [ ] **Step 7b (P-37):** every `consolidation.md` group whose members Phase 4 ported is closed with parity evidence
  per member; the open-group count is below Task 1b's; every remaining open group names a Phase 5 task.
- [ ] **Step 8:** Task 1 again (P-39). Every evidence line names its reference mark; a triage mark still at `T` is
  recorded as provisional with the open stack PRs, and Task 1 Step 4 carries it after the exit (owner decision 2: the
  exit does not chain on the stack). Every pydra follow-up below is merged into `integration/senselab-r3` or carried by
  a register row naming its owner.
- [ ] **Step 9:** evidence in `reviews/phase4-exit-evidence.md` on `2x/phase-4-spec`, one line per step `<sha> <job
  id> <summary> <reference mark>`.

### Task 32: Phase 4 docs and spec pass

**Model:** sonnet implements; opus reviews. **Tier:** contract (docs build). **Depends on:** Task 31.

- [ ] **Step 1 (pages):** reference pages for pipelines, `graph@2.0`, datasets and dataset profiles, `sl.signal`,
  generated from the code; example pages on public data (explore_conversation on LibriSpeech, the speech-PII clip, the
  accelerometry spectrum); the status page gains pipeline, dataset-profile and signal rows; README states what 2.x now
  delivers; a docs line on seeding `numpy-sinc` equivalence evidence with `verify` (R-270, N-8).
- [ ] **Step 2 (spec):** design §4.5, §4.6, §4.11, §4.15, §6.2 (Phase 4 done), §6.4; ADR-001, 002, 005, 006, 010
  amendments dated; `testing.md` (usecase tier populated); `execution.md` (batched calls, workers per device).
- [ ] **Step 3 (spec):** the dated review of the triage decision layer against `roadmap.md` (ADR-009, P-36):
  `reviews/phase4-flywheel-review.md`, one line per decision-layer module: still needed by a running 1.x campaign, or
  superseded; owner sign-off requested.

### Task 33: Phase 4 exit adversarial round (P-35)

**Model:** opus lead, effort high, with up to 5 sonnet subagents; claims verified by haiku (P-40). **Tier:**
read-only. **Depends on:** Task 32.

- [ ] **Step 1:** brief the lead with the Phase 4 surfaces: `Absent` and the reuse rule, `graph@2.0` and `validate`,
  the builder, element identity and the registered hashes, the compiler (nesting, element splits, groups, routes,
  loops, absence), resume of routed and looped runs, the reuse walker, the loader, dataset profiles, the protocol view
  and unfitted values, the coupling check, the adapters, the series reader, `sl.signal`, every ported backend and
  pipeline, the env grouping, every C-n merge, batch invariance. Goal: inputs, races and misuse that break ADR-001, 002,
  005, 006, 009, 010 or the Phase 4 exit; plus the P-37 duplicate pass over `packages/` (two tasks that differ only by
  configuration is a finding) and a check that no merged task's default differs from a member's without its row saying
  so.
- [ ] **Step 2:** findings become register rows from the next free id, lens `EXT4`; saved under
  `reviews/phase4-exit-adversarial/`; commit on `2x/phase-4-spec`.

### Task 34: Phase 4 exit fix round

**Model:** per finding from the roster; each fix reviewed by a different model. **Depends on:** Task 33.

- [ ] **Step 1:** fix blocking and important findings by an architectural change (P-35); nits to the exit register.
- [ ] **Step 2:** CI green; rerun the affected Task 31 steps at the new head.
- [ ] **Step 3:** `STATE.md`: Phase 4 done, head SHA, evidence by SHA; merge `2x/phase-4` into `2.x`.

---

## Loop requirements (owner decision 12)

Loops are pydra's `workflow.loop`. senselab requires of them, each pinned by a Task 6c test:

| Id | Requirement | Who provides it |
|---|---|---|
| L1 | a loop stops when the body's `until` output is true or `Absent` | pydra |
| L2 | `max_rounds`, when given, stops it and sets `stopped` | pydra |
| L3 | a round whose carried inputs equal an earlier round's under the identity policy stops it (pydra's repeated-checksum stop, `stopped="cycle"`) | pydra, given content keys on every edge (Task 4b) and no round index in a round body's checksum (Task 6c). Not a pydra follow-up |
| L4 | rounds with different carried inputs have distinct checksums | senselab's supplied checksums (Task 6c) |
| L5 | a resume replays committed rounds from the store and runs only the rest | pydra's loop state over senselab's store |
| L6 | round `k`'s nodes have distinct ids in events and provenance, never in checksums | senselab (Task 6c, ADR-010 amendment) |
| L7 | `until` and route gates are read as `bool` or `Absent` in the coordinator | senselab: typed `bool` outputs filled from the stored result's `scalars` (Task 4c) |

senselab writes no convergence mechanics; a pipeline's convergence rule is a declared task whose `bool` output is the
body's `until` (Task 23).

## pydra follow-ups

Each is a draft PR onto `integration/senselab-r3` in `$PYDRA_EXT`, with tests on `debug` and `cf` and on Slurm where
the area touches it, reviewed against senselab's principles.

| Id | What senselab needs | Raised by | Blocks |
|---|---|---|---|
| F1 | A recomputed result replaces an entry a reuse rule refused (environment-class `Absent`), or the entry is not written | Task 2 | Task 2, only if `test_recompute_commits_over_unserved_environment_entry` fails |
| F2 | A public claim-lease heartbeat reader (R-319) | carried | nothing |
| F3 | `Job.context` memoised per task class and environment (R-325) | carried | nothing |
| F4 | Look up a job's entry before loading its provider (RFC 0005 §4.3) | carried | nothing |
| F5 | A resource fault at worker start or load is not bisected (R-257) | Task 0b, if its test fails | Task 0b's xfail |
| F6 | A mixed content-and-resource request re-places only the resource items (R-258) | Task 0b, if its test fails | Task 0b's xfail |
| F7 | A pool worker woken when its queue gains work (R-233) | Task 0 Step 5, if measured | nothing |
| F8 | Pool worker memory bounded per item (R-235) | Task 0 Step 5, if measured | nothing |
| F9 | `MeasuredFit`'s item cost as `a0 + a1·jobs` (R-264) | Task 0 Step 5, if measured | nothing |
| F10 | `SlurmSubstrate` reports a queued worker's expected start (R-267) | register | nothing |
| F11 | `plan()` asks a supplied checksum's store for unreleased elements | Task 5, if needed | nothing (`explain` shows `deferred`) |
| F12 | `PortableStore.find(job, also=<checksums>)`: aliases ranked and read under their own checksum and shard | Task 4b-3 | cross-policy serving on pool workers (coordinator path works meanwhile) |
| F13 | a hook on pydra's loop cycle stop (L3) to confirm under a policy | Task 4b-1, only if a coarse policy is needed for a loop-carried type | nothing (registration refuses such a policy) |

## Consolidation groups (initial, for Task 1b)

Candidates from a scan of `src/senselab/audio/tasks/*/api.py`, the two workflow trees and the 2.x registry; Task 1b
verifies each with file:line, adds what the full scan finds and records "distinct" with a reason. Identity: every
replacement is a new task name or version, so every key of every member changes and no old entry is served (P-14).

| Id | Members | One replacement (typed parameters) | Merge task |
|---|---|---|---|
| C-1 | 2.x `speaker_embeddings` (and its windowing); 1.x `ssl_embeddings` | `audio.embeddings` (`layers`, `pool`, window; per-backend `supports`); windows from `signal.windows` | 1b (rename), 14 |
| C-2 | 1.x `envelope` functions | `signal.envelope` (`method`, `units`) | 11b |
| C-3 | 1.x `band_profile`, `gammatone`, `spectral_continuity` | `signal.spectrum` (`representation`, `measures`) | 11c |
| C-4 | 1.x `spans`, `disruptions`, `clipping` | `signal.activity`, `signal.spans`, `signal.qc` | 12a |
| C-5 | 1.x `features_extraction` (praat, opensmile), `phonation`; triage `voice_phonation` measures | `audio.voice_features` (backend is the feature set; `features`, `output`) | 13 |
| C-6 | 1.x `classification` (AST, YAMNet, emotion); triage `label_membership`, `classifier_ontology` | `audio.classify` (scores) + `labels.membership`, `labels.ontology` | 16 |
| C-7 | per-model ASR, diarization and alignment entry points (NeMo, Qwen, MMS) | backends of `audio.speech_to_text`, `audio.diarize`, `audio.align` | 18, 19 |
| C-8 | 1.x `fuse_word_streams`; audio_analysis word fusion; triage `consensus`, `word_arbitration` | `audio.word_consensus` | 20a |
| C-9 | 1.x `global_floor_dbfs`; audio_analysis `noise_floor`, `floors`; triage `background_model`, `session_background` | `audio.background_floor` (`scope`, `exclude`) | 20b |
| C-10 | 1.x `estimate_speaker_embedding_from_audios`, `speaker_verification`, `centred_cosine_similarity`; audio_analysis `speaker_identity`; triage `enrollment` | `audio.speaker_enrollment`, `audio.speaker_similarity` | 20c |
| C-11 | 1.x `voice_activity_detection`; audio_analysis speech-presence evidence; energy VAD | `pipelines/voice_activity.py` (a composition, no task) | 19b |
| C-12 | 1.x `redaction`, `pii_detection.detect_pii_in_audios`; triage `nodes/redact` | `audio.redact` and the `speech_pii` pipeline | 29a, 29c |
| C-13 | 1.x `preprocessing` (resample, downmix, filter, normalise) | `signal.resample`, `signal.channels`, `signal.filter`, `signal.rescale` | 11a |
| — | 2.x metrics `wer`, `der`, `eer`, `span_f1`, `resample_error` | checked by Task 1b; expected distinct (different algorithms) | — |

## Phase 3 register rows, rechecked against the new pydra

| Row | Finding (short) | Phase 4 disposition |
|---|---|---|
| R-233 | 10² per-item figure is the deleted pool worker's idle poll | The code is gone (route-B S1b). Task 0 Step 5 measures the warm pool; closed, or F7 |
| R-235 | Pool worker memory grows per item | The code is gone. Task 0 Step 5 measures the warm pool worker; closed, or F8 |
| R-255 | Theil-Sen slope arbitrary on near-equal lengths (`runtime/probe.py`) | Folded into R-303 (owner decision 7): placement uses pydra's `MeasuredFit`, so the probe's estimate may be deleted rather than fixed |
| R-257 | Pool bisects a load-time resource fault | Bisection is pydra's and becomes live with batched calls. Task 0b tests it; closed, or F5 |
| R-258 | Mixed content and OOM request split by neither executor | As R-257: Task 0b states the rule and tests it; closed, or F6 |
| R-264 | Item cost grows per job | Task 0 Step 5 re-measures; closed, or F9; R-304 keeps the GPU half |
| R-267 | No expected start for a queued worker | Deferred to Phase 5 (owner decision 7): F10 in pydra, then `senselab status` |
| R-268 | `pii_spans` transformers dequantises to 58 GiB | Task 29c |
| R-270 | Float output identities differ across CPU architectures | Closed under N-8 (owner decision 7); docs line in Task 32 |
| R-271 | `bounds.pool-slurm` has no wall bound | Task 31: each run's bound is the plan's full work (every root job plus every `deferred` job counted as executing, at its placed class's estimate) times the profile's margin, an upper bound since hits can only shorten it; cancel-by-prefix documented |

Also scheduled: R-208 → Task 4c; R-281 → Task 9; R-282 → Task 7; R-305 → Task 5; R-306 → Task 31 Step 6; R-320 →
Task 7; R-327, R-328 → Task 0b. R-113 (the nightly) is not on the exit's path (owner decision 13). R-303, R-304 stay
"after the Phase 3 exit"; R-297 stays Phase 5; R-265 is resolved by the `usecase` tests of Tasks 15, 22b, 23, 29c.

## Open 1.x work (alpha, 2026-11-28)

`origin/alpha` is `c4bb902b`, the parity reference (P-39). "Moves the reference" means a merge changes `src/`
behaviour that a Phase 4 parity step compares against. No Phase 4 task waits on an unmerged PR.

| PR | What | Phase 4 handling | Phase 4 waits? | Moves the reference |
|---|---|---|---|---|
| The triage stack on #607: #607 (design), #608, #609, #612, #613, #618, #627, #628, #633, #634, #635, #637, #638, #639, #642 | dataset profiles for triage: identity once, profiles supply B2AI data, tasks as data, method vs numbers, B2AI modules to b2aiprep (#639), drivers into the package (#642) | Ported from the stack top at `T` (Task 1 Step 3): profile shape and protocol (Tasks 8, 24), triage members of merges (13, 16, 20a-20c, 29a), measurement tasks (25a-27d), the pipeline (28). Decision layer stays on 1.x. Reconciled on merge (Task 1 Step 4) | No (owner decision 2) | Yes, heavily (triage, scripts) |
| #660 | `resample_audios` computes in float64; results record their environment | Already carried by `signal.resample`; Task 1 adds the ledger line | No | Yes (`audio/tasks/preprocessing`, `utils/provenance`) |
| #649 | `ssl_embeddings` uses the encoder of encoder-decoder models | Ported in Task 14 from the PR head; reconciled on merge | No | Yes (`audio/tasks/ssl_embeddings`) |
| #641 | ppgs venv pins `espnet<202609` | Left on 1.x; Phase 5 ports ppgs with the pin | No | Yes (venv lock; outputs bit-identical per the PR) |
| #646, #636, #625 | video `ssl_embeddings`, `event_localization`, `standardize_encoding` | Left on 1.x; Phase 5. Task 29b does not depend on #625 | No | Yes (`video/tasks`) |
| #645 | evaluation; an `events` data structure | Left on 1.x; `events` superseded by kernel `Events`/`Intervals` | No | Yes (`utils/evaluation`) |
| #643 | schedules the 2.x nightly from the default branch | Not a port; not on the exit's path (owner decision 13) | No | No |
| #640, #622, #623 | CLAUDE.md; dependabot bumps of the 1.x lock | None; the 2.x line keeps its own `uv.lock` | No | Possibly (1.x dependency versions; Task 1 notes any parity step affected) |

PRs #524, #236 and #207 target other branches and are outside Phase 4's reference.

## Self-review notes

- **Spec coverage, design §6.2 Phase 4.** `Pipeline` with ports, nesting, routing, loops, `Absent` → Tasks 2-6c.
  Full dataset adapters and profiles → 8, 9, 24. Merged config loader → 7. Generic `sl.signal` tier → 10-12b. Env
  grouping → 12c, 30. audio_analysis → 16-23; explore_conversation and health_measurements → 13-15. One cross-modal
  pipeline → 29a-29c. Triage measurement tasks in a `b2ai-voice` profile → 24-28; decision layer reviewed → 32 Step 3.
- **Exit criteria.** Two profiles changing only the profile, another entity scheme and protocol, unfitted → typed
  `Absent`, every node runs or is typed-absent, static check → 31 Step 2 (built by 8, 24, 28). Pipelines nest unchanged
  → 5, 22b, 31 Step 3. One generic task on audio and accelerometry → 11c, 31 Step 4.
- **Architect pre-flight.** B-1 → 4b, 11a (`signal.crop`), 15. B-2 → 5, 6c. B-3 → § Loop requirements L3, 4b, 6c. B-4,
  B-5 → Task 1 Steps 3-4, provisional mark `T`, no wait. B-6 → Global Constraints (ports rewrite) and every port task.
  I-1 → 1b Step 3. I-2 → 13, 16, 19b, 21. I-3, I-11 → 11a-c, 6a-c, 22a-b, 25a-27d, 29a-c, `signal.summarize`. I-4 →
  0b and Review Focus 7. I-5 → 5. I-6 → 8. I-7 → 3, 28. I-8 → 31. I-9 → 12c. I-10 → 1b Step 5. I-12 → Task 0, 1, 7,
  8, 10, `STATE.md`.
- **Identity check of `c74dd34a`.** B-1 → 4b-3 (the confirm in `SenselabReuse.verdict`, `SERVE`/`SKIP`, on the lease
  holder; `Servable.CONFIRM`; `VERIFY` stays verify sampling). B-2 → 4b-2 (input locators recorded), 4b-3 (unreadable
  is `SKIP`). B-3 → 4b-2 (`inputs` context section: a rerun has its own address). B-4 → 4b-1 (`precision` apart from
  `thresholds`, the bucket rule, `sketch`), 4b-3 Step 0 (measured noise, hit-rate floor). B-5 → 4b-1
  (`identity_ignore`, `comparison@1.1`). B-6 → 4b-2 (`entry_key`), 4b-3 (`lookup_keys`, F12, port-identities sidecar).
  I-1 → 4b-1 (refusal for loop-carried types, F13 narrowed to L3), 4b-2 (twins served on equal exact inputs only,
  else the confirm; revision 4 check R4-1). I-2 → 4b-3 (agreeing verify hands on the stored entry),
  31 Step 5. I-3 → 5, 31 Step 3. I-4 → 4b-2 (policy slice; all-exact slice constant). I-5 → `bytes`/`close`. I-6 →
  4b-1/4b-2/4b-3 split; tests moved to 4c and 6c. I-7 → 4b-3 ADR-010 row.
- **Owner decisions 14-16 (revision 3).** Content identity on every edge with registered comparison and declared
  precision → 4b-1..4b-3; identity policies in config and API → 4b-1, 4b-3, 7; deferred keys → 5, 31 Steps 3 and 5, R-271 row;
  ADR-002 one rule and ADR-010 matched comparison → 4b; cutoffs counted as evidence → 31 Step 5c; P-14 anchor rule
  confirmed consistent → 4b; element and scalar wire work split into 4c.
- **Architect re-review (`fc8edb86`).** N-1 → 4b (`content_identity`, no pydra digest in a key, anchor rule P4-14).
  N-2 → 4b (`scalars`, typed bool outputs, `port_identities`), 6b, 6c, L7. N-3 → 4b (`UpstreamRef.item`, `Fragment`
  validators, one-element read, `JobRef` state key, Files). N-4 → 3 (`like=`), 1b Step 5, 11a, 12b, 15, 29c. N-5 → 3,
  4, 5 (`collect`), 20a, 21, 22a, 27c. I-a → 3, 6c, L3. I-b → 4b amendments. I-c → 5. I-d, I-e, I-f, `SeriesLayout` →
  22b, 19b, 17, 27a, 27c, 8. Task 1 Step 3 → `T` and the lock per evidence line. The edge-kind guard of that
  revision is superseded by owner decision 14 (one rule).
- **Consolidation.** Inventory before every port (1b); one task per merge (§ Consolidation groups); per-member parity
  and declared defaults (Review Focus 6); identity consequences per row; exit progress → 31 Step 7b.
- **Type consistency.** `Absent`, `AbsentClass`, `AbsentMode` (2); `Node.kind`, `RouteCase`, `over`, `input_absent`
  (3); `Pipeline`, `Composable`, `Port`, `NodeRef` (4); `content_identity`, `IdentityPolicy`, `TypeIdentity`,
  `canonical_form`, `Grid`, `exact_digest` (4b-1); `ResultRef.port_identities`, `ResultRef.entry_key` (4b-2);
  `lookup_keys`, `Servable.CONFIRM` (4b-3); `ElementRef`, `UpstreamRef.item`,
  `ResultRef.element_identities`/`scalars`, `register_kernel_hashes` (4c); `collect`, `like=` (3); `Plan.groups`,
  `SenselabStore.expected_hits` (5); `ProfileKind`, `ProfileRef`, `LoadedProfile`, `load_profile` (7); `DatasetProfile`,
  `TaskProtocol`, `EntitySpec`, `ViewSpec` (8); `IgnoredReason`, `Dataset.groups`, `Dataset.layers` (9);
  `Accelerometry`, `SeriesLayout`, `open_series` (10); `BackendSpec.supports` (1b); `Video` (29b).

## Rulings made in this plan

The planner's choices where the specs leave one open; the owner reviews them. A ruling that changes an ADR takes effect
only through its task's dated amendment (ADR-000).

- **P4-1** The `Pipeline` builder is kernel code: it only builds a `Graph`.
- **P4-2** Nested pipelines are inlined in `graph@2.0`, so a document is lossless and its digest covers every level.
- **P4-3** pydra's `not-routed` is content-class absence: a recorded gate decides it, so it is reused on resume.
- **P4-4** Replaced by owner decision 14: every edge keys on content under the identity policy in force.
- **P4-5** Environment-class absence is refused by senselab's reuse rule; F1 covers what pydra writes.
- **P4-6** An unfitted dataset value makes the node a constant `Absent(content, unfitted)` at plan time.
- **P4-7** One loader for the three profile kinds; `ExecutionProfile` and `RunConfigFile` move onto it, with one
  format bump (`execution-profile@7.0`) that also carries `workers_per_device`.
- **P4-8** Packaged pipelines are builder modules (`build(config) -> Pipeline`); their JSON is generated, not kept.
- **P4-9** Duplicates and variants are merged where they are ported, one reviewable task per group; a port never lands
  a member as its own task first.
- **P4-10** Task 0 stays in Phase 4: batching must be measured before a dozen GPU backends arrive.
- **P4-11** audio_analysis plots, the Label Studio export and the review page are not ported in Phase 4.
- **P4-12** Ports rewrite and do not move (P3-31), because every Phase 4 source module keeps 1.x importers.
- **P4-13** One reuse walker: pydra `plan()` over senselab's store; the parallel counting in `plan_reads.py` goes.
- **P4-14** The anchor rule: an element's identity is its samples, not its place; equal-sample elements at different
  spans share one job; every task's output times are relative to its input's start (a generated contract test) and
  `signal.place` restores the parent clock. The alternative, parent and span in the identity, would break reuse
  between a segment run alone and the same segment as an element (Review Focus 5).
- **P4-15** Fan-in is the edge kind `collect`, positions declared; no list-building task.
- **P4-16** Type-preserving outputs are declared `like=<input port>` on the task, resolved by `validate`; signal tasks
  stay generic and feed modality ports.
- **P4-17** A job's batch formation enters its identity as its class (`single`, `mixed`, `bucket:<grid id>`), never its
  bucket's index: the bucket is a function of the inputs the record names, and a job keyed before its length is known
  keys as it does after (Task 4d-2).

## Owner decisions (2026-11-28)

Recorded as given; each is applied in the tasks named.

1. **`b2ai-voice` profile:** a user file supplied by b2aiprep through an owner-authorised PR; senselab ships only
   neutral fixtures; the exit evidence records the profile's digest (Tasks 24, 31).
2. **Triage stack:** no hard wait; port from the stack top at a pinned SHA `T`, reconcile on merge; the exit does not
   chain on it (Task 1 Steps 3-4, Task 31 Step 8).
3. **Env grouping:** adopted in Phase 4; mechanism early (Task 12c), measurement late (Task 30); design §6.4 amended.
4. **audio_analysis backends:** every 1.x default model (Tasks 16-19).
5. **Cross-modal pipeline:** video → audio → text PII (Tasks 29a-29c).
6. **Time-series foundation-model embeddings:** deferred to Phase 5; recorded in `consolidation.md` as future
   `signal.embeddings` backends (Task 1b).
7. **Register rows:** R-270 closed under N-8; R-255 into R-303; R-267 to Phase 5 with pydra F10.
8. **C-1:** speaker and SSL embeddings merge into `audio.embeddings`, with per-backend capability checks refused at
   plan time (Tasks 1b, 14).
9. **Element identity:** pydra splits over upstream outputs and names elements; each element's identity is
   senselab's one content rule (`content_identity`), recorded by the worker; ADR-002 is amended; no index rule (Tasks
   4b-2, 4c name the sites that block it today and what changes).
10. **Namespace:** every task is namespaced; the four shipped tasks are renamed in one commit in Task 1b, with C-1.
11. **Routes:** ordered cases compiled onto pydra `when=` and `select(n)`; two-way is the two-case form (Tasks 3, 6b).
12. **Loops:** pydra's `workflow.loop`; senselab states its requirements (§ Loop requirements) and adds no convergence
    mechanics. The chained-key conflict with pydra's repeated-checksum stop is resolved by content keys (Task 4b-2, L3).
13. **Exit heavy run:** CI stays the quick gate and is not heavy evidence; the exit's full run is an ORCD run at the
    head; no dependency on #643 (Task 31).
14. **Content identity on every edge** (replaces ruling P4-4): every edge, ordinary ones included, keys on content
    identity; equality is a registered per-type comparison with declared precision, not byte equality, so results from
    different CPUs and GPUs match. Each type registers a canonical form at its precision whose digest is the lookup key;
    candidates are confirmed by the type's comparison (the confirm, Task 4b-3); a boundary value may miss but never
    wrongly hits; a type with no registered comparison uses exact canonical bytes. Keys below a node not yet run are
    unknown at plan time and reported `deferred`; the affected exit steps and the R-271 bound are rewritten. ADR-002 has
    one identity rule; ADR-010 records which comparison and tolerance matched (Tasks 4b-1..4b-3, 5, 31).
15. **Identity policies:** a named policy maps types to canonical form, comparison and tolerance; senselab ships
    documented defaults (named `bytes` and `close`, disjoint from `ReusePolicy`'s `exact`/`tolerant`); users register or select policies through the config (in `config_hash`)
    or the API; the policy is part of every key and recorded in provenance; a result matched under one policy is never
    served under a stricter one, and a `bytes` result serves another policy's lookup only when the plan's
    `identity.serve_from` lists it (decided: listed by default under non-`bytes` policies) (Tasks 4b-1, 4b-3, 7).
16. **The anchor rule (P4-14) stands,** and is consistent with content keys everywhere (Tasks 4b-1, 4c).

**Remaining for the owner:** none of the planning decisions. Two values the owner reviews when Task 4b-3 lands: the
hit-rate floor `F` from which the packaged `close` precisions are derived (from measured cross-hardware noise), and
`identity.max_candidates`.

## Owner decisions (2026-12-02)

18. **pydra computes a job's checksum.** senselab registers per-type hashers and the identity policy's choice of
    effective hasher; pydra's `record_checksum` combines the per-input digests and matches (Task 4d-2).
19. **Order:** Task 4c with its interim refusals, then the pydra alignment block, then Task 5.
20. **No supplied checksum:** the pool runs the node's task, carried as JSON by identity; the worker reads its
    inputs and results return by reference (Task 4d-7).
21. **E-1** is opt-in: `register_digest(..., versioned=False)`.
22. **E-2** is raised upstream: a versioned task's record ignores `PYDRA_USER_PACKAGES`.
23. **E-3** is a public pydra option, `arg(keyed=False)`, allowed only on Python tasks.
24. **A provider's name and protocol version never key** (E-4): the record says which fields are provided, not by
    whom, so one checksum holds whatever the provider is called. senselab keys what changes results.
25. **The env lock is keyed by policy.** `IdentityPolicy.environment` maps a backend (`*` for the rest) to `context`
    (default: the lock stays in the entry's slot and the reuse policies and equivalence classes apply) or `keyed`
    (the lock digest is a keyed input: one checksum per lock, no cross-lock lookup). Users and libraries select or
    register it as any identity policy (Task 4d-2).
