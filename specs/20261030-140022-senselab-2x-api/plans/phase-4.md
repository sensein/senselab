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
- explore_conversation and health_measurements run as 2.x pipelines, the general audio backends (classification,
  enhancement, Sortformer, Canary-Qwen, Qwen3-ASR and alignment, the two child-speech models) are ported, and
  backends share environments by the computed grouping (P-24); audio_analysis is not migrated, triage is rebuilt
  later off the updated triage stack, and video and the cross-modal pipeline are deferred (owner decision 33);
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
- **Every edge keys on content, under a named identity policy** (owner decisions 9, 14, 15, 17). An identity policy
  is a set of registered per-type hashers: each fixes a value to the policy's precision (for `close`, the type's
  tolerance in `comparison.yaml`) and hashes it, so outputs that differ by far less than the tolerance (one process on
  two hardware platforms) give one digest. Matching stays pydra's exact checksum comparison over those digests; a miss
  happens only when a precision is finer than the real noise, never a wrong hit. Policies (`bytes`, `close`, user-registered) are chosen in config or the
  API, are part of every key and are recorded in provenance. pydra splits over list outputs and names elements; its
  own digest never enters a senselab key (Tasks 4b-1..4b-3, 4c, ADR-002). A node's key is known once every upstream
  result it reads is stored or has run, so `plan()` and `explain` report the others `awaiting` (pydra's `deferred` is
  an unknown element count).
- **pydra alignment before Task 5** (owner decisions 18-30). After Task 4c merges with its interim refusals, Tasks
  4d-0..4d-13 run before Task 5. 4d-0 reproduces the audit's unverified items. 4d-1 lands five pydra PRs (E-1..E-4,
  F-21) in the r5 cut, and 4d-1b brings it in as the vendored `senselab_core.vendor.pydra`, which every later task uses;
  4d-1c refreshes it to the r7 cut of the owner's fork (B-20, G-8, G-9, G-10). 4d-1e refreshes it to r8 (G-11, G-12),
  which 4d-4 needs; 4d-1f to r11 (G-13..G-16); 4d-1g to r13 (G-17..G-22, D-1, E-5, F-18, and what 4d-13's probes
  find). Then three lanes: identity and driver (4d-2 → 4d-6 → 4d-13 → 4d-1g → 4d-7 → 4d-8 → 4d-9 → 4d-10), providers
  (4d-3 → 4d-4 → 4d-12; 4d-4 also feeds 4d-7 and 4d-10), storage and leases (4d-5 → 4d-11, which 4d-10 also needs; 4d-11
  starts from the r7 copy of Task 4d-1c, which carries pydra B-20). 4d-2 fixes the record's final shape, so every key
  changes once. Task 5 depends on 4d-10.
- **The kernel gains data, not behaviour:** `Absent` with its cause class, `graph@2.0`, the `Pipeline` builder (it only
  builds a `Graph`), `DatasetProfile`, `Accelerometry`. It still does no I/O (ADR-009).
- **The runtime gains** the compiler for the new constructs (`runtime/execution/runner.py`), the merged loader
  (`runtime/layers.py`), the dataset adapters, the series reader and the env-group resolution.
- **Every task is namespaced** (`audio.*`, `text.*`, `signal.*`, `labels.*`, `multimodal.*`; owner decision 10).
  Pipelines are builder modules under `senselab.pipelines`.

**Tech stack:** as Phase 3; pydra `integration/senselab-r3` at `d8fdeaa5` (Task 0), and from Task 4d-1b the
vendored `senselab_core.vendor.pydra` at the commit its `SOURCE.json` records; scipy for `sl.signal`; new
isolated envs for NeMo, Qwen3-ASR (with vLLM), TensorFlow (YAMNet), parselmouth and openSMILE.

**Spec:** `design.md` §4.1, §4.5, §4.6, §4.11, §4.15, §6.1, §6.2 (Phase 4 and its exit), §6.4; ADR-001, 002, 005,
006, 009, 010 (as amended); `execution.md` (amendments route-B S1b..S4); `route-b.md`; `roadmap.md`;
`migration-ledger.md`; `use-cases.md` §1, §4, §5.2; `user-scenarios.md` UX-11, UX-26; `principles.md`;
`engineering.md` (P-27..P-40); `rulings.md`; `review-register.md` rows scheduled below; `plans/phase-3.md` rulings
P3-1..P3-52, which bind here unless a P4 ruling supersedes one; the architect pre-flight of this plan (2026-11-28),
whose blocking and important findings this revision resolves.

**Placeholders.** `$SENSELAB_2X_IMPL` the code worktree, `$SENSELAB_2X_SPEC` the spec worktree, `$PYDRA_EXT` the pydra
worktree, `$SCRATCH` the cluster scratch root, `$CPU_PARTITION`, `$GPU_PARTITION` (typed H100), `$SHARED_HF_HOME`.
No identifier, user name or personal path is
written into code, data or specs (P-28).

**Branches** (P-27). Code: `2x/phase-4`, cut from `2.x` after Task 0 merges, → `2.x`. Spec: `2x/phase-4-spec` → `2.x`
(this plan, ADR amendments, register rows, ledger, `consolidation.md`, `STATE.md`). The provisional triage reference
`2x/alpha-stack-ref` and its mark `T` are retired (owner decision 33); no Phase 4 task runs parity against them.
pydra follow-ups: per-PR branches in `$PYDRA_EXT` onto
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
- **One identity rule** (ADR-002 as amended in Task 4b-2): every input keys on its registered per-type digest under
  the identity policy in force (`bytes`, `close` or user-registered, chosen in config or the API; a quantised input's
  digest embeds its hasher; the policy's `environment` mode says whether the env lock is a keyed input; pydra computes
  the checksum over the digests); matching is exact checksum equality; a type without a hasher uses exact canonical
  bytes.
- **Rationale lives in specs** (P-21, P-31): docstrings say what and how; no register, round or ruling id outside
  `specs/`.
- **Thresholds and budgets are data with a derivation** (P-17): grids, windows, peak profiles, QC bounds, fitted
  thresholds. A value fitted on one dataset lives in that dataset's profile, never in a packaged default.
- **Dataset knowledge only in dataset profiles and adapters** (P-12): task and pipeline code reads dataset facts only
  through declared profile slices; Task 8's check enforces it structurally.
- **Agreement is a standard comparison** (P2-95): hash equality, exact equality or `isclose` under run-config
  thresholds. Parity runs against the 1.x reference merged by Task 1 (P-39) or a named PR head; every parity
  evidence line names the mark it ran against.
- **Ports rewrite; they do not move** (ADR-009, P3-31): a 1.x module whose 1.x importers stay (triage's decision layer,
  tutorials, scripts, other 1.x tasks) is not `git mv`'d; its replacement is written in `packages/` and the ledger
  names the source module and mark. A module is moved only when every importer has moved; at planning none in Phase 4
  qualifies.
- **Licenses are transparent and the user's policy decides** (P-23); every new backend and env carries its license
  record in the PR that adds it (GPL parselmouth, audEERING openSMILE and NVIDIA model licenses included).
- **Weights pinned by commit** (P-4, P-16); every new catalogue entry has a 40-hex revision.
- **pydra is vendored, privately named and never edited here** (owner decisions 27-30; from Task 4d-1b).
  `senselab_core/vendor/pydra/` holds the `pydra/` tree of one commit of an `integration/senselab-r*` branch of
  the owner's pydra fork (from Task 4d-1c; nipype/pydra before), changed only by the scripted rewrite of its self-imports and import-path strings, and recorded
  in `SOURCE.json`. senselab imports it only as `senselab_core.vendor.pydra` and never imports the top-level
  name `pydra`, so a user's own pydra coexists. Every pydra change is a PR on a pydra stack, cut into an
  integration branch, and brought in by `scripts/vendor_pydra.py`, the only writer of that tree. Enforced: the
  tree id must equal the recorded one (lint and pre-commit); a commit touching the tree or the rewrite must
  change the record (pre-commit); the recorded commit must be on an integration branch and its tree, rewritten,
  must give the vendored tree (CI); the script refuses any other commit. Records name pydra's classes by the
  vendored path and do not match a plain pydra's. Tests, CI and ORCD run this copy; it is also the release form.
- **A backend submitted through the batched class has a passing batch-invariance run** (Task 0b's generated test, on
  its own env, ORCD H100); without one it goes through the unbatched class.
- **Order of work in every task** (P2-34): implement and run the local tests → review and compact by the named
  reviewer (a different model and context, P-40) → commit and push; CI green → ORCD at that SHA. Evidence is cited
  `<sha> <job id> <summary line>`.
- **GitHub CI is the quick gate:** `detect`, `pre-commit`, `core`, `senselab-lean`, `core-limits`,
  `source-digests`, `pr-models`, `core-env`, `licenses`, `worker-floor` (until Task 4d-11: `core-only` and
  `core-pydra` in place of `core`). Pipeline tests walk a plan, so they run in `core`. CI is not the exit's heavy
  evidence (owner decision 13); that is an ORCD run at the head.
- **`senselab_core.runtime` uses the vendored pydra; the kernel and the worker do not** (owner decision 26, from Task 4d-11).
  `senselab_core.kernel` and the `senselab-worker` distribution import nothing under `senselab_core.vendor` and
  run with pydra's dependencies absent (import-linter and a subprocess test). In `senselab_core.runtime`, the
  vendored pydra is imported only by `runtime/locks.py` and the pool
  adapters. No backend env installs pydra. pydra here is the vendored `senselab_core.vendor.pydra` of Task
  4d-1b, which is also the release form (owner decisions 27-29); its dependencies are core's from this task.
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
3. **A dataset profile change re-plans only what reads it.** Changing a fitted threshold or a sidecar mapping changes
   the keys of the nodes that read that slice or field and no other. Pinned in Task 8
   (`test_threshold_change_rekeys_only_its_readers`, `test_sidecar_mapping_change_rekeys_only_readers`).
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
   in every backend task (13, 14, 16, 17, 18, 19).
8. **A precision that does not fit the noise.** A precision finer than the real cross-hardware noise silently stops
   reuse (a miss, never a wrong hit); values farther apart than the precision must never share a digest; a key under one
   policy is served to another only when all its applied hashers are exact. Pinned in Task 4b-1 (`test_values_differing_beyond_precision_hash_apart`), Task
   4b-2 (`test_bytes_policy_never_served_close_result`), Task 4b-3 (`test_boundary_value_misses_never_wrong_hit`,
   `test_float_output_within_tolerance_reuses_downstream`) and Task 4b-3 Step 0's flag.

## File Structure

```
packages/senselab-core/src/senselab_core/
  kernel/absent.py                 # Absent, AbsentClass, AbsentMode (absent@1.0)               Task 2
  kernel/graph.py                  # graph@2.0: node kinds task|pipeline|route|loop, over=      Task 3
  kernel/pipeline.py               # Pipeline builder, Composable protocol, listing()           Task 4
  kernel/declare.py                # TaskSpec.absent, backend capabilities, slice kinds         Tasks 1b, 2, 8
  kernel/dataset.py                # Dataset.groups(), Dataset.layers(), IgnoredReason           Task 9
  kernel/dataset_profile.py        # DatasetProfile (dataset-profile@1.0), views, fitted slices  Task 8
  kernel/signals.py                # Accelerometry(Recording)                                    Task 10
  runtime/layers.py                # load_profile(): the one loader for run, dataset, execution  Task 7
  runtime/profiles.py, call.py     # ExecutionProfile and RunConfigFile read through layers.py   Task 7
  runtime/planner.py               # plans pipelines; unfitted slices become constant Absents    Tasks 5, 6a, 8
  runtime/bids.py, datasets.py     # full BIDS, frames, HF datasets, mappings                    Task 9
  runtime/series_io.py, stamping.py # open_series(); one stamping implementation                 Task 10
  kernel/identity.py               # content_identity, IdentityPolicy, canonical forms          Task 4b-1
  runtime/identity_policies.py, data/identity_policies.yaml, data/comparison.yaml  # bytes, close  Tasks 4b-1, 4b-3
  runtime/keys.py                  # policy slice in the key                                     Task 4b-2
  runtime/execution/executor.py    # ResultRef port/element identities, scalars, UpstreamRef.item  Tasks 4b-2, 4c
  runtime/execution/portable.py    # port identities in the recorded senselab section            Task 4b-2
  runtime/execution/fragments.py, outputs.py   # element-keyed jobs, one-element read            Task 4c
  runtime/execution/hashing.py     # pydra serializers yielding content identities              Task 4c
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
  signal/tasks/{channels,filter,rescale,crop,place}.py                                               Task 11a
  signal/tasks/envelope.py                                                                           Task 11b
  signal/tasks/{windows,spectrum}.py                                                                 Task 11c
  signal/tasks/{activity,spans,qc,summarize}.py                                                      Task 12a
  signal/tasks/{synchronize,impute,regularize,peaks}.py, signal/data/peak_profiles/                  Task 12b
  labels/membership.py                                                                         Task 16
  audio/tasks/voice_features/      # praat and opensmile backends                                Task 13
  audio/tasks/embeddings/          # speechbrain (moved in 1b), transformers (Task 14)          Tasks 1b, 14
  audio/tasks/classify/            # transformers (AST, emotion models), yamnet                  Task 16
  audio/tasks/enhancement/, scene_quality/                                                     Task 17
  audio/tasks/forced_alignment/    # qwen-aligner, mms, pasketti-phonetic                        Task 19
  audio/tasks/speaker_diarization/sortformer*, speech_to_text/{canary_qwen,qwen_asr}*          Tasks 18, 19
  audio/tasks/speaker_enrollment/                                                              Task 20c
  audio/tasks/redact/                                                                          Task 29a
  pipelines/{explore_conversation,health_measurements,voice_activity}.py                     Tasks 15, 19b
  data/catalogue.yaml, env_licenses.yaml, env_locks/, env_grouping.yaml
packages/*/tests/...               # mirrors the above
packages/senselab/tests/consolidation/members.yaml  # each former member's configuration and source digest  Task 1b
packages/senselab-core/tests/lint/{consolidation_inventory,dataset_coupling}_test.py           Tasks 1b, 8
tests/fixtures/profiles/{adult-speech-fixture,synthetic-cohort}/   # neutral dataset profiles   Task 9
specs/.../consolidation.md         # the task-level consolidation inventory (spec branch)        Task 1b
scripts/check_dataset_coupling.py  # P-12 structural check and deny-list                         Task 8
benchmarks/manifests/accelerometry.yaml   # the public accelerometry recording                   Task 10
```

**Execution order** (dependencies are authoritative): 0 → 1 → 1b (Steps 1-4) · 0 → 7 → 0b · 2 → 3 → 1b Step 5 · 3 →
4 → 4b-1 → 4b-2 (also 7) → 4c → 5 → 6a → 6b → 6c · 4b-2 → 4b-3 → 4b-4 (before 15) · 7 → 8 → 9, 10 · 10 → 11a → 11b
→ 11c → 12a → 12b · 12c (after 0b, before any new env) · 13 (1b, 12c), 14 (1b, 11c, 12c) → 15 (4b-4, 5, 9, 11a, 12a)
· 16, 17, 18 (0b, 1b, 12c), 19 (0b, 1b, 4b-4, 12c) · 19b (5, 12a) · 20c (14) · 29a (1b) · 30 (4b-3, 13-19) · 31 → 32 → 33 → 34. No task
in the order depends on a task in § Deferred (owner decision 33). Nothing in the order waits on an unmerged 1.x PR.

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
- [ ] **Step 4 (ORCD, H100):** `benchmarks/exit/orcd/step-batch.sh` (from #662): per-item time and device memory of
  `transformers` `speech_to_text` (Whisper, in process: the one packaged backend whose `handle` encodes a request
  together) at request sizes 1 to 64 and under pydra's `probe_batch`, a device out-of-memory request recorded as a
  ceiling; agreement of each output with the record's size-1 output under the run-config thresholds, reported (the
  backend is batch-variant). Record the table in `execution.md` amendment "route-B S4".
- [ ] **Step 5 (ORCD, CPU, same campaign):** `fake.echo` and `signal.resample` at 10² and 10⁴ items on the warm pool,
  recording queue-to-claim wait (R-233), each pool worker's peak RSS (R-235) and per-item time for items of 1 and 8 jobs
  (R-264). Must show, for each row to close: median wait under one `poll_s` at 10² (R-233); peak RSS at 10⁴ within 1.2×
  of 10² (R-235); per-job slope below the per-item spread (R-264). A row that fails becomes pydra follow-up F7, F8 or F9
  with the numbers.
- [ ] **Step 6:** mark #662 ready; merge `--no-ff` into `2.x`; cut `2x/phase-4` from that head. Spec commit on
  `2x/phase-4-spec`: register rows R-233, R-235, R-264 closed or re-pointed with `<sha> <job id>`; `STATE.md` log line.

### Task 1: P-39 reconciliation (and the retired provisional triage reference)

**Model:** sonnet implements; haiku verifies each ledger line against `git log`. **Tier:** none (merge, spec).
**Implements:** P-39; the owner request on open 1.x work. **Depends on:** Task 0. Repeated before Task 15, whenever a
PR in § Open 1.x work merges, and in Task 31.

- [ ] **Step 1:** `git fetch origin alpha`; merge `origin/alpha` into `2x/phase-4` (`src/` takes `alpha`'s side; the
  2.x `uv.lock` and workflows keep 2.x's side). Record the merged head as each ledger row's mark.
- [ ] **Step 2:** for every commit since `c4bb902b` under `src`, `scripts`, `tutorials`, add a ledger line
  `<commit> → <2.x handling>` naming the Phase 4 task that carries it, or "none, not ported" with the reason.
- [x] **Step 3 (provisional reference; retired by owner decision 33, 2026-12-12):** `T` is #642's head SHA, recorded
  in the ledger (it carries every stack PR's `src/` and #639's removals; the stack lacks only spec commits on #607's
  head). Create `2x/alpha-stack-ref` from the merged head plus `T`; it is never merged into `2.x`. The ledger's triage
  row gets the provisional mark `T`. Retired: no Phase 4 task takes parity against `T`; the branch is kept as a record
  only, and the triage row returns to "not ported".
- **Step 4 (retired by owner decision 33, 2026-12-12; triage is rebuilt later off the updated triage stack, so no
  Phase 4 member has a `T` mark to carry):** when the stack merges into `alpha`, redo Step 1, diff `T` against the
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
  spec commit. Amended 2026-12-12 (owner decision 33): those tasks are in § Deferred; the classification stands as
  the record of what audio_analysis and triage hold.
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
  ports), so every re-key of a shipped task lands once. It also renames the metrics `wer`, `der`, `eer`,
  `span_f1` and `resample_error` to `metrics.wer`, `metrics.der`, `metrics.eer`, `metrics.span_f1` and
  `metrics.resample_error` (controller ruling, 2026-11-28). Tests:
  `test_bare_task_names_refused_naming_replacement`, `test_member_speaker_embeddings_parity` (Phase 3's recorded
  outputs at its parity configuration), `test_unsupported_layers_refused_at_plan` (amended 2026-11-30: after the one-vector ruling it is
  `test_embeddings_params_admit_one_vector_only`, values refused when the task is configured; the plan-time check of
  `supports` is core's `test_unsupported_param_value_refused_at_plan`).
- [ ] **Step 6: Failing test, then implement:** `consolidation_inventory_test.py`:
  `test_every_open_group_names_an_owner_task`, `test_closed_group_members_absent_from_registry`,
  `test_open_group_count_never_increases`, `test_member_source_digest_matches_reference` (a changed member source
  reopens its group). Run `uv run --no-sync pytest packages/senselab-core/tests/lint/consolidation_inventory_test.py
  packages/senselab/tests/api_test.py -m "logic or contract"`.
- [ ] **Step 7:** review, compact, commit the spec on `2x/phase-4-spec` and the code on `2x/phase-4`; push; CI green.
  design §6.1 amendment: task rows live in `consolidation.md`.
- [x] **Step 8 (orcd, before Task 1b closes):** a usecase run at the head: `audio.embeddings` at its defaults over Phase
  3's parity items, vectors compared with Phase 3's recorded outcomes under the run-config `isclose` thresholds; and
  C-20's member (`resample_audios`) against `signal.resample`@3 (the kaiser_best kernel, owner ruling 2026-12-01).
  Cited `<sha> <job id> <summary>` with the mark.
  Evidence: `76fddd3a` 31229543 `audio.embeddings` (backend `speechbrain`, defaults) over the 10 held-out
  `librispeech-speaker-trials` items against 1.x at alpha `c4bb902b`, and
  `signal.resample`@3 over 16000 to 8000, 44100, 22050 and 11025 to 16000, and 16000 to 44100 (10 held-out speech items
  each, plus seeded noise and a chirp at the three derived source rates) against 1.x `resample_audios` at PR #660's
  head `87401965` (float64; provisional mark in `members.yaml`), every output within the packaged thresholds
  (`embedding` atol 0.1, `samples` atol 1e-6): 19 of 19 checks passed. Code CI: run 46733816652 at `76fddd3a`.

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
- `Composable` (kernel protocol): `spec: TaskSpec`, `params` (a `Params` mapping or a params model), `backend_params`,
  `model` (its `str` is the text form). Every `ConfiguredTask` (which gains `backend_params`) and every `Pipeline`
  satisfies it. A pipeline's `spec` is its name, its graph digest as the version, its inputs and its typed outputs.
- `Pipeline(name: str, *, registry: Registry = REGISTRY)`; `input(name: str, type: str) -> Port`; `add(node:
  Composable, *, id: str | None = None, over: str | None = None, **inputs: Port | Mapped | Gathered | list[Port]) ->
  NodeRef` (a `list[Port]` builds `collect` edges in list order); `map(port: Port) -> Mapped`; `gather(port: Port) ->
  Gathered`; `route(when: Port, then: "Pipeline", otherwise: "Pipeline | None" = None, *, id: str | None = None,
  **inputs) -> NodeRef` (the two-case form: `cases` with the one case id `then`); `cases(*cases: tuple[str, Port,
  "Pipeline"], otherwise: "Pipeline | None" = None, id: str | None = None, **inputs) -> NodeRef`, each case an
  `(id, gate, pipeline)` triple whose id is the route's `RouteCase.id` (distinct, never `otherwise`); `loop(body:
  "Pipeline", *, until: str, carry: Mapping[str, str], max_rounds: int | None = None, id: str | None = None,
  **inputs) -> NodeRef` (`carry` is required and names at least one pair); `output(**ports: Port) -> None`;
  `graph(*, validate: bool = True) -> Graph` (raises `PipelineError` carrying the issues when it does not validate);
  `Pipeline.from_graph(name, graph, *, registry) -> Pipeline`; `listing() -> str`; `spec -> TaskSpec` (a computation
  that never raises; `Composable` is a static protocol, not `runtime_checkable`); `input(name, type, absent=None)`
  takes `accept` or `drop`.
- Build-time checks (one mechanism). `add` refuses an unknown or missing input (with the closest names), a port of
  another pipeline and an empty or mapped `collect` list; then every `add`, `route`, `cases` and `loop` builds the
  candidate graph (current nodes and edges plus the new ones), checks it against the registry (types resolved, every
  edge, gates, reserved ids, nested levels: `over`, a per-element output, `route_outputs_differ`, `until_not_bool`,
  `carry_unknown_port`) and adds the node only if the node has no issue of its own, so a graph valid at the root is
  refused as a node when it is not valid nested, and a refused call leaves the pipeline as it was. `Port.type` is the
  resolved type (a `like` output takes the wired type). `graph()` checks the whole document.
- `NodeRef.out.<port>` returns a `Port`; an unknown port raises `UnknownPort` (an `AttributeError`) at the call with
  close-match suggestions.
- `sl.validate(target: Pipeline | Graph | str | Path | Mapping, registry=None) -> list[GraphIssue]`, no planning;
  `sl.plan` and `sl.run` take a `Pipeline` as its checked graph; `sl.packaged_pipelines(package="senselab.pipelines")`
  lists the modules' built pipelines as `{name, inputs, outputs, listing}` (a function, not `describe`, because
  `senselab.pipelines` is the package of the builders); `typed_outputs(graph, registry)` in `kernel/graph.py` gives
  `validate`'s output types and issues.

- [ ] **Step 1: Failing tests:** `test_design_example_builds_and_validates`, `test_pipeline_is_composable_node`,
  `test_from_graph_round_trips`, `test_list_into_item_port_without_map_is_type_error`, `test_unknown_port_suggests`,
  `test_listing_shows_each_level_without_running`, `test_route_is_two_case_form_of_cases`,
  `test_list_of_ports_builds_collect_edges`, `test_cases_take_an_id_per_case`,
  `test_nested_graph_rules_are_reported_when_the_node_is_added`, `test_loop_always_carries_explicitly`,
  `test_packaged_pipelines_lists_each_modules_ports_and_listing`, `test_every_structural_rule_holds_at_add`,
  `test_like_outputs_carry_the_wired_type`, `test_input_absent_modes_are_set_on_input_and_kept`,
  `test_spec_never_raises_and_composable_is_a_static_protocol`.
- [ ] **Step 2: Implement; run** `uv run --no-sync pytest packages/senselab-core/tests/kernel/pipeline_test.py packages/senselab/tests/facade_test.py -m "logic or contract"`.
- [ ] **Step 3:** review, compact, commit `feat(core): Pipeline builder`; push; CI green.

### Task 4b-1: The identity kernel: identity policies as registered per-type hashers

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract. **Implements:** owner decisions 14, 15 and 17
(an identity policy is a set of registered per-type hashers, nothing more); the identity projection P-14 needs.
**Depends on:** Task 4.

**Files:** `kernel/identity.py`, `runtime/identity_policies.py`, `runtime/data/identity_policies.yaml`
(`identity-policies@1.0`), `runtime/call.py` (`bind_input` calls `content_identity`),
`tests/lint/identity_ignore_test.py`; tests `kernel/identity_test.py`, `runtime/identity_policies_test.py`.

**Interfaces:**
- `content_identity(value: object, hasher: TypeHasher | None = None) -> InputIdentity`: the rule `bind_input` applies
  today (`runtime/call.py:462-466`), moved to the kernel; with a hasher, `content:` + sha256 of `canonical_form(value,
  hasher)`. A decoded source keeps its byte identity under every policy (ADR-002 source rule).
- `IdentityPolicy(Formatted)`, `format = "identity-policy@1.0"`: `name: str`, `types: Mapping[str, TypeHasher]` (by
  kernel type `<name>@<major>`); a type without an entry hashes its exact canonical bytes. `TypeHasher(Frozen)`:
  `canonical: Literal["exact", "quantised"]`, `precision: Mapping[str, Grid]` (field pattern → grid). `Grid(Frozen)
  {step: float, relative: float}`: the policy's tolerance expressed as a precision, as `np.allclose`'s `atol` and
  `rtol`. `digest()` covers all of it. There is no comparison and no threshold in a policy: matching is pydra's exact
  checksum comparison over these digests.
- **Canonical form at precision (one bucket rule):** for a float field the bucket of `x` is `floor(x / step)` while
  `|x| <= step / relative`, and the signed index `sign(x) · (S + floor(log(|x| · relative / step) / log(1 + relative)))`
  above it (`S` the seam index), so a mixed tolerance keeps its relative bound; an integer field (e.g. `*_ns`) uses
  integer floor division by an integer step offset by half a step, so edges never sit on frame multiples; NaN is its
  own bucket; `-0.0` is `0.0`; indices are Python ints. The canonical form holds bucket indices, not rounded floats, so
  outputs that differ by far less than the precision (one process on two hardware platforms) give the same bytes.
- **Identity projection:** `identity-policies@1.0` carries, for every policy, a per-type `ignore: [<field pattern>,
  ...]`; `audio@3`, `recording@3`: `[identity, anchor.*]` (P-14: a recording's identity is its samples, not its place).
  The lint requires every type with an `identity` leaf to list it.
- **Packaged policies** (names disjoint from `ReusePolicy`): `bytes` (every type `exact`) and `close`, whose hasher for
  each type takes its precision from that type's existing tolerances in `runtime/data/comparison.yaml` (each `close`
  field's run-config threshold: `atol` → `step`, `rtol` → `relative`; already derived and reviewed), and whose entry is
  `exact` for a type already bytewise stable across hardware (e.g. the float64 path). Until Task 4b-3 lands, `close` is
  not shipped and the default is `bytes`. `register_identity_policy(policy)` registers a user policy (user types included).
- `policy_slice(applied) -> str`: the digest of the non-exact hashers applied, by kernel type, one constant when all
  are `exact` (no policy name); Task 4b-2 builds the key's slice from it per port.

- [ ] **Step 1: Failing tests:** `test_content_identity_equals_bind_input_rule`, `test_file_backed_identity_ignores_path`,
  `test_source_identity_is_bytes_under_every_policy`, `test_mixed_tolerance_uses_relative_grid_above_the_seam`,
  `test_bucket_edges_not_on_frame_multiples`, `test_nan_and_negative_zero_canonical`, `test_large_value_bucket_no_overflow`,
  `test_close_audio_identity_ignores_bytes_identity_field`, `test_identity_ignores_anchor` (two equal-sample elements at
  two spans hash equal), `test_type_without_hasher_uses_exact_bytes`, `test_values_differing_far_below_precision_hash_equal`,
  `test_values_differing_beyond_precision_hash_apart`, `test_all_exact_slice_is_one_constant`,
  `test_identity_leaf_listed_in_ignore` (lint).
- [ ] **Step 2: Implement; run** `uv run --no-sync pytest packages/senselab-core/tests/kernel/identity_test.py packages/senselab-core/tests/runtime/identity_policies_test.py packages/senselab-core/tests/lint/identity_ignore_test.py -m "logic or contract"`.
- [ ] **Step 3:** review, compact, commit `feat(core): identity policies as registered per-type hashers`; push; CI
  green. Spec: ADR-006 rows `identity-policy@1.0`, `identity-policies@1.0`.

### Task 4b-2: Content keys on every edge, under `bytes`

**Model:** opus implements (keys); fable reviews (ADR-002). **Tier:** logic, contract (`core-pydra`). **Implements:**
owner decisions 14 and 17 on every edge, under the `bytes` policy; the policy slice in the key. **Depends on:** Tasks
4b-1, 7.

**What blocks it today (verified at `origin/2.x` `cb1a40f7`):** `runtime/execution/runner.py:243-244`
(`_NodeKey.identities`) keys a feed by `port_output_identity(key_digest, port)`, and nothing records an output's
content.

**Files:** `runtime/keys.py`, `runtime/execution/runner.py` (`_NodeKey.identities`), `runtime/execution/executor.py`
(`ResultRef.port_identities`), `runtime/execution/portable.py` (the recorded `senselab` section),
`senselab_worker/codec.py` (the worker writes port identities), `runtime/provenance.py`; tests
`runtime/execution/content_keys_test.py`, `runtime/keys_test.py`.

**Interfaces:**
- The worker writes, for every output port, its `content_identity` under the run's policy into
  `ResultRef.port_identities` and into the entry's recorded `senselab` context section beside `output` (so a chase
  reads `context.json` only).
- `_NodeKey.resolved` takes every upstream input's identity from the source result's `port_identities` (a `collect`
  port is `gather_identity` over its sources' entries in position order). Graph inputs keep their bound exact identity
  until Task 4b-3's `graph_input_identity`, which equals the rule under `bytes`.
  The job checksum is senselab's key over these digests (pydra's `record_checksum` role); `find` is pydra's exact
  address lookup, and several candidates at one checksum only mean other roots or contexts. `port_output_identity` is
  deleted.
- **The policy slice:** the logical key carries `keys.identity_slice`, per upstream-fed port the hasher digests of the
  values it read. A key whose applied hashers are all exact is one key under every policy and its entry serves all of
  them; any other key embeds its hashers and is reached only by a run applying the same ones. The policy's name and
  full digest go to provenance (`senselab:identityPolicy`, beside `senselab:reusePolicy`).
- **Twins:** senselab serves twins (`runner.py:517`, `:554`, `_Batch.served`), and a twin is a job with the same
  checksum, so the same policy digests of its inputs; nothing else is compared.
- ADR-002 amendment: one identity rule: an input's identity is its registered per-type digest under the identity policy
  in force; a job's checksum is the key over those digests and the policy slice; matching, twin sharing and the L3 stop
  are exact checksum equality; a miss happens only when a type's precision is finer than the real noise, never a wrong
  hit; keys below a node not yet run are unknown at plan time. ADR-010 amendment: every execution and reuse records the
  identity policy (name and digest).

- [ ] **Step 1: Failing tests:** `test_every_result_records_port_identities`, `test_recomputed_equal_output_cuts_off_downstream`,
  `test_source_only_job_has_one_key_under_every_policy`, `test_policy_change_for_unread_type_does_not_rekey`,
  `test_policy_name_is_not_in_the_key`, `test_bytes_policy_never_served_close_result` (fake `close` hasher),
  `test_twin_is_equal_checksum`, `test_pydra_hash_change_does_not_rekey` (monkeypatched `hash_object`),
  `test_outputs_independent_of_input_anchor` (generated contract, fake tasks), `test_policy_recorded_in_provenance`.
- [ ] **Step 2: Implement; run** `uv run --no-sync pytest packages/senselab-core/tests/runtime/execution/content_keys_test.py packages/senselab-core/tests/runtime/keys_test.py -m "logic or contract"` (CI `core-pydra`).
- [ ] **Step 3:** review, compact, commit `feat(core): content keys on every edge`; push; CI green. Spec: ADR-002 and
  ADR-010 amendments; the store identity tag bumped (every key changes once; P-14).

### Task 4b-3: The `close` policy, checked across hardware

**Model:** opus implements; fresh opus reviews. **Tier:** logic, contract, ORCD. **Implements:** owner decisions 14,
15 and 17 (the shipped `close` policy from `comparison.yaml`'s tolerances, user policies through config and API).
**Depends on:** Task 4b-2. Lands before Task 15. The shipped `close` keeps `environment: {"*": "context"}`; Step 0's cross-hardware table is read under `context`.

**Files:** `runtime/data/identity_policies.yaml` (`close`), `config-derivations.md`, `benchmarks/identity/noise.py`;
tests `runtime/execution/close_policy_test.py`.

- [ ] **Step 0 (ORCD, H100 and a CPU partition):** `benchmarks/identity/noise.py` runs the Phase 3 fixtures through
  every shipped backend on both classes and reports, per type, whether its outputs still differ across hardware under
  `bytes`, the largest difference per field, and the fraction of outputs whose digest under `close` is equal on the two
  classes. Must show the table. A type whose difference exceeds its `comparison.yaml` tolerance is flagged to the
  owner (the only owner touchpoint); a type that does not differ needs nothing beyond `bytes`. The table also has a
  row showing that identical stored bytes give identical `close` digests on both classes, values in the relative
  (logarithmic) bucket region included: `numpy.log` and `math.log1p` are not correctly rounded, and the pool job and
  the coordinator may compute identities on different hosts.
- **Graph inputs under the policy (before Step 3's default flip).** One function,
  `keys.graph_input_identity(manifest_identity, value, policy)`, returns the `InputRef` (`identity`, `hasher`) of the graph input: `manifest_identity` unchanged when the effective hasher is exact (every file, text, and every value under `bytes`) and `content_identity(value, policy)`
  otherwise. It is called where a graph input enters a key: `_NodeKey`, the
  graph-input branch of `node_fragment`, and `fragment_keys`/`plan_nodes`. `bind_input`, `InputManifest`, the plan
  hash and `datasets.py` do not change; `PlanFragment` maps key identity to manifest identity for graph inputs, so
  `fragment_jobs` still finds the value. Tests: `test_in_memory_graph_input_within_tolerance_hits_under_close`,
  `test_manifest_and_plan_hash_independent_of_policy`, and 4c's `test_element_identity_equals_graph_input_identity`
  under `bytes` and `close`.
- **User policies** are selected or registered through the run config's `identity` section (Task 7, so the choice is
  in `config_hash`) or `sl.register_identity_policy` and `sl.use(identity_policy=...)`, which put the same document into
  the run's merged config.

- [ ] **Step 1: Failing tests:** `test_float_output_within_tolerance_reuses_downstream` (once per packaged type, noise
  far below precision), `test_boundary_value_misses_never_wrong_hit` (a value just across a bucket edge misses and
  reruns; values farther apart than the precision never share a digest), `test_user_registered_policy_changes_keys`,
  `test_close_precisions_come_from_comparison_tolerances`, `test_bytewise_stable_type_is_exact_under_close`.
- [ ] **Step 2: Implement; run** `uv run --no-sync pytest packages/senselab-core/tests/runtime/execution/close_policy_test.py -m "logic or contract"` (CI `core-pydra`).
- [ ] **Step 3:** review, compact, commit `feat(core): the close identity policy`; push; CI green; the default policy
  becomes `close`.

### Task 4b-4: Time tolerance in frames, then the default flip to `close`

**Model:** opus implements; fresh opus reviews. **Tier:** logic, contract, env, ORCD. **Implements:** the owner ruling
of 2026-12-11: a time produced on a model's frame grid is compared to within N frames of that model, not to within an
absolute time. **Depends on:** Task 4b-3 (its Step 0 flagged `transcript@2`: word edges 20 ms apart across hardware,
one Whisper frame, against the 1 ms `time_ns` bound). Lands before Task 15.

**Files:** `kernel/results.py`, `kernel/time.py`, `kernel/identity.py` (`FrameGrid`, `TIME_STEP_FIELD`),
`kernel/content.py`, `kernel/wire.py`, `runtime/compare.py`, `runtime/identity_policies.py`,
`runtime/data/comparison.yaml`, `runtime/data/identity_policies.yaml`, the `transformers`, `crisperwhisper` and
`pyannote` backends, `benchmarks/identity/noise.py`, `config-derivations.md`, `migration-ledger.md`.

**Interfaces:**
- **The step.** `transcript@3`, `intervals@2` and `events@2` carry `time_step_ns: TimeStep` (a positive integer ns,
  compared exact): the step of the model grid their times lie on, or the resolution a person wrote them at. A
  transcript with a timed span states one; an untimed transcript may not. It is a resolution: a time need not be a
  multiple of it (crisperwhisper puts a short gap's edges at its midpoint). `transcript@2`, `intervals@1` and
  `events@1` are retired (`WireFormatRetired`). A time not on a model grid (a transcript's `extent`, an annotation
  span, a time map, a recording's timestamps) keeps `time_ns`.
- **Frame tolerance.** `comparison.yaml` gains the rule `{close: frames, frames: <n>}`: within `n` steps of the
  `time_step_ns` of the value holding the field (`atol` `n * time_step_ns`, `rtol` 0). `n = 1` for every span and turn
  column (derivation in `config-derivations.md`). The run config's `thresholds.<type>.frames` sets it (hashed,
  default comparison.yaml's; 0 is exact, so an exact config is exact under P2-95); comparisons and parity decisions
  record the frames used. Amended 2026-12-12 (review I-3).
- **Identity.** A `frames` rule becomes a `FrameGrid(frames=n)` precision of the `close` hasher; `TypeHasher.grid(path,
  time_step_ns)` resolves it per value to `Grid(step=n * time_step_ns, relative=0)`, so an integer time takes the
  integer rule (buckets centred on multiples of the step, bit-identical on every host, no logarithm). No bucket is
  wider than the tolerance; the step is hashed exact, so values on two grids never share an identity. The hasher
  digest holds `n`, not the step, so `policy_slice` and the hasher digests of every other type are unchanged.
- **Backends.** Each fills the step from its model: `transformers` from the loaded pipeline (`chunk_length /
  max_source_positions`, its `time_precision`), `crisperwhisper` from the pinned snapshot's `preprocessor_config.json`
  and `config.json`, `pyannote` from the segmentation model's frame step (`receptive_field_size(2) -
  receptive_field_size(1)` at `hparams.sample_rate`). Stubs declare the same geometry; env tests check it on the
  pinned models. Backend versions bump to `2`.
- **Noise tool.** File-backed samples leave the stored-bytes row (libsndfile's PEAK chunk stamps each write); frame
  grids leave the edge row (integer buckets); the bucket-edge pairs stay. `differences` reads a frame tolerance at the
  value's step.

- [ ] **Step 1: Failing tests:** `test_transcript_spans_within_a_frame_hit_under_close`,
  `test_transcript_spans_more_than_a_frame_apart_miss`, `test_two_time_steps_never_hit`,
  `test_a_frame_bucket_is_never_wider_than_its_tolerance`, `test_a_frames_rule_is_within_frames_of_the_values_own_step`,
  `test_times_on_a_model_grid_declare_a_positive_integer_step`, each backend's
  `test_every_transcript_states_the_models_timestamp_step` / `test_turns_state_the_segmentation_models_frame_step` and
  its env test on the pinned model, `test_file_backed_samples_are_not_in_the_stored_row`,
  `test_a_transcript_is_flagged_only_beyond_one_frame`.
- [ ] **Step 2: Implement; run** the touched files, `-m "logic or contract"`.
- [ ] **Step 3 (ORCD, H100 and a CPU partition):** Task 4b-3's Step 0 again at this task's head (fresh clone, the
  canonical site profile, `SENSELAB_CACHE` in the campaign). Must show the table with no type over its tolerance.
- [ ] **Step 4:** when Step 3 shows no type over its tolerance, the default policy becomes `close` (Task 4b-3's Step 3);
  a type still over is reported to the owner and the default stays `bytes`. The table shows each type's `close`
  digest share beside its flag: a time moved by one frame is within tolerance for comparison but a miss for reuse,
  never a wrong hit (owner ruling 2026-12-11, accepted with `n = 1`). Step 3 at c44ba519a showed no type over its
  tolerance (transcript share 0.875, embedding 0.000), so the default is `close`.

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
  job; `signal.place` (Task 11a) restores the parent clock. Elements of one list with equal checksums are twins and run
  once (R-305 closed for this case). ADR-010: provenance records the `ElementRef` an element job read.

- [ ] **Step 1: Failing tests:** `test_element_identity_equals_graph_input_identity`,
  `test_equal_samples_at_two_spans_share_one_job`, `test_worker_reads_one_element_without_decoding_the_list` (recorded
  store reads), `test_fragment_refuses_element_with_other_identity`, `test_element_job_named_by_row_and_item`,
  `test_gate_output_is_bool_in_coordinator`, `test_absent_gate_reaches_pydra_as_absent`.
- [ ] **Step 2: Implement; run** `uv run --no-sync pytest packages/senselab-core/tests/runtime/execution/element_identity_test.py packages/senselab-core/tests/runtime/execution/one_element_read_test.py -m "logic or contract"` (CI `core-pydra`).
- [ ] **Step 3:** review, compact, commit `feat(core): element splits, result scalars and one-element reads`; push; CI
  green. Spec: ADR-010 amendment; R-208 closed; R-305 updated.

## The pydra alignment block (Tasks 4d-0 .. 4d-13, with 4d-1b..4d-1g; owner decisions 18-29)

One pydra job per senselab job, keyed by pydra. Each compiled node is the task the pool runs; its inputs are typed
references (`PortRef`, `ElementRef`, `InputRef`) and one `call: CallIdentity`, each with a registered digest
(`register_digest(..., versioned=False)`); pydra's `record_checksum` over them is the job's checksum in the graph
runner, the pool and the store. An exact input's digest is the same under every identity policy and a quantised one
embeds its hasher, so the all-exact sharing rule holds without a slice field. Placement, run settings and the
lookup context travel in an unkeyed input; the provider's name is unkeyed. The identity policy says, per backend,
whether the worker's env lock is a keyed input (`environment: keyed`) or stays in the entry's slot (`context`, the
default). The job is carried as JSON, the worker
reads its inputs, and the coordinator reads no port value. The store identity is bumped once, in 4d-2
(`senselab-identity@5`), with golden records. Audit: `briefs/pydra-duplication-audit.md` (items 1-23); the pydra
API gaps for the r12 cut: `briefs/pydra-gap-audit-r12.md` (G-18..G-22, plan changes P-1..P-8).

### Task 4d-0: Reproduce the unverified audit items and the record probes

**Model:** opus implements; fresh opus reviews. **Tier:** logic, contract (`core-pydra`). **Implements:** audit
items 3-6 as failing tests; the record and pool probes. **Depends on:** Task 4c merged.

**What blocks it today:** items 3 (F-1), 4 (F-14), 5 (F-7) and 6 (F-2) are derived from reading. A fix without a
reproduction has no red test.

**Files:** tests only: `st/runtime/execution/driver_serve_test.py`, `st/runtime/execution/storage_bound_test.py`,
`st/runtime/execution/terminal_states_test.py`, `st/runtime/execution/twin_key_test.py`,
`st/runtime/execution/pydra_record_probe_test.py`.

**Interfaces:** none. Each test is committed `xfail(strict=True)` with its audit item in the reason; a test that
passes is deleted and its item struck in this plan, with one line in `review-register.md`.

- [ ] **Step 1: Failing tests.**
  - Item 3: `test_driver_takes_next_candidate_after_a_skip`, `test_reuse_record_names_the_context_whose_bytes_were_served`
    (the entry replaced between `stored()` and `read()` through a store hook, no timing),
    `test_hit_in_read_only_root_is_served_without_a_worker` (recorded pool submissions),
    `test_refused_candidate_marks_the_job_replace`.
  - Item 4: `test_root_senselab_accepts_is_accepted_by_the_pool` (injected probe, delay between the profile's value
    and the bound), `test_measured_delay_reaches_lease_settings`.
  - Item 5: `test_aborted_run_logs_no_blocked_for_jobs_nothing_blocked`, `test_status_not_done_after_no_progress`,
    `test_block_under_a_failed_parent_is_recorded`.
  - Item 6: `test_bucket_keyed_twin_is_served_by_the_driver` (recorded submissions),
    `test_job_has_one_key_digest_in_its_events`.
  - Probes: `test_record_of_senselab_typed_input_names_no_distribution` (expected red),
    `test_node_outputs_independent_of_consumers` (expected red), `test_user_packages_setting_rekeys` (records the present behaviour;
    asserts the present behaviour, not xfail), `test_registered_digest_applies_inside_a_list` (green; pins what the
    gather relies on), `test_node_class_job_runs_on_the_pool_with_equal_checksum` (a fake provider; decides 4d-7's
    shape), `test_pool_report_loads_no_output_member` (recorded store reads; expected red: F-21),
    `test_unkeyed_input_is_absent_from_the_record` (expected red: E-3),
    `test_provider_name_is_absent_from_the_record` (expected red: E-4),
    `test_unset_input_is_absent_from_the_record` (green; pins what `environment: context` relies on).
- [ ] **Step 2: Run** `uv run --no-sync pytest <the five files> -m "logic or contract"`, one file at a time.
- [ ] **Step 3:** review, commit `test(core): reproduce the pydra alignment defects`; push; CI green.

**Spec amendments:** `review-register.md`: one row per item, `reproduced` or `not reproduced`.

### Task 4d-1: pydra E-1, E-2, E-3, E-4, F-21 and the r5 cut

**Model:** opus implements; fresh opus reviews (one PR each). **Tier:** pydra's own tests (`debug`, `cf`; F-21 on
Slurm too); senselab `core-pydra`. **Implements:** upstream E-1, E-2, E-3, E-4, F-21 (§ pydra follow-ups). **Depends on:**
4d-0 (its probes red).

**Files:** in `$PYDRA_EXT`, PRs on stack E (above #1120) and stack F (top), each copied onto the integration
branch: `pydra/utils/digest.py`, `pydra/utils/identity.py`, `pydra/engine/context.py`,
`pydra/compose/base/field.py` and `task.py` (`_checksum_inputs`), `pydra/engine/resident.py` (`ProvidedBy`,
`Provided`), `pydra/workers/pool/pool.py` (`_result`),
RFC 0004 §3.1, §4.1 and RFC 0005 §5. In senselab: `pyproject.toml:102` (the pin).

**Interfaces:**
- E-1: `register_digest(type_, fn, *, replace=False, versioned=True)`. With `versioned=False` the type's
  `<tag>@<n>` is its whole identity: `library_values` leaves its distribution out, at any depth. Default unchanged.
- E-2: the record of a task with a declared version whose walk recorded no reference has empty
  `walk.user_packages` and `walk.library_packages`, whatever `PYDRA_USER_PACKAGES` holds. With the variable unset
  the record is unchanged, so E-2 moves no checksum.
- E-3: `arg(keyed=False)`: the input is carried with the job and absent from `inputs` of the record, from
  `library_values` and from twin comparison. Default `True`.
- E-4: `Annotated[T, ProvidedBy(name, keyed=False)]` (`ProvidedBy.keyed`, default `True`; `Provided[T, name]` stays
  the keyed form): the field is left out of
  `task.provided` (`identity.py:138-146`); a record with no keyed provided field has no `provided` at all, as today.
- F-21: the pool reports a committed job as its `Committed` (entry address) without reading an output member; a
  caller reads what it needs through the store.

- [ ] **Step 1: Failing tests (pydra):** `test_unversioned_registered_type_adds_no_dist_value`,
  `test_versioned_default_keeps_dist_value`, `test_unversioned_type_inside_list_adds_no_dist_value`,
  `test_record_equal_on_editable_and_index_install`, `test_versioned_task_record_ignores_user_packages`,
  `test_unversioned_task_record_keeps_user_packages`, `test_unkeyed_input_is_not_in_the_record`,
  `test_jobs_differing_only_in_unkeyed_input_are_twins`, `test_unkeyed_input_reaches_the_worker`,
  `test_unkeyed_provided_field_is_not_in_the_record`, `test_keyed_provided_default_unchanged`,
  `test_unkeyed_provider_still_loads_and_is_resident`,
  `test_pool_report_reads_no_output_member` (recorded reads), `test_committed_report_names_the_entry`.
- [ ] **Step 2:** five PRs; cherry-pick onto the integration branch and cut `integration/senselab-r5`. senselab
  takes the cut in Task 4d-1b (`scripts/vendor_pydra.py`). At that refresh the 4d-0 probes of
  E-3 (`test_unkeyed_input_is_absent_from_the_record`), E-4 (`test_provider_name_is_absent_from_the_record`) and
  F-21 (`test_pool_report_loads_no_output_member`) go green, and `test_user_packages_setting_rekeys` is inverted to
  `test_user_packages_setting_does_not_rekey`. The E-1 probe (`test_record_of_senselab_typed_input_names_no_distribution`)
  and `test_node_outputs_independent_of_consumers` stay red until 4d-2, which registers senselab's types
  `versioned=False` and gives each node class outputs that are a function of its task spec.
- [ ] **Step 3:** review each PR; pydra's CI green on the r5 cut. No senselab commit in this task.

**Spec amendments:** `pydra-extension-points.md` (the four options, the report); plan § pydra follow-ups rows.

### Task 4d-1b: pydra is vendored as `senselab_core.vendor.pydra`

**Model:** opus implements; fresh opus reviews. **Tier:** logic, contract; ORCD (CPU, one job; one Slurm pool
worker). **Implements:** owner decisions 27-30. **Depends on:** 4d-1 (the integration branch's r5 cut). Tasks 4d-2
and later reach pydra only through this copy.

**What blocks it today:**
1. `pyproject.toml:102`: pydra is a git dependency at a commit; every install, CI job and ORCD `uv sync` clones
   and builds it, a built senselab names a pydra no index has, and it would replace a user's own pydra.
2. pydra names itself in 309 absolute import lines (73 files), in strings it imports or launches by, and in two
   comparisons on module-name parts; a copy under another name needs all of them changed, and none by hand.
3. Nothing ties the pydra senselab runs to a commit of an `integration/senselab-r*` branch, and nothing stops an
   edit of pydra inside senselab once a copy exists.

**Files:** `sc/vendor/__init__.py`, `sc/vendor/pydra/**` (written by the script only), `sc/vendor/pydra/LICENSE`,
`sc/vendor/pydra/SOURCE.json`, `scripts/vendor_pydra.py`, `scripts/pydra_rewrite.py` (the rewrite, importable),
`scripts/check_vendored_pydra.py`; every pydra importer: `sc/runtime/execution/{runner,warm,portable,absence,
hashing}.py`, `sc/testing/pools.py` and the tests that import pydra; `pyproject.toml` (`[tool.uv.sources]` and the
pin hook lose `pydra`; ruff and mypy `exclude`), `packages/senselab-core/pyproject.toml:14` (the `pydra` extra
lists pydra's dependencies), `uv.lock`, `.pre-commit-config.yaml`, `packages/ruff.toml`, `.importlinter`,
`.github/workflows/2x-tests.yaml`, `scripts/data/license_policy.yaml`,
`packages/senselab/src/senselab/data/env_licenses.yaml:508-510`, `scripts/check_local_paths.py`,
`scripts/check_host_identity.py`, `scripts/check_source_digests.py`, `scripts/check_size_budgets.py` with
`scripts/data/size_budget.yaml` (the vendored tree named as third-party), `benchmarks/exit/orcd/step-prepare.sh`,
`st/runtime/execution/conftest.py` (the skip reads pydra's dependencies, not pydra), `st/lint/dependencies_test.py`,
`st/lint/pydra_move_fence_test.py` (its name for pydra); tests `st/lint/vendored_pydra_test.py`,
`st/lint/pydra_rewrite_test.py`, `st/lint/vendor_pydra_script_test.py`,
`st/runtime/execution/vendored_pydra_runs_test.py`.

**Interfaces:**
- **The copy.** `sc/vendor/pydra/` is pydra's `pydra/` directory at one commit, passed through `pydra_rewrite`, with
  pydra's `LICENSE` and `SOURCE.json` beside it. No separate distribution and no workspace member: `pydra/` has no
  `__init__.py` (a namespace package), so it sits under the regular package `senselab_core.vendor`. It is imported
  only as `senselab_core.vendor.pydra`; the top-level name `pydra` is imported nowhere in senselab, so a user's
  own pydra, of any version, coexists and is never touched.
- **`pydra_rewrite.rewrite(tree) -> tree`** changes every way pydra names itself as code, at copy time. It works on
  `ast` node positions and `tokenize` tokens of each `.py` file, never on raw text, changes no formatting, and is
  deterministic. `ROOT = "senselab_core.vendor.pydra"`. Every token that holds the word `pydra` falls in exactly one
  class; a token in none raises `UnclassifiedSelfName` (file, line, token) and nothing is written.

  | Class | What it is | Rule | Sites at `bfdcfcdc` |
  |---|---|---|---|
  | I1 | `from pydra[.x] import ...` | the module path gains `senselab_core.vendor.` | 309 lines, 73 files |
  | I2 | `import pydra[.x]` | `as n`: the path is prefixed. No `as`: `import senselab_core.vendor.pydra[.x]`, then `from senselab_core.vendor import pydra` on the next line, so the name `pydra` stays bound | `environments/base.py:24`, `utils/general.py:25`, `workers/base.py:13` |
  | P1 | a string token that is wholly a dotted path, optionally `:attr`, and resolves to a module or package of the copied tree | prefixed | `workers/pool/substrate.py:247` (the worker's `-m` module), `workers/pool/beater.py:20`, `scripts/cli.py:259, 265, 271`, `utils/general.py:626` (`_NOT_PLUGINS`), `workers/pool/worker.py:2453, 2488` (`sys.modules` lookups) |
  | P2 | the static head of an f-string that is a dotted path ending in `.` and resolves to a package | prefixed | `utils/general.py:773` (`import_module(f"pydra.compose.{...}")`) |
  | P3 | the bare root `"pydra"` as an argument of `importlib.resources.files`, `import_module`, `__import__` or `find_spec`, or an element of `LIBRARY_PACKAGES` | replaced by `ROOT` | `utils/messenger.py:20, 26`; `utils/hash.py:115` |
  | P4 | a list or tuple of string literals starting `"pydra"` that spells module-name parts, compared with a slice that has no fixed length (`parts[:-1]`) | `"pydra"` becomes the three parts of `ROOT` | `workers/base.py:97`, `environments/base.py:243` |
  | P5 | code text inside a string: `from pydra.x import`, `import pydra.x` or `-m pydra.x`, the path resolving in the tree | the path is prefixed, inside the token | `workers/slurm.py:264, 569`, `workers/sge.py:360`, `engine/lease.py:1643` (the beater), `workers/pool/worker.py:2869` |
  | S | a comparison that indexes module-name parts by position | one pinned substitution per site: the exact old expression, which must occur exactly once, and its replacement | `utils/hash.py:1375` (`is_unversioned`: `parts[0] == "pydra"` and the two length and index tests become tests on `parts[:3]`, `len(parts) == 3`, `parts[3]`); `compose/base/task.py:148-149` (`parts[:2] == ["pydra", "compose"]`, `parts[2]` become `parts[:4]`, `parts[4]`) |
  | N | a plain name, left alone, each on `PLAIN` with its reason | none | loggers (`"pydra"`, `"pydra.pool"`, `"pydra.resident"`, `"pydra.submitter"`, `"pydra.worker"`); `PYDRA_*` environment variables; container labels (`environments/base.py:481, 484`); the entry-point group `"pydra.providers"` (`engine/resident.py:47`); the cache directory name (`appname="pydra"`, `utils/general.py:54`); the field metadata key `"pydra.documentation"`; the hash tags `b"pydra.Absent("`, `b"pydra.loop("`; the stat key `"pydra.sif"` |
  | D | documentation: comments, docstrings, and message strings where the word stands in running text | none | everywhere |

  Also: every `tests/` directory and `conftest.py` is left out; `utils/_version.py` (which pydra's build generates)
  is written from the source record's `version`; files that are not Python are copied unchanged. `STRUCTURAL` (class
  S) and `PLAIN` (class N) are data in `pydra_rewrite.py`, with file and old text; a site that moved or changed
  upstream stops the refresh until the table is corrected, in senselab, with its test.
- **What follows from the classes.** P3 and S make the vendored engine pydra's engine to `utils/hash.py`: its code is
  unversioned, so `senselab-core`'s version never enters a record. Records and hashes name pydra's own classes by
  their vendored module path (`senselab_core.vendor.pydra...`); they are not made canonical, so they do not match
  a plain pydra's checksums. That is accepted (decision 30) and pinned by Task 4d-2's golden records. Class N
  shares three things with a user's own pydra in one environment: `PYDRA_*` variables, pydra's user cache
  directory, and providers registered under `pydra.providers`.
- **`scripts/vendor_pydra.py <commit>`**, the only writer of `sc/vendor/pydra/`: fetches
  `refs/heads/integration/senselab-r*` of `https://github.com/nipype/pydra` into a scratch clone; refuses
  (`NotOnIntegration`) a commit reachable from none of them, a short SHA, and a dirty vendored tree; takes
  `pydra/` and `LICENSE` by `git archive`; applies the rewrite; writes `SOURCE.json` (`vendored-source@1.0`:
  `repository`, `commit` (40 hex), `branch`, `upstream_tree` (git's tree id of `pydra/` at the commit),
  `vendored_tree` (the tree id of what it wrote), `rewrite` (the sha256 of `pydra_rewrite.py`), `license_blob`,
  `version`, `dependencies`, `requires_python`); sets the `pydra` extra to the recorded dependencies; runs
  `uv lock`.
- **Never edited here: the vendored tree is the upstream tree at the recorded integration commit plus the
  scripted rewrite, and nothing else.** A pydra change is a PR on a nipype/pydra stack, cut into
  `integration/senselab-rN`, then refreshed. Enforced by `check_vendored_pydra.py`:
  1. `--tree` (a lint test and a pre-commit hook, no network): the tree id computed from `sc/vendor/pydra/`
     equals `vendored_tree`; `LICENSE` equals `license_blob`; the sha256 of `pydra_rewrite.py` equals `rewrite`.
  2. `--staged` (pre-commit): a commit that touches `sc/vendor/pydra/` or `pydra_rewrite.py` is refused unless
     `SOURCE.json`'s `commit` or `rewrite` changes in the same commit.
  3. `--upstream` (a CI step, network): on nipype/pydra the recorded `commit` is reachable from the recorded
     `branch`, which matches `integration/senselab-r*`; its `pydra/` tree id is `upstream_tree`; and
     `rewrite(upstream tree)` has the tree id `vendored_tree`. A hand edit, or a forged record, fails here.
  A git tree id depends only on names, modes and contents, so it is computed from files with no git.
- **senselab's imports.** Every `from pydra...` in `sc/` and the tests becomes `from senselab_core.vendor.pydra...`.
  Only the pool adapters import it and `senselab_core.vendor.pydra` imports nothing else of senselab: AST tests in
  `st/lint/vendored_pydra_test.py` (`ADAPTERS`), since grimp does not walk the namespace package (as delivered,
  replacing `one-pydra-importer`); import-linter keeps `kernel-imports-no-vendor`. `dependencies_test`: no source or test imports the top-level name `pydra`;
  senselab-core's `pydra` extra equals `SOURCE.json`'s `dependencies`.
- **Tools.** The vendored tree is third-party: excluded from ruff, ruff-format, mypy, pylint, codespell and the
  whitespace and format hooks (`.pre-commit-config.yaml`'s top-level `exclude` gains
  `^packages/senselab-core/src/senselab_core/vendor/pydra/`), and from the identifier, local-path, source-digest,
  size-budget and docstring checks, each by one named entry.
- **Licence.** pydra's `LICENSE` is kept unchanged in the tree and listed in senselab-core's `license-files`, so
  the wheel and the sdist carry it. `license_policy.yaml` records the vendored code (Apache-2.0, `permissive`);
  `env_licenses.yaml`'s `pydra` record names the `SOURCE.json` commit and the `LICENSE` blob id, checked by
  `check_licenses.py` against the file.
- **CI.** No job builds pydra from git. `core-pydra` installs `--extra pydra` (now pydra's dependencies);
  `core-only` installs without them, and the execution tests are skipped there by that absence, until Task 4d-11.
  The pre-commit job gains `check_vendored_pydra.py --upstream`.
- **ORCD.** `step-prepare.sh` builds no git dependency for pydra; a campaign's clone carries the copy, so every job
  of a campaign runs one pydra with no route to GitHub. Slurm workers start as
  `python -m senselab_core.vendor.pydra.workers.pool.worker` (class P1). `$PYDRA_EXT` stays the worktree for
  pydra's own PRs.

- [ ] **Step 1: Failing tests:**
  - rewrite: one test per class on a fixture tree: `test_from_import_gains_the_prefix` (I1),
    `test_plain_import_keeps_the_name_pydra_bound` and `test_import_as_is_prefixed` (I2),
    `test_whole_token_module_path_is_prefixed` and `test_module_attr_reference_is_prefixed` (P1),
    `test_fstring_package_head_is_prefixed` (P2), `test_bare_root_in_an_import_call_is_replaced` (P3),
    `test_module_parts_list_gains_the_root_parts` (P4), `test_code_text_in_a_string_is_prefixed` (P5),
    `test_structural_site_is_substituted_exactly_once` and `test_moved_structural_site_stops_the_rewrite` (S),
    `test_plain_names_are_untouched` (N), `test_docstrings_comments_and_messages_are_untouched` (D),
    `test_unclassified_self_name_stops_the_rewrite` (a whole-token `pydra.nothing`, and a bare root in an unknown
    call), `test_tests_are_left_out`, `test_version_file_is_written_from_the_record`,
    `test_rewrite_is_deterministic` (twice, equal tree ids), `test_rewrite_changes_no_other_token` (token-level diff
    of every file against upstream is within the classes);
  - the real tree: `test_every_pydra_token_of_the_vendored_tree_is_classified`,
    `test_vendored_tree_imports_no_top_level_pydra` (AST sweep), `test_each_listed_site_was_rewritten` (the table
    above, by file);
  - enforcement: `test_vendored_tree_id_equals_recorded` (and its mutant: one byte changed fails),
    `test_rewrite_module_digest_equals_recorded`, `test_license_blob_equals_recorded`,
    `test_staged_vendored_change_without_new_source_is_refused`, `test_staged_change_with_new_source_passes` (a
    scratch git repository), `test_script_refuses_commit_off_integration`, `test_script_refuses_short_sha`,
    `test_script_refuses_dirty_tree` (a fixture remote, no network), `test_script_output_passes_the_tree_check`,
    `test_upstream_check_reproduces_the_vendored_tree`, `test_upstream_check_fails_on_forged_record`;
  - behaviour under the vendored name: `test_no_senselab_module_imports_top_level_pydra` (lint),
    `test_run_with_a_decoy_top_level_pydra_on_the_path` (a fake `pydra` that raises on import; a pool run passes),
    `test_vendored_engine_is_unversioned`, `test_record_names_no_senselab_distribution`,
    `test_task_type_and_plugin_names_resolve_under_the_vendored_root`, `test_worker_plugins_are_discovered`,
    `test_pool_worker_starts_by_the_vendored_module_path` (recorded argv),
    `test_slurm_and_sge_scripts_import_from_the_vendored_root` (recorded script text),
    `test_lease_beater_starts_under_the_vendored_root`, `test_package_data_is_found`,
    `test_records_name_the_vendored_module_path` (pins decision 30);
  - packaging: `test_no_pydra_requirement_in_lock_or_metadata`, `test_pydra_extra_equals_recorded_dependencies`,
    `test_vendored_tree_excluded_from_every_hook`, `test_vendored_license_is_in_the_policy_and_the_wheel`,
    `test_kernel_imports_nothing_under_vendor` (import-linter).
- [ ] **Step 2: Implement:** the tools; `scripts/vendor_pydra.py <r5 commit>`; the import change in senselab; run
  the four test files, one at a time, then the touched execution test files.
- [ ] **Step 3:** review, compact, commit three times: `build: pydra vendoring tools and checks`;
  `build(pydra): vendor integration/senselab-r5 @<sha12>` (the script's output alone);
  `refactor(core): import pydra as senselab_core.vendor.pydra`; push; CI green.
- [ ] **Step 4 (ORCD):** `--plan` first; fresh clone at the pushed SHA; `step-prepare.sh`, `step-tier.sh`
  (`contract`) on `$CPU_PARTITION`, then `step-pool.sh` with one Slurm worker. Must show: `uv sync` fetched no git
  repository; the pool worker's command line names `senselab_core.vendor.pydra.workers.pool.worker`; the run's jobs
  complete; `check_vendored_pydra.py --tree` passes on the compute node. Evidence `<sha> <job id> <summary>`.

**Spec amendments:** ADR-009 (pydra is third-party code vendored under `senselab_core.vendor`, imported only by
that name, never edited; the rewrite's classes; the three checks; the kernel imports nothing under `vendor`);
ADR-002 (records name pydra's own classes by the vendored module path and do not match a plain pydra's
checksums); ADR-006 (`vendored-source@1.0`); ADR-007 (the supply path: one repository, integration branches only,
a recorded commit, two tree ids and the rewrite's digest); ADR-001 and `execution.md` (pydra is named
`senselab_core.vendor.pydra` in every code reference); `engineering.md` (the refresh procedure; vendored paths
are outside P-28, P-31 and the linters, by name); `route-b.md` (how a pydra change reaches senselab);
`crossnode-env.md` (ORCD builds no pydra); `docs.md` (licences; what a user's own pydra shares with senselab's);
`STATE.md` (the pin is `SOURCE.json`).


### Task 4d-1c: the vendored pydra comes from the owner's fork, at r7

**Model:** opus implements; fresh opus reviews. **Tier:** logic, contract; ORCD (CPU, one job; one Slurm pool
worker). **Implements:** owner decisions 31-32. **Depends on:** 4d-1b, 4d-2. Inserted before 4d-11, which starts
from this copy.

**Source:** `https://github.com/satra/pydra` `integration/senselab-r7` @`d812feb4`: r5 (`c462d07a`) + B-20 + G-8
(the r6 cut, `3bd9d30b`) + G-9 + G-10.

- **The fork.** `check_vendored_pydra.REPOSITORY` and `SOURCE.json`'s `repository` name the fork; the copy is
  refreshed by `scripts/vendor_pydra.py` alone. `--upstream` passes against the fork.
- **The engine declares its identity (G-8).** `TEMPORARY_UNTIL_R6` and its expiry check are removed. The refresh
  writes `utils/_engine.py` (`__engine_identity__` = `version`, `commit`, `requires` from `SOURCE.json`); it is
  committed, ships in the senselab-core wheel, and the checker renders it from the record in all three checks.
  The context tests (pydra@commit plus the dependency closure; unknown beside another pydra) pass through the hook.
- **Classification.** New self-name literals get entries in the existing classes (`ENGINE = "pydra"` is a `PLAIN`
  entry bound to its name; `context._unknown`'s reason is a message site); an unclassifiable one stops the refresh.
- **Records move (G-9, G-10).** An unkeyed provider is recorded in the clear (`task.provided` = `{"worker": ""}`),
  so every node record moves: store identity `senselab-identity@6` (ADR-006), golden records regenerated (only
  `task.provided` and the checksums change), and the 4d-0 probes that flip with G-9 (no `PYDRA_CODE_HASH` rekey of a
  task that reached nothing) and G-10 (the clear marker) updated.
- **ORCD:** `--plan` first; tree check on the compute node, the CPU tier, and a pool run, with the canonical site
  profile.


### Task 4d-1e: the vendored pydra is at r8

**Model:** opus implements; fresh opus reviews. **Tier:** logic, contract; ORCD (CPU, one job). **Depends on:**
4d-1c. Inserted before 4d-4, which needs it.

**Source:** `https://github.com/satra/pydra` `integration/senselab-r8` @`379d9e59`: r7 (`d812feb4`) + G-11 (process
resident budget, `Worker.in_process`) + G-12 (`ResidentSet` measures the loaded state).

- **Refresh** by `scripts/vendor_pydra.py` alone; `--tree` and `--upstream` pass; the engine identity matches
  `SOURCE.json`. New self-names get entries in the existing classes; an unclassifiable one stops the task.
- **Records.** G-11 and G-12 do not touch the record format: the golden records pass unchanged and the identity
  stays `senselab-identity@6`. A moved record follows ADR-006 (identity bump, one-record diff).
- **ORCD:** `--plan` first; tree check on the compute node, the CPU tier, and a pool run, with the canonical site
  profile.

### Task 4d-2: pydra computes the checksum

**Model:** opus implements (keys); **fable reviews** (ADR-001, ADR-002, store format). **Tier:** logic, contract
(`core-pydra`). **Implements:** owner decision 18; audit items 6, 13, 23; F-20's third hash. **Depends on:** 4d-0,
4d-1b (which carries 4d-1's E-1, E-3, E-4).

**What blocks it today:**
1. `runner.py:377, 406, 431`: every compiled task supplies `checksum=`, so pydra's record is `{"scheme",
   "supplied"}`. (`warm.py:121, 125` keep theirs until 4d-7.)
2. `sc/kernel/identity.py:297-331`: `LogicalKey` holds the inputs and the slice and digests itself.
3. `sc/runtime/execution/hashing.py:14-30`: kernel values go through `register_serializer`, so pydra's digest of
   one is `py@1`.
4. `runner.py:335-366`: one `REF` output for all ports; `elements_<port>` only where mapped, so a registered digest cannot see which port is read and the outputs depend on consumers.
5. `runner.py:748-749, 841, 870` against `:1055-1070`: two digests for one job (item 6).

**Files:** `sc/kernel/identity.py`, `sc/runtime/identity_policies.py`, `sc/runtime/data/identity_policies.yaml`
(`identity-policies@2.0`), `sc/runtime/keys.py`, `sc/runtime/execution/hashing.py`,
`sc/runtime/execution/runner.py` (`_NodeKey` deleted, `_node_class`, `_NodeOutputs`, `compile_plan`, `_twin`,
`self.first`), `sc/runtime/execution/fragments.py` (`job_checksum`, `job_key`, `fragment_keys`),
`sc/runtime/execution/executor.py` (`PortRef`, `InputRef`), `sc/runtime/execution/warm.py` (`_key_digest`),
`sc/runtime/execution/portable.py` (`SenselabIdentity`, `IDENTITY`), `sc/runtime/execution/job.py` (`JobDoc`
carries checksum and record), `sc/runtime/provenance.py`, `sc/runtime/explain.py`; tests
`st/runtime/execution/pydra_checksum_test.py`, `st/runtime/execution/content_keys_test.py`,
`st/runtime/keys_test.py`, `st/data/golden_records.json`.

**Interfaces:**
- `CallIdentity(Frozen)`: `LogicalKey` without `inputs` and `identity_slice`; `batch_formation` is the formation
  class and grid id, never a bucket index. `LogicalKey` is deleted (P-14, no alias).
- `PortRef(Frozen){key_digest, port, identity, hasher}` per output port; `InputRef(Frozen){identity, hasher}` per
  graph input (from `graph_input_identity` once 4b-3 lands; exact until then). `ElementRef` unchanged.
- `hashing.register_identity_digests()` replaces `register_kernel_hashes()`: `register_digest(T, fn,
  versioned=False)` for `PortRef`, `ElementRef`, `InputRef` (the content rule of the block's introduction), `CallIdentity`
  (`senselab_call@1`), `GraphScope{plan_hash, path}` (`senselab_scope@1`) and each kernel value type (its exact
  content identity). `register_serializer` is no longer called.
- `_node_class`: `python.define(run_node, version=NODE_VERSION, inputs={worker: Annotated[..., ProvidedBy(..., keyed=False)], call,
  carried: arg(keyed=False), <port>...}, outputs=...)`, no `checksum=`. `run_node` is the worker call; the graph
  runner never calls it. This is the record's final shape (the block's introduction), so 4d-7 moves no checksum. `WorkerSpec`'s
  registered digest is its key-legit projection. Outputs are a function of the task spec: `port_<p>` for every
  port, `scalar_<p>` for every `bool` port, `elements_<p>` for every `list[T]` port. The `records` node and the
  plan workflow take `scope: GraphScope` and a declared version; no `checksum=`.
- `IdentityPolicy.environment: Mapping[str, Literal["context", "keyed"]]`, backend name or `*`, default
  `{"*": "context"}` (`identity-policy@2.0`); it is part of the policy's digest. `EnvLock(Frozen){digest}` with
  registered digest `senselab_env@1:<digest>`. `keys.environment_input(policy, placement, context) -> EnvLock |
  None`: the lock of the env the placement runs in when the backend's mode is `keyed`, None otherwise; the node's
  `environment` input is set only when it is not None, so a `context` record has no such input. The lock is an
  input, not a hasher: `policy_slice` does not see it. `register_identity_policy` and the config's
  `identity.environment` mapping (merged over the selected policy's) are the only ways to set it; a `BackendSpec`
  carries no default of its own.
- A gathered input is the list of `PortRef` in position order; pydra digests the list. `gather_identity` stays
  only where an entry's `senselab` section records it.
- **Interim, removed by 4d-7:** `JobDoc.checksum`, `JobDoc.record`: the node job's, read from `job.checksum` and
  `job.record` when the pool job is formed. `_key_digest` returns `doc.checksum`. `SenselabIdentity` (`senselab-identity@5`): `key(job)` is
  `doc.record` plus pydra's absence triples, `check_key` is `record_checksum` plus the absence suffix. The
  `senselab` context section keeps the `CallIdentity` fields readable.
- One digest per job: `self.first`, `_twin`, `ResultRef.key_digest`, `queued` and `failed` events all carry
  `job.checksum`.
- **Invariant (lint + test):** no `checksum=` on a compiled node, the records node or the plan workflow; a
  senselab record holds no `py@1:` digest anywhere, no `provided` field and no `dist:` value; `call` holds the
  model's 40-hex commit or weights digest for every backend that has a model;
  `Carried`'s fields are exactly those ADR-002 names as never keyed (a field-set test).

- [ ] **Step 1: Failing tests:** `test_node_checksum_is_pydra_record_checksum`, `test_no_task_but_the_pool_carrier_supplies_a_checksum`
  (AST sweep; the carrier allow-listed until 4d-7), `test_record_holds_no_py_digest_no_provided_and_no_dist_value`,
  `test_carried_is_not_in_the_record`, `test_carried_fields_are_the_never_keyed_set`,
  `test_worker_spec_digest_ignores_env_root_and_device`, `test_provider_protocol_bump_does_not_rekey`,
  `test_model_commit_change_rekeys`, `test_env_lock_change_keeps_the_checksum_and_changes_the_slot` (`context`),
  `test_keyed_environment_policy_gives_each_lock_its_own_checksum`,
  `test_context_and_keyed_policies_never_serve_each_other` (all-exact inputs included),
  `test_policies_of_one_environment_mode_share_all_exact_entries`, `test_environment_mode_is_per_backend`,
  `test_keyed_lock_is_not_in_the_policy_slice`, `test_library_registered_policy_keys_its_backend`,
  `test_config_environment_mapping_overrides_the_policy_and_is_in_config_hash`,
  `test_tolerant_reuse_finds_no_other_lock_under_keyed`, `test_environment_mode_recorded_in_provenance`, `test_exact_input_digest_equal_under_every_policy`,
  `test_quantised_input_digest_embeds_its_hasher`, `test_bytes_policy_never_served_close_result`,
  `test_policy_name_is_not_in_the_record`, `test_policy_change_for_unread_type_does_not_rekey`,
  `test_node_outputs_independent_of_consumers`, `test_gather_digest_follows_position_order`,
  `test_pool_job_carries_the_node_checksum_and_record`, `test_store_key_record_digests_to_the_checksum`,
  `test_absence_suffix_is_pydras`, `test_bucket_index_is_not_in_the_key`, 4d-0's two item 6 tests (xfail removed),
  `test_golden_records` (whole record and checksum per fixture job; off-grid quantised values; relative branch),
  `test_store_of_identity_4_is_refused`, `test_recomputed_equal_output_cuts_off_downstream` (kept from 4b-2),
  `test_twin_is_equal_checksum` (kept).
  Deleted with what they pinned: `test_pydra_hash_change_does_not_rekey` (replaced by the `py@1` invariant).
- [ ] **Step 2: Implement; run** the three test files, serial, `-m "logic or contract"`.
- [ ] **Step 3:** fable review; compact; commit `feat(core)!: pydra computes the job checksum`; push; CI green.

**Spec amendments:** ADR-001 (`:45`, `:87`, `:125-137`: the node's checksum is pydra's digest of its record; the
pool job carries it); ADR-002 (one identity rule restated over registered digests; `logical-key@8` retired; the
slice is per input; bucket index not keyed); ADR-006 (`senselab-identity@5`, the four tags, retirements);
ADR-010 (provenance records the record's checksum and the policy); `execution.md:842-846` (S2 reversed) and `:705`;
owner decisions 18-25 appended; a ruling P4-n for the bucket index. For the environment mode: ADR-002 (`:56`,
`:101` and the 2026-11-02 amendment: the env lock is in the slot under `context` and a keyed input under `keyed`,
by identity policy and per backend; under `keyed` no reuse policy or equivalence class reaches another lock; the
sharing rule is equal records, that is all-exact hashers and one environment mode); ADR-006 (`identity-policy@2.0`
and `identity-policies@2.0` with `environment`; tag `senselab_env@1`; `@1.0` retired); ADR-010 (every execution and
reuse records the policy's environment mode for its backend; under `keyed` a reuse has one env agent).

### Task 4d-3: The worker provider is a `ProcessProvider`

**Model:** opus implements; fresh opus reviews. **Tier:** logic, contract, limits; ORCD (GPU). **Implements:** audit
item 1 (F-16.1-16.5); the open follow-up "a provider `measure` by process" in `execution.md`. **Depends on:** 4d-0.

**What blocks it today:** `sc/runtime/execution/providers.py:180-216`: `SenselabWorker.load` returns a `Model`, and
pydra's worker stops a call only for a `ProcessHandle` (`pydra/workers/pool/worker.py:2461-2467`), so a lost claim
or a drain leaves the senselab process computing.

**Relation to PR #666.** #666 put every group signal and leader wait of `worker_client.py` behind `_signal_group`
(`:280`) and `_await_leader` (`:995`), with a lint. This task deletes that half, the two functions included; the
process is pydra's `ProcessGroup`, stopped by `ProcessGroup.stop`. The lint becomes stricter and simpler: no
`killpg`, `os.kill` or leader wait anywhere in `sc/` except `vllm_server.py:305-307` (parked N-5, one allow-listed
site with its register row). #666's shutdown-schedule cases are re-pointed at the provider and kept only where
they pin senselab behaviour; those pinning the deleted mechanics go with it.

**Files:** `sc/runtime/execution/providers.py`, `sc/runtime/worker_client.py` (`:186-365, 456-457, 909-1115`
removed; the wire half stays), `sc/runtime/execution/supervisor.py` (client use removed), `sc/runtime/execution/
warm.py` (`settings`: one call timeout), `st/lint/process_signal_lint_test.py`; tests
`st/runtime/execution/process_provider_test.py`, `st/runtime/worker_client_test.py`.

**Interfaces:** `SenselabWorker(ProcessProvider)`: `argv`/`env` from `Launch`; `connect(group, spec)` returns the
`WorkerClient` over the group's pipes; `load` returns `ProcessHandle(group, client=Model)`; `close`, `measure` and
the OOM baseline are pydra's (`ProcessHandle.take_oom`). The call is bounded once, by the pool's `call_timeout`.

- [ ] **Step 1: Failing tests:** `test_load_returns_a_process_handle`, `test_lost_claim_stops_the_worker_process`
  (recorded `ProcessGroup.stop`), `test_drain_stops_the_worker_process`, `test_measure_reports_device_bytes_by_pid`
  (injected `gpu_memory_by_pid`), `test_close_waits_for_device_memory` (recorded call, fake clock),
  `test_one_timer_bounds_a_call`, `test_oom_read_from_the_handle`, `test_no_process_signal_outside_pydra` (lint, AST,
  alias and `partial` spellings included).
- [ ] **Step 2: Implement; run** the touched test files, serial.
- [ ] **Step 3:** review, commit `refactor(core): the worker provider is pydra's ProcessProvider`; push; CI green.
- [ ] **Step 4 (ORCD, H100, `step-warm.sh` shape):** two workers, one claim broken mid-call. Must show: the first
  worker's process gone before the second's result commits; `gpu_memory_by_pid` of the stopped pid 0; one
  execution record. Evidence `<sha> <job id> <summary>`.

**Spec amendments:** `execution.md` (provider contract; the follow-up closed); `route-b.md` (the process half is
pydra's); register rows for #666's parked N-14..N-16 closed as moot or moved upstream.

### Task 4d-4: One resident cache for host backends

**Model:** opus implements; fresh opus reviews. **Tier:** logic, contract; ORCD (GPU). **Implements:** audit item 2
(F-17). **Depends on:** 4d-3 (same file), 4d-1e (r8: the process resident budget and measured residency).

**What blocks it today:** `providers.py:261-286` and `sc/runtime/execution/workers.py:139-160, 233-238`: host state
lives in `process_cache` under `model_cache_budget_bytes`; `Model.close` (`providers.py:142-145`) releases nothing;
`footprint` returns nothing, so `ResidentSet` (`pydra/engine/resident.py:154-298`) budgets zero.

**Files:** `sc/runtime/execution/providers.py`, `sc/runtime/execution/workers.py`, the profile's
`model_cache_budget_bytes` (mapped to the pool's resident budget, or removed); tests
`st/runtime/execution/resident_host_test.py`.

**Interfaces:** `SenselabHost.load` returns the loaded state; `close` releases it; `footprint(spec)` and
`measure(obj)` return `Footprint` from `state_bytes` and device bytes. `process_cache`, `_CACHES` and
`release_process_caches` are deleted for pool use (a non-pool caller, if one remains, is named in the PR).

- [ ] **Step 1: Failing tests:** `test_evicting_a_host_model_releases_its_state` (weakref), `test_close_releases_what_load_started`,
  `test_footprint_is_the_state_bytes`, `test_budget_evicts_least_recently_used` (pydra's set, senselab provider),
  `test_no_second_cache_holds_host_state` (import sweep).
- [ ] **Step 2: Implement; run** the test file.
- [ ] **Step 3:** review, commit `refactor(core): host backends resident in pydra's set only`; push; CI green.
- [ ] **Step 4 (ORCD, H100):** two host models over one budget that fits one. Must show: device bytes after the
  eviction at or below the baseline plus one model; no second load failure.

**Spec amendments:** `execution.md` (resident state); ADR-006 only if the profile key changes
(`execution-profile@7.x`), with `config-derivations.md`.

### Task 4d-5: One storage probe and one lease bound

**Model:** opus implements; fresh opus reviews. **Tier:** logic, contract; ORCD (CPU, two nodes). **Implements:**
audit item 4 (F-14). **Depends on:** 4d-0.

**What blocks it today:** `sc/runtime/planner.py:758-789` and `sc/runtime/storage.py:989-1108` measure the delay in
one process and raise the effective delay; `run.py:900-909` (`checked_lease`) returns the lease unchanged; `warm.py:
256-264` builds `LeaseSettings` from the profile. pydra measures in a second process and refuses above
`attribute_delay` (`pydra/workers/pool/probe.py:174-229`).

**Files:** `sc/runtime/planner.py` (`check_storage`), `sc/runtime/storage.py` (`StorageCapabilities`,
`probe_capabilities` removed), `sc/runtime/execution/run.py` (`checked_lease`), `sc/runtime/execution/warm.py`
(`lease_settings(profile, measured)`), `benchmarks/exit/orcd/step-storage.sh`; tests
`st/runtime/execution/storage_bound_test.py`.

**Interfaces:** `check_storage(profile, *roots) -> float` calls pydra's `probe` and `refusal` (lazy import, as
`warm` is), once per root per process; the returned delay is the larger of the profile's floor and the measured
one; `lease_settings` takes it, so the pool's and the store's leases run under it. One bound, pydra's
`LeaseSettings` check for the pool's and the store's leases; `JobLease.check_bound` loses its callers here and is
removed by Task 4d-11, which puts the runtime's own leases under the same check. Until Task 4d-11 the storage
check is not reached where pydra is not installed.

- [ ] **Step 1: Failing tests:** 4d-0's two item 4 tests, rewritten against pydra's probe (xfail removed),
  `test_one_probe_per_root_per_process` (recorded calls),
  `test_root_above_the_bound_is_refused_once_with_pydras_reason`, `test_profile_delay_is_a_floor`,
  `test_no_senselab_probe_remains` (import sweep).
- [ ] **Step 2: Implement; run** the test file.
- [ ] **Step 3:** review, commit `refactor(core): pydra's storage probe and one lease bound`; push; CI green.
- [ ] **Step 4 (ORCD):** `--plan` first; fresh clone at the pushed SHA; `step-prepare.sh`, then `step-storage.sh`
  on `$CPU_PARTITION`, shape `-c 8 --mem=32G -t 02:00:00`, two nodes as `step-5-crossnode.sh` does. Roots:
  `$SCRATCH` (shared) and the node-local temporary directory. Must show, per root: the probe's `mtime_delay`; the
  `attribute_delay` the pool's leases carry (equal to max(profile, measured)); that every root senselab accepts
  opens a pool; that the node-local root is refused with pydra's reason and a typed senselab error. Evidence
  `<sha> <job id> <summary>`; timing from an idle node only.

**Spec amendments:** ADR-003 (the probe and the bound are pydra's; the measured delay reaches the leases);
`crossnode-env.md` (the ORCD figures); `config-derivations.md` (`lease.attribute_delay_s` is a floor).

### Task 4d-6: Serve driver hits through `PortableStore.find`; address entries by `EntryRef`

**Model:** opus implements; fresh opus reviews. **Tier:** logic, contract (`core-pydra`). **Implements:** audit
items 3, 9, 10 (F-1, F-3, F-8's reader, F-20's rehash). **Depends on:** 4d-2.

**What blocks it today:** `runner.py:714-744` and `portable.py:304-360, 381-388` are a second lookup procedure;
`portable.py:627-644` finds an upstream entry by reading and re-hashing candidates; `runner.py:948-953` parses the
error record by hand; `runner.py:984` hashes outputs a third time.

**Files:** `sc/runtime/execution/runner.py` (`_served`, `ref_of`, `served_ref`), `sc/runtime/execution/portable.py`
(`serving`, `entry_outputs` deleted; `read_outputs`; `SenselabReuse.rank`/`served`), `sc/runtime/execution/
executor.py` (`ResultRef.entry`, `UpstreamRef.entry`), `sc/runtime/execution/job.py` (the lookup context in `carried`;
`EntryReads` keyed by entry, until 4d-7 deletes it), `sc/senselab_worker/codec.py`; tests `st/runtime/execution/driver_serve_test.py`,
`st/runtime/execution/one_element_read_test.py`.

**Interfaces:**
- `_served`: form the pool job, call `session.store.find(pool_job)`; a `Hit` goes to `ref_of`, anything else is
  submitted. The rule for which context the lookup runs in (`runner.py:725-730`) stays, as the condition for
  calling `find`, and travels in `carried` for `SenselabReuse`.
- `ResultRef.entry` and `UpstreamRef.entry`: pydra's `(checksum, fingerprint)`, set from `Committed.entry` or the
  `Hit`; `PortRef.entry` likewise. `read_outputs` is one `store.read(EntryRef)`. `ResultRef.output_identity` is
  read from the entry's recorded section.
- A failed outcome is read by `pydra.engine.runner.result_error`.

- [ ] **Step 1: Failing tests:** 4d-0's four item 3 tests (xfail removed),
  `test_upstream_read_is_one_store_read` (recorded reads), `test_output_identity_is_not_rehashed_in_the_coordinator`
  (recorded hash calls), `test_string_error_record_keeps_its_fault_class`,
  `test_served_ref_reads_the_entry_the_hit_names`, `test_no_lookup_procedure_outside_find` (lint: `stored(` and
  `ranked(` have one caller each).
- [ ] **Step 2: Implement; run** the two test files.
- [ ] **Step 3:** review, commit `refactor(core): driver hits through the store's find`; push; CI green.

**Spec amendments:** ADR-003 or `execution.md` (one lookup procedure); ADR-006 (`plan-fragment@6.0`: `entry` on
reads); ADR-010 (a reuse names the entry served).

### Task 4d-13: pydra-level probes before the r12 cut

**Model:** opus implements; fresh opus reviews. **Tier:** logic, contract (CI `core-pydra`, not local).
**Implements:** r12 audit P-1. **Depends on:** 4d-1f (the r11 copy). Runs before the r12 cut; 4d-1g follows it.

**What blocks it today:** the r12 audit is static; 4d-8, Task 5, 6a, 6c and 0b rest on engine behaviour it read and
did not run (its rows marked *(static)*).

**Files:** tests only, against `senselab_core.vendor.pydra` with fake tasks and no senselab compile:
`st/runtime/execution/pydra_probes_test.py`.

**Interfaces:** one probe per behaviour, driving the graph runner, `PortableStore` and the pool directly:
- the three shapes 4d-8 lifts: a gather over an element split (combined per record, in item order), an element split
  also fed per record, a plain input from a per-element node into an element split;
- a nested workflow over an in-memory store, reused across two uses, and mapped (Task 5);
- loop requirements L1-L5 with a content-keyed carry and `index=None` (Task 6c);
- field absence `accept`, `drop` and `fill` under an external driver (Task 6a);
- R-257 and R-258 on a batched class (F5, F6; Task 0b).

- [ ] **Step 1: Write the probes:** `test_probe_gather_over_element_split_per_record`,
  `test_probe_element_split_with_record_bound_input`, `test_probe_plain_input_from_per_element_node`,
  `test_probe_nested_workflow_reused_across_uses`, `test_probe_mapped_nested_workflow`, `test_probe_loop_l1` ..
  `test_probe_loop_l5`, `test_probe_absent_accept_drop_fill_under_external_driver`,
  `test_probe_resource_fault_at_load_not_bisected` (R-257), `test_probe_mixed_request_resends_resource_items` (R-258).
- [ ] **Step 2: Run** the file on CI `core-pydra`. A passing probe stays as a regression test. A failing one is
  `xfail(strict=True)` naming its gap and joins the r12 stack as a pydra follow-up (§ pydra follow-ups), the probe its
  reproduction.
- [ ] **Step 3:** review, commit `test(core): pydra probes before the r12 cut`; push; CI green.

### Task 4d-1g: the vendored pydra is at r13; G-17's senselab deletion

**Model:** opus implements; fresh opus reviews. **Tier:** logic, contract; ORCD (CPU, one job). **Depends on:**
4d-13 and the r13 cut. Runs before 4d-7.

**Source:** `https://github.com/satra/pydra` `integration/senselab-r13` @`44b597e0`: r11 (`096672a7`) + G-18, G-19,
D-1, G-20, G-21, G-22, E-5, G-17, F-18, G-24 and G-23 (the 4d-13 failures), and the ragged inner-split fix
(nipype/pydra#1139, #1140). F-15 is not in r13.

- **Refresh** by `scripts/vendor_pydra.py` alone; `--tree` and `--upstream` pass; the engine identity matches
  `SOURCE.json`. New self-names get entries in the existing classes; an unclassifiable one stops the task.
- **Records.** G-21 moves no record: the golden records pass unchanged. E-5 moves only records of batched classes,
  and none exists yet. A moved record follows ADR-006 (identity bump, one-record diff).
- **G-17's deletion:** `warm.worker_classes` sets `WorkerClass.mem_required`; `SENSELAB_MEM_FROM_ALLOCATION`,
  `ClassMemoryUnstated`, `providers.check_host_budget` and its two calls are deleted. Failing tests first:
  `test_non_local_class_requires_mem`, `test_no_host_budget_check_remains` (import sweep).
- **4d-13's probes** whose gap r12 closes lose their `xfail`.
- **ORCD:** `--plan` first; tree check on the compute node, the CPU tier, and a pool run, with the canonical site
  profile.

### Task 4d-7: One job, carried by reference

**Model:** opus implements (wire); **fable reviews** (ADR-001, the wire and store formats). **Tier:** logic,
contract (`core-pydra`); ORCD (CPU and H100). **Implements:** owner decision 20; audit item 21 (F-25); F-5 and
F-20's second hash removed. **Depends on:** 4d-1 (F-21), 4d-4, 4d-6, 4d-1g (r13: G-18..G-21).

**What blocks it today:**
1. `warm.py:120-127`: `HostCall`/`WorkerCall` are a second task per job with `checksum=`.
2. `sc/runtime/execution/job.py:149-185`: the coordinator reads every upstream value and pickles it into the
   payload (`JobDoc`, `PrivatePickle`).
3. `pydra/workers/pool/pool.py:1736-1742` loads each result in the follower; `runner.py:973-997` then decodes and
   hashes it.
4. In r11 a lookup hit and a committed read open every member, a worker-served settle writes no commit record, and a
   job is carried only by pickle: G-18..G-21 (r12 audit), taken by 4d-1g.

**Files:** `sc/runtime/execution/warm.py` (`HostCall`, `WorkerCall`, `_key_digest`, `ItemFailed` wiring removed;
`run_node`), `sc/runtime/execution/codec.py` (new: `SenselabJobCodec`), `sc/runtime/execution/job.py` (`JobDoc`,
`EntryReads` and the coordinator reads deleted; the worker-side read), `sc/runtime/execution/outputs.py`,
`sc/runtime/execution/runner.py` (`_Driver` submits the handed-out job's task; `ref_of` from `Committed`;
`served_ref`'s decode deleted), `sc/runtime/execution/portable.py` (`doc_of` reads `carried`; `SCALARS`,
`ELEMENTS` leave the section), `sc/runtime/execution/fragments.py` (`fragment_jobs` no longer reads values),
`sc/runtime/datasets.py` or `call.py` (in-memory graph inputs written once), `sc/senselab_worker/codec.py`,
`benchmarks/exit/orcd/step-datapath.sh`, `benchmarks/datapath/coordinator_cost.py`; tests
`st/runtime/execution/one_job_test.py`, `st/runtime/execution/job_codec_test.py`,
`st/runtime/execution/worker_reads_test.py`.

**Interfaces:**
- The driver submits to the pool a job of the node's task with the inputs pydra resolved; the pool's checksum is
  pydra's and equals the graph runner's. No `checksum=` remains in `sc/`.
- `SenselabJobCodec` (`name = "senselab-job@1"`, `application/json`): `call`, each port's `PortRef`/`ElementRef`/
  `InputRef` (with `entry`), `carried`, the record and checksum as carried by pydra. No value, no pickle. It is
  built on pydra's `job_fields`/`worker_job` (G-21), which refuse a payload whose record does not digest to its
  checksum (`PayloadMismatch`); `PoolSession.job` is `Job.on(submitter)` of the handed-out job.
- `PoolSession` builds `WarmPool(by_reference=True, providers=..., codec=SenselabJobCodec)`; the providers no
  longer travel in the pickled submitter (`warm.py:472-484`). Every worker-served job has a commit record (G-20).
- `run_node` reads each input in the worker: one `store.read` of the `PortRef`'s entry and port, one element
  through `outputs.read_element`, a graph input from its `InputRef.locator` (the manifest's source, or the file
  written once under the run root for an in-memory value). It refuses a value whose identity is not the ref's
  (`IdentitiesMismatch`). A read of a `PortRef` whose entry was replaced fails that check and is classed an
  infrastructure gap (the upstream is re-run), not a content fault of the reader.
- `ref_of` builds the `ResultRef` from the `Committed` entry's `context.json` and its `scalar_<p>`/`elements_<p>`
  members, one `read_committed(pool_job, committed, outputs=(scalar_*, elements_*))` (G-19); `_Driver._found` looks
  up with `find(job, outputs=...)` of the same members (G-18). No port value is read or hashed in the coordinator.
- `decide` answers `REPLACE` for an entry recorded under another policy slice only for the rank-0 own-address
  candidate and `SKIP` for any other: pydra ends the lookup on a `REPLACE` that is not the own address
  (`store.py:3009-3010`).
- `_twin` (`runner.py:635-646`) serves from the first job's `ResultRef` and reads the context alone
  (`read(entry, None, outputs=())`) for its reuse record.
- **Invariant (test):** during a run the coordinator process reads no `port_<p>` member and decodes no kernel
  value (recorded store reads and decodes), for driver-, worker-served and batched jobs.

- [ ] **Step 0 (ORCD, before):** at 4d-6's merge SHA, `step-datapath.sh` on `$CPU_PARTITION` (idle node): N jobs at
  three recording lengths (config, `config-derivations.md`). Must show a table: per job, coordinator CPU seconds
  and peak RSS growth, payload bytes, result bytes read by the coordinator.
- [ ] **Step 1: Failing tests:** `test_pool_job_is_the_node_task_with_equal_checksum`,
  `test_no_checksum_is_supplied_anywhere` (AST sweep, empty allow-list), `test_payload_is_json_and_holds_no_value`,
  `test_payload_size_independent_of_input_size`, `test_decode_refuses_a_record_not_matching_its_checksum`,
  `test_worker_reads_each_upstream_port_once` (recorded reads), `test_worker_refuses_value_with_other_identity`,
  `test_in_memory_graph_input_written_once_per_identity`, `test_coordinator_reads_no_port_member`,
  `test_coordinator_decodes_no_kernel_value`, `test_ref_of_reads_context_and_scalars_only`,
  `test_scalars_and_elements_have_one_home`, `test_elements_recomputed_under_another_policy_slice`,
  `test_other_slice_replace_only_at_rank_0_own_address`, `test_worker_served_job_has_a_commit_record`,
  `test_replaced_entry_mismatch_is_infrastructure`, `test_twin_reads_context_alone`,
  `test_item_failure_keeps_its_fault_class` (from F-18's fault on the errored `Result`), 4c's
  `test_worker_reads_one_element_without_decoding_the_list` (kept).
- [ ] **Step 2: Implement; run** the three test files, serial, `-m "logic or contract"`.
- [ ] **Step 3:** fable review; compact; commit `feat(core)!: one pydra job per senselab job, carried by reference`;
  push; CI green.
- [ ] **Step 4 (ORCD, after):** the same step at the pushed SHA, same node type, idle. Must show: coordinator bytes
  read and payload bytes per job constant across the three lengths; the before and after table side by side;
  `step-warm.sh` on H100 with items per second and GPU utilisation before and after (recorded, never asserted).
  Evidence `<sha> <job id> <summary>` for each of the four jobs.

**Spec amendments:** ADR-001 (`:129`: one task per job; the pool job is the node's); ADR-006 (`senselab-job@1`;
the `senselab` section without `scalars` and `elements`; `plan-fragment` retired or reduced; `JobDoc` retired);
ADR-007 (no pickle on the wire; the in-memory input file's mode and location); ADR-010 (reads are recorded by
the worker); `wire-protocol.md`; `execution.md:705` and the data-path paragraph; `benchmarks.md` (the two tables).

### Task 4d-8: Delete the positional element derivation; lift 4c's interim refusals

**Model:** opus implements; fresh opus reviews. **Tier:** logic, contract (`core-pydra`). **Implements:** audit
item 7 (F-4); the element shapes Task 5 listed. **Depends on:** 4d-7.

**What blocks it today:** `fragments.py:76-146` and `runner.py:1155-1175` derive which upstream element a job
reads from tuple position; `sc/runtime/planner.py:131-137` refuses three shapes that convention cannot express.
After 4d-7 a job's inputs are the references pydra resolved, so the derivation has no reader on the run path.

**Files:** `sc/runtime/execution/runner.py` (`_upstream`, `node_elements` deleted, `compile_plan`'s combine),
`sc/runtime/execution/fragments.py` (`_elements`, `item_elements`, the positional picks deleted),
`sc/runtime/planner.py` (`check_runnable`), `sc/runtime/provenance.py`; tests
`st/runtime/execution/upstream_reads_test.py`, `st/runtime/planner_test.py`.

**Interfaces:** provenance and events name what a job read from `GraphRunner.upstream(job)`
(`pydra/engine/runner.py:2525-2586`); no senselab function maps an element tuple to an upstream element.
`check_runnable` keeps the refusals for pipeline, route and loop nodes, `over`, `collect` and `input_absent`
(Tasks 5, 6a-6c) and drops the three element ones: a gather over an element split (combined over the element
field within each record, in item order), an element split also fed per record, and a plain input from a
per-element node into an element split.

- [ ] **Step 1: Failing tests:** `test_recorded_reads_come_from_pydras_upstream_mapping`,
  `test_no_positional_element_derivation` (import sweep),
  `test_gather_over_elements_is_per_record_in_item_order` and `test_element_split_with_record_bound_side_input`
  (moved from Task 5), `test_plain_input_from_per_element_node_into_element_split`,
  `test_sibling_element_nodes_zip_not_product`, `test_unsupported_shape_refusal_is_typed` (those that remain),
  `test_gather_and_record_node_pair_per_record` (S6: the gather copy is a stateful upstream of its reader), and the
  compile guard `test_every_node_names_all_its_stateful_upstreams`: every compiled node reading two or more stateful
  upstreams names them all in one scalar splitter.
- [ ] **Step 2: Implement; run** the two test files.
- [ ] **Step 3:** review, commit `refactor(core): element reads are pydra's resolution`; push; CI green.

**Spec amendments:** ADR-001 (element correspondence is pydra's); plan Task 5 (two tests moved); R-208 row updated.

Amended 2026-12-08 (as built, PR #686): `_wired` names every stateful upstream (the records, a split node, the
per-record `g_` copy of an element gather) in one scalar splitter beside the element field: `("_side", "v")`,
`("_rec", "v")`, `("_e", "v")`, `("_b", "_e")`. `_check_one_per_element_parent` is deleted with the three refusals;
an element split of two `map` edges or over a per-element node's list stays `NotRunYet`, and two lists of one record
stay `nested_fan_out`. The driver knows a node's elements from the jobs pydra forms, settles or marks unrunnable, not
from its upstream results. `compile_plan` moved to `sc/runtime/execution/compiler.py` (the runner's size budget).
`provenance.py` needed no change: its reads are the job's `UpstreamRef`s. Fix round 1: a gather over a per-element node not itself split over a list is
`NotRunYet` (its copy, combined over an upstream's element field, forms no group for a record whose list is
empty, so the reader stayed blocked); lifted with G-27. A gather directly over an element split gives the empty
list for such a record.

### Task 4d-9: Terminal states, foreign errors and status from pydra's records

**Model:** opus implements; fresh opus reviews. **Tier:** logic, contract (`core-pydra`). **Implements:** audit
items 5, 8, 12 (F-6, F-7, F-10's `started`). **Depends on:** 4d-8, 4d-1g (G-22).

**What blocks it today:** `runner.py:566-570, 583-589, 846, 872` join errors by label string;
`runner.py:630-636, 893-907, 1178-1185` classify by complement; `runner.py:709` logs `started` at formation;
`sc/runtime/execution/events.py:319-351` derives `BrokenEnv` from `failed` events.

**Files:** `sc/runtime/execution/runner.py` (`self.reported` deleted, `_settle_round`, `close`, `_outcome`),
`sc/runtime/execution/events.py`, `sc/runtime/status.py` or the `status` command's reader; tests
`st/runtime/execution/terminal_states_test.py`, `st/runtime/execution/events_test.py`.

**Interfaces:** a foreign error is an entry of `GraphRunner.all_entries` the driver did not report (`reported`
false, phase not `"nodes"`); `phase` alone misreads a nested failure the runner made (G-22). The `Failed(error)` for
a result that cannot be built (`runner.py:739-741`) is `_record`ed, not left to surface as a foreign entry. A nested
job's node and element come from `Job.workflow_elements`. `blocked` is logged from `Round.unrunnable` with its
`upstream` and `path`, an unexpanded block included (`index=Block`). A job in flight or unreleased when the run
aborts gets no terminal event; `RunStatus.done` is false. Submission logs `queued`; `started` only on evidence
(upstream F-15); `status` adds `pool_status(root)`; `BrokenEnv` is the pool's hold (`NotRun(held=True)`).

- [ ] **Step 1: Failing tests:** 4d-0's three item 5 tests (xfail removed),
  `test_foreign_error_is_an_unreported_entry`, `test_nested_runner_failure_is_foreign`,
  `test_unbuilt_result_failure_is_recorded`, `test_same_label_in_two_frames_does_not_mask_a_foreign_error`,
  `test_blocked_names_its_upstream`, `test_submitted_job_reads_queued_until_evidence`,
  `test_status_reports_the_pools_holds`, `test_no_label_join` (lint: `self.reported` absent),
  `test_every_element_whose_list_was_produced_gets_a_terminal_event` (`cancel_events_test.py`, a strict xfail
  since 4d-8: a run cancelled once a record's list is produced gives every element of it a terminal event in each
  node reading it, including a per-element node not split itself, which pydra reports as one unexpanded block).
- [ ] **Step 2: Implement; run** the two test files.
- [ ] **Step 3:** review, commit `refactor(core): job states from pydra's records`; push; CI green.

**Spec amendments:** ADR-008 (event kinds and their evidence); `execution.md` (status); `user-scenarios.md` where a
status line is quoted.

### Task 4d-10: Delete the dead copies

**Model:** opus implements; fresh opus reviews. **Tier:** logic, contract. **Implements:** audit item 11 (F-10,
F-22, F-23); P-32. **Depends on:** 4d-4, 4d-9, 4d-11.

**Files:** `sc/runtime/store.py` (`ResultStore` and its entry format, `:104-121, 164-181, 227-298, 330-1198`; the
four record functions stay), `sc/runtime/execution/batching.py` (`form_batches`, `Batch`, `one_node`),
`sc/runtime/execution/executor.py` (`ItemCrashedWorker`, `CorruptItem`, `WrongKey`, `MissingItem`, `Admission`,
`PlanFragment.attempt`), `sc/runtime/execution/events.py` (`claimed`, `yielded`, `verify`, `reclaimed`,
`LeaseBreak`, `RunStatus.reclaimed`), `sc/runtime/execution/supervisor.py` (the adoption half),
`sc/runtime/execution/portable.py` (`admits`; its caller asks `PortableStore.verdict`, D-1),
`sc/runtime/execution/warm.py` (`FAULT_MARK`, `item_failure`; F-18), and every test that only kept them alive.
Copies that stay, each until its follow-up: `PoolSession.working`, `claim_leases`, `NoProgress` (F-16);
`warm.coordinator_live` (F-17); `SenselabStore`, `_EpochLease` (A-19).

- [ ] **Step 1: Failing test:** `test_no_dead_runtime_names` (import sweep over the names above, and over
  `Lease`, `LeaseState`, `BrokenLease`, `LEASE_SUFFIX` and `JobLease.check_bound`, which Task 4d-11 removed, and
  `MEM_FROM_ALLOCATION`, `check_host_budget` and `ClassMemoryUnstated`, which Task 4d-1g removed).
- [ ] **Step 2: Delete; run** the touched test files; `core-limits` and `source-digests` on CI.
- [ ] **Step 3:** review, commit `refactor(core): remove the deleted queue's remnants`; push; CI green.

**Spec amendments:** ADR-006 (retired formats: the result-store entry, the retired event kinds);
`migration-ledger.md`; `consolidation.md`.

### Task 4d-11: senselab's leases are pydra's `DirectoryLease`

**Model:** opus implements; fresh opus reviews (lease protocol: the impl-reviewer). **Tier:** logic, contract,
limits; ORCD (CPU, two nodes). **Implements:** owner decision 26; audit item 20 (F-15's lease half); `route-b.md`
row "Lease and storage probe", brought forward from M1. **Depends on:** 4d-1b, 4d-1c, 4d-5; pydra B-20, in the r7
copy Task 4d-1c vendored. Runs before 4d-10.

**What blocks it today:**
1. `sc/runtime/locks.py:128-627`: `Lease` is a second lease implementation beside
   `pydra.engine.lease.DirectoryLease`, with its own on-disk form, heartbeat and stale judgement.
2. Task 4d-5 removed `JobLease.check_bound`'s caller, so a `Lease` built from the profile is checked by nothing:
   a `renew_fraction` and `stale_after_s` under which a live holder is taken over are accepted.
3. `pydra/engine/lease.py:591-628`: `DirectoryLease.at` takes a path; it cannot work under an open directory
   descriptor, which `services.py`, `revision.py` and `run.py` rely on.
4. `packages/senselab-core/pyproject.toml:14`: the vendored pydra's dependencies are an optional extra, senselab
   requires it as `senselab-core[pydra]` (root `pyproject.toml:106`), and the `ADAPTERS` list of
   `st/lint/vendored_pydra_test.py` (Task 4d-1b) allows only the pool adapters to import it.

**Files:** `sc/runtime/locks.py` (rewritten as the adapter, about 60 lines), `sc/runtime/envs.py`,
`sc/runtime/revision.py`, `sc/runtime/measures.py`, `sc/runtime/bep028.py`, `sc/runtime/vllm_server.py`,
`sc/runtime/provenance.py`, `sc/runtime/execution/run.py`, `sc/runtime/execution/services.py`,
`sc/runtime/execution/workers.py`, `sc/runtime/execution/warm.py` (`lease_settings` moves to `locks`),
`sc/kernel/profile.py` or where `JobLease` lives (`check_bound` removed), `packages/senselab-core/pyproject.toml`
(the extra's requirements become dependencies; the extra removed), root `pyproject.toml:106` (the pin hook's
`senselab-core[pydra]` becomes `senselab-core`), `sc/vendor/pydra/**` and `uv.lock` (written by
`scripts/vendor_pydra.py` only), `st/lint/vendored_pydra_test.py` (`ADAPTERS` gains `runtime/locks.py`),
`.importlinter` (`kernel-imports-no-vendor` kept; a new `worker-imports-no-vendor`), `.github/workflows/2x-tests.yaml` (`core-only` and `core-pydra` become
`core`), `st/runtime/execution/conftest.py` (the not-collected list removed), `st/lint/host_bound_locks_test.py`,
`benchmarks/exit/orcd/step-leases.sh`; tests `st/runtime/locks_test.py`, `st/lint/pydra_boundary_test.py`,
`st/runtime/lease_callers_test.py`.

**Interfaces:**
- `locks.settings(lease: JobLease, measured_delay_s: float = 0.0) -> LeaseSettings`: the one place a profile's
  `lease` section becomes pydra's settings (the pool's, the store's and every runtime lease's);
  `attribute_delay` is the larger of the profile's floor and the measured delay (Task 4d-5). pydra's constructor
  is the bound check; its `ValueError` is raised as senselab's `LeaseBoundError` naming the profile keys.
- `locks.lease(path: Path, *, settings: LeaseSettings, directory: StorageDir | None = None, mode: int | None =
  None) -> DirectoryLease`: a named lease over the resource `path` (`DirectoryLease.at`), under `directory` when
  given. No other senselab code constructs a lease.
- Callers hold pydra's object and catch pydra's errors: `LeaseTimeout`, `LeaseUnavailable` (a subclass of
  `LeaseTimeout` in pydra, a `RuntimeError` in senselab today, so every `except` pair is re-ordered),
  `LeaseRefused`, `LeaseLost`. senselab's `Lease`, `LeaseState`, `BrokenLease`, `LeaseTimeout`,
  `LeaseUnavailable`, `LEASE_SUFFIX` and `keep_alive` are deleted (P-14: no alias). A holder that must stop when it
  is taken over reads `DirectoryLease.prove()` on its existing tick (`services.py`); breaks reach the event log
  from `DirectoryLease.broke`.
- **On-disk form:** pydra's (`<lockfile>/<token>/holder.json`). No reader of the earlier form and no check for
  it (P-14): checkouts from before and after this task must not share a `SENSELAB_CACHE` concurrently; nothing
  enforces it.
- **Import contract:** `senselab_core.kernel` and `senselab_worker` import nothing under `senselab_core.vendor`
  (import-linter, and an import in a subprocess with pydra's dependencies hidden); `senselab_core.runtime` may,
  through `runtime.locks` and the pool adapters only: `runtime/locks.py` joins the `ADAPTERS` list of the AST
  boundary test `st/lint/vendored_pydra_test.py` (grimp does not walk the vendored namespace package, so there is
  no import-linter contract for it; Task 4d-1b). Lease types are imported from
  `senselab_core.vendor.pydra.engine.lease`.
- **CI:** job `core` (Python matrix as `core-only` had): `uv sync --locked --no-editable --package senselab-core
  --group test` (the vendored pydra's dependencies are now core's); `pytest packages/senselab-core packages/senselab-worker -m "(logic or contract) and not model"`,
  the execution tests included. Job `worker-floor` and the per-sdist wheel builds are unchanged.

- [ ] **Step 0 (pydra, B-20):** the PR of § pydra follow-ups, with its tests, as the next PR of the chain
  published on top of stack F (#1122-#1126), so #1127 or later; cherry-picked onto the integration branch.
  Failing tests there: `test_named_lease_under_an_open_directory`, `test_lease_never_follows_a_symlink_at_its_name`,
  `test_lease_survives_a_renamed_parent` (the descriptor still names it), `test_lease_directories_have_the_given_mode`,
  `test_path_form_unchanged`.
- [x] **Step 1: Refresh:** done by Task 4d-1c; this task starts from the r7 copy (`integration/senselab-r7`
  @`d812feb4` of the owner's fork), which carries B-20.
- [ ] **Step 2: Failing tests:** `test_profile_with_unbounded_beats_is_refused` (red today: nothing checks),
  `test_every_runtime_lease_is_built_from_lease_settings` (AST sweep: `DirectoryLease` is constructed only in
  `runtime/locks.py`), `test_no_senselab_lease_class_remains` (import sweep),
  `test_live_holder_is_not_taken_over_within_the_bound` and `test_dead_holder_is_taken_over_after_stale_after`
  (injected clock, two lease objects), `test_measured_delay_reaches_every_runtime_lease`,
  `test_lease_under_an_open_directory_ignores_a_swapped_symlink`,
  `test_service_stops_when_its_lease_is_taken_over` (`prove()` on the tick; recorded calls),
  `test_unavailable_is_caught_before_timeout` (each caller's `except` order),
  `test_break_is_logged_from_pydras_broke`, `test_kernel_and_worker_import_with_pydras_dependencies_hidden` (subprocess),
  `test_only_the_pool_adapters_import_the_vendored_pydra` (AST, `ADAPTERS` with `runtime/locks.py`),
  `test_no_pydra_extra_is_declared`, `test_core_dependencies_include_the_recorded_pydra_dependencies`,
  `test_no_host_bound_lock` (kept; its docstring's `runtime/locks.py` sentence updated).
- [ ] **Step 3: Implement; run** `uv run --no-sync pytest packages/senselab-core/tests/runtime/locks_test.py
  packages/senselab-core/tests/runtime/lease_callers_test.py packages/senselab-core/tests/lint/pydra_boundary_test.py
  packages/senselab-core/tests/lint/host_bound_locks_test.py -m "logic or contract"`, one file at a time.
- [ ] **Step 4:** review, compact, commit `refactor(core)!: runtime leases are pydra's DirectoryLease`; push; CI
  green (`core` on the full matrix by the `full-matrix` label, since the dependency set changed).
- [ ] **Step 5 (ORCD):** `--plan` first; fresh clone at the pushed SHA; `step-prepare.sh`, then `step-leases.sh` on
  `$CPU_PARTITION`, shape `-c 8 --mem=32G -t 02:00:00`, two nodes as `step-5-crossnode.sh` does, on `$SCRATCH`
  with a fresh `SENSELAB_CACHE`. Must show: two nodes building one env take turns (one build, one wait, one
  install marker); a holder killed with SIGKILL on node A is taken over from node B after `stale_after` and not
  before (the two storage-clock ages printed); the `attribute_delay` each lease carried equals Task 4d-5's
  measured figure for that root. Evidence `<sha> <job id> <summary>`; timing from an idle node only.

**Spec amendments:** ADR-003 (one lease implementation, pydra's; the on-disk form; the bound is `LeaseSettings`';
the measured delay reaches every lease; one line: checkouts from before and after Task 4d-11 must not share a
`SENSELAB_CACHE` concurrently, and nothing enforces it); ADR-006 (the senselab lease directory
form retired; `execution-profile@8.x` `lease` keys map one-to-one to `LeaseSettings`, with
`config-derivations.md`); ADR-007 (lease and token directory modes are pydra's `mode`; `holder: anonymous` where
the profile asks for no names); ADR-009 (the kernel imports no pydra; `senselab-core` depends on pydra; the
`core-only` contract is replaced by `kernel-and-worker-import-no-pydra`); `route-b.md` (the lease row moves from
"M1, after Phase 4" to done; `storage.py`'s `StorageDir` stays, registered); `engineering.md` and `testing.md`
(the CI job list); `pydra-extension-points.md` (the descriptor-relative lease); `review-register.md` (a row for
senselab's `StorageDir` beside `pydra.utils.storagedir.StorageDir`, the duplicate this task leaves).

### Task 4d-12: A caller-owned session supplies its store to `plan` and its root to `run_dir_of`

**Model:** opus implements; fresh opus reviews. **Tier:** logic, contract (`core-pydra`). **Implements:** the
split-store finding of the 4d-4b review. **Depends on:** 4d-4. senselab only; no pydra API (r12 audit).

**What blocks it today:** with a caller-owned session, `Plan._reading` (`sc/runtime/planner.py:600-601`) opens
`results_root()`, `start` (`sc/runtime/execution/run.py:1044-1049`) falls back to it, and the run directory is
`run_dir_of(plan_hash)` under the default cache (`planner.py:898`, `portable.py:621`, `runner.py:1064-1065`), so a
session over another store splits one run across two roots.

**Files:** `sc/runtime/planner.py`, `sc/runtime/execution/run.py`, `sc/runtime/execution/portable.py`,
`sc/runtime/execution/runner.py`; tests `st/runtime/execution/session_roots_test.py`.

**Interfaces:** a caller-owned session supplies its store to `plan` and its root to `run_dir_of(plan_hash, root=)`
(`events.py:84`); no reader on that path calls `results_root()` or `run_dir_of` without the session's root.

- [ ] **Step 1: Failing test:** `test_caller_owned_session_writes_nothing_under_the_default_cache` (a session over a
  temporary store and root; the default cache an empty directory that stays empty).
- [ ] **Step 2: Implement; run** the test file.
- [ ] **Step 3:** review, commit `fix(core): a caller-owned session's store and root reach plan and the run
  directory`; push; CI green.

**Spec amendments:** ADR-006 (the run directory's root); `execution.md` (a caller's session owns its roots).

### Task 5: Compile nesting, element splits and groups; one reuse walker

**Model:** opus implements; fresh opus reviews (keys). **Tier:** logic, contract (`core-pydra`). **Implements:** design
§4.5, §4.7; P-9, P-10; R-305 checked; ruling P4-13. **Depends on:** Task 4d-10.

**From Task 4b-2 (R8, R12).** Between Task 4b-2 and this task a fully warm rerun explains every downstream node as
`awaiting`. The chase reads a stored port identity only where the record's `identity_policy.slice` equals the
reader's, as `portable.recorded_ports` does; a per-port hasher digest names no types, so it is not compared alone. The section carries `{identity, hasher}` per port and the entry's `scalar_<p>` and `elements_<p>` members hold the scalars and element references (Task 4d-7); it also records the recording lengths `ResultRef.lengths_ns` needs, so a
served entry and the plan-time chase read the context and the `scalar_<p>`/`elements_<p>` members by partial read,
and no `port_<p>` member.

**Files:** modify `runtime/execution/runner.py` (`compile_plan`, `_wired`, `SenselabStore`), `runtime/planner.py`,
`kernel/plan.py`, `runtime/explain.py`, `runtime/execution/plan_reads.py`; tests
`runtime/execution/{runner_nesting,runner_groups}_test.py`, `runtime/explain_test.py`.

**Interfaces:**
- A `pipeline` node compiles to a pydra nested workflow that declares a version and takes `scope: GraphScope{plan_hash, path}` and its `PortRef` inputs, so pydra computes its checksum; a workflow checksum addresses only the graph runner's in-memory store; each inner node keeps the senselab key
  it has when the inner graph is planned alone on the same inputs.
- `over=k` compiles to a split over the plan's group index (`Plan.groups[k]: tuple[tuple[int, ...], ...]`, record rows
  per group value, sorted), each group's record-bound inputs gathered.
- A `collect` port is one pydra input holding the sources' references in position order; its identity is Task 3's.
- **One reuse walker:** `SenselabStore.expected_hits(checksums)` asks the run's `PortableStore` through the reuse rule (`PortableStore.verdict`, pydra D-1, in r12);
  `Plan.explain()` takes node states (`deferred`, `looping`, `gated`, `absent`) and counts from pydra `plan()` over
  that store, and the counting in `plan_reads.py` and `explain.item_lines` that this replaces is deleted. Under content
  keys (Task 4b-2) `explain` chases through stored results by reading each entry's recorded `senselab` section
  (`port_identities`, `element_identities` from the context; the `scalar_<p>`/`elements_<p>` members of the
  candidate `verdict` names, by partial read; no `port_<p>` member) when `serving()` can
  name the entry (workers on this host, or `reuse: tolerant, verify: 0`), and reports `deferred` otherwise. Routes, loops and element splits not yet run
  are `deferred`.

- [ ] **Step 1: Failing tests:** `test_nested_node_keys_equal_standalone`, `test_nested_pipeline_reused_across_uses`,
  `test_mapped_nested_pipeline_elements_have_distinct_checksums`, `test_map_over_segments_runs_per_segment` (fake
  diarize → fake crop → map → fake ASR, 3 records), `test_partial_split_fails_only_its_element`,
  `test_over_participant_gathers_each_group_in_record_order`, `test_unknown_grouping_key_refused_at_plan`,
  `test_explain_counts_from_store_through_plan`, `test_downstream_of_split_is_deferred`,
  `test_keys_below_unrun_node_deferred`, `test_explain_chases_stored_results_without_port_members` (recorded reads),
  `test_explain_defers_when_serving_context_unknown`,
  `test_collect_runs_once_all_sources_done`, `test_equal_inputs_in_one_item_execute_once` (R-305 for records: pydra
  settles the twin; if not, the test records the count and R-305 stays open with owner).
- [ ] **Step 2: Implement; run** the three test files with `-m "logic or contract"` (CI `core-pydra`).
- [ ] **Step 3:** review, compact, commit `feat(core): compile nested pipelines, element splits and groups`; push; CI
  green.

**Spec amendments (Task 5, 2026-12-09).** Built: a root `pipeline` node compiles to a pydra nested workflow (`nodes.pipeline_class`) taking `scope: GraphScope{plan_hash, path}` and an `in_<port>` reference per port; its outputs are named as a task node's per pipeline output (`port_`, `scalar_`, `elements_`). The runtime reads a plan through `kernel.graph.leaf_graph` (`Plan.graph`): each pipeline inlined, its task nodes at `<pipeline>/<id>`, an edge into a pipeline port joined to each inner plain edge from it with the outer edge's kind. Node ids in `LogicalPlan.models`/`profile_slices`, `PlanPlacement.nodes`/`licenses`, `PlanFragment.node`, `JobRef.node` and `Event.node`/`upstream` are paths (`NodePath`): `logical-plan@2.0`, `placement@4.0`, `plan-fragment@9.0`, `run-event@6.0`, the previous majors retired (ADR-006 amendment 2026-12-09: a reader of an earlier major refuses a path). A job's element is its enclosing workflow elements (`Job.workflow_elements`) then its own; a nested `Unrunnable` maps to its graph node from `Unrunnable.path`, and an unrunnable pipeline element blocks that element of each of its nodes. An input pydra reads through a nested workflow (a pipeline's input or output) reads the result its resolved reference's entry names (`runner.upstream_reads`). Refused (`NotRunYet`): a pipeline in a pipeline, a pipeline reading its own input by a non-plain edge, a pipeline output passing an input through. The reuse walker is `execution/plan_walk.store_counts` (a pydra adapter): the plan's workflow driven over a `SenselabStore(served=...)` whose `expected_hits` asks `PortableStore.verdict`; jobs of nodes fed by graph inputs alone are asked from `GraphRunner.plan`, readers of upstream nodes when handed out (`GraphRunner.upstream` is valid from hand-out only); a served job is settled with `read(entry, task, outputs=summary)`. `explain` prints `nodes … deferred` in place of `awaiting upstream results`. The explain tests are `tests/runtime/execution/explain_test.py` (beside the element fixture). Not built: `over=k` (G-29) and `collect` (G-28); `check_runnable` still refuses both, and `test_over_participant_gathers_each_group_in_record_order` and `test_collect_runs_once_all_sources_done` are strict xfails (`raises=NotRunYet`). R-305 for records holds: pydra settles the twin (`test_equal_inputs_in_one_item_execute_once` passes at base and head).

**Spec amendments (Task 5 fix round 1, 2026-12-09).** A pipeline's inner node whose splits inlined do not extend the pipeline's own (`kernel.graph.hoisted_nodes`; a per-record hint inside a pipeline mapped per segment) is compiled beside the pipeline at the root, once per its own element; the pipeline's nodes read its outputs through pipeline inputs `h_<i>` paired with it by state key, a pipeline output from it is read from it, and the pipeline takes only the input ports its own nodes read. A pipeline element blocked upstream blocks its own nodes, not the hoisted ones. Refused at plan (`NotRunYet`, `planner._check_hoisted`): a pipeline whose nodes read both a split hoisted node and a per-record input, because pydra cannot pair the records with a deeper state and an element field (G-31). A failed job in a twin pipeline element ends the run as flat: the twin element's own `run` entry is not foreign when the driver settled one of its jobs failed (`runner.foreign_errors`). `explain` counts each job (`StoreCounts.jobs`): a job sharing its key with one counted before it is servable, an entry that cannot be read is undetermined with the error in `why`, and a node is deferred when it reads a node with a job not settled, or its pipeline has an element pydra has not expanded. The explain tests assert the counts against a run's events on cold, partly warm and warm stores, flat and nested, with a repeated row.

**Spec amendments (Task 5 part 2, 2026-12-09).** The vendored pydra is at r16 (ADR-009 amendment 2026-12-09). `Plan.groups[k]` holds the record rows of each value of `k`, values sorted (`planner.record_groups`); a record holding no value of `k` is refused at plan (`NotRunYet`). An `over=k` node reads each per-record source through a copy combined over `records.row` by those positions (`combine(..., by=)`, G-29), named `o_<i>-<source>`; its element is the group's index, and the copy settles as its source's twin. A `collect` port is one list input of its sources' outputs in position order, its upstreams named in the node's scalar splitter (G-28); its identity, like an `over` node's per-record read, is `gather_identity` in order, and `runner.upstream_reads` reads each leaf at the port its resolved reference names. Refused at plan (`NotRunYet`, `planner._check_groups`): a node run per record or element reading a node run per group (G-30), a gather of an `over` node, a pipeline reading an `over` node or read by one, and an `over` node fed by a graph input's `map`, a `collect` edge, or a per-record gather of an element split; also a `collect` of a graph input. The runtime applies no port `absent` mode to any read, so a collected `Absent` reaches its reader in its position.

### Task 6a: Compile absence

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract (`core-pydra`). **Implements:** design §4.5
(absence), I-6, H-4. **Depends on:** Task 5.

**Files:** modify `runtime/execution/runner.py`, `runtime/execution/absence.py`, `runtime/planner.py`; tests
`runtime/execution/runner_absent_test.py`.

**Interfaces:** a task's `TaskSpec.absent` becomes each pydra input field's `absent=`; a worker's returned kernel
`Absent` is converted by `absence.to_pydra`; a plan-time `unfitted` node (Task 8) compiles to a pydra constant `Absent`
output, so propagation is pydra's and no planner pass walks descendants. The driver reads `Settled(how="gated"|"absent")`, `Round.loops` and `Round.absent_nodes` on the path Task 4d-9 builds for `Round.unrunnable`; the absence suffix is pydra's, on pydra's checksum.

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
reaches pydra as `Absent`); outputs merge through `select(n)` (`n` = cases plus `otherwise`). A gate is a stored result, so a resume reads it from the store. The driver reads `Settled(how="gated"|"absent")`, `Round.loops` and `Round.absent_nodes` on the path Task 4d-9 builds for `Round.unrunnable`; the absence suffix is pydra's, on pydra's checksum.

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
typed `bool` output (Task 4c); the round body is a versioned nested workflow whose record holds content-keyed
references (Task 4b-2) and no round index (`index=None`), so pydra's checksum repeats for a repeated round and its cycle
stop fires; no checksum is supplied (decision 20, `test_no_checksum_is_supplied_anywhere`);
`r<k>` appears only in event and provenance ids (`<loop>/r<k>/<node>`). `stopped` is pydra's reason. senselab adds no convergence logic; `until` is a declared task's result. The driver reads `Settled(how="gated"|"absent")`, `Round.loops` and `Round.absent_nodes` on the path Task 4d-9 builds for `Round.unrunnable`; the absence suffix is pydra's, on pydra's checksum.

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
owner decision 15. **Depends on:** Task 0. The run config's `identity` section gains `environment` (a backend → mode mapping merged over the selected policy's); it is in `config_hash`.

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
  = "bytes"` (`"close"` once Task 4b-3 lands), `policies: Mapping[str, <identity-policy@1.0 body>]` (user-registered,
  merged over the packaged `identity-policies@1.0`). It is merged like any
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
**Implements:** R-327, R-328; R-257 and R-258 checked against pydra's bisection. **Depends on:** Tasks 0, 7, 4d-7.

**Files:** modify `runtime/execution/warm.py`, `runtime/execution/providers.py`, `testing/contracts.py`; tests
`runtime/execution/{warm_batch,warm_pool}_test.py`.

**Interfaces:**
- The compiled node's class declares pydra's `batched=` and no constant `batch` (4d-7 deletes `WorkerCall`), so
  `MeasuredFit` probes N per residency, hardware and class. The batched callable notes each job's run facts
  (`portable.ran`, `portable.py:284-296`) per job, not once per batch. A backend whose formation is `keyed` (I-3), or
  whose batch-invariance run is missing or failed (`catalogue.batch_invariance: {<backend>: <evidence sha and job>}`),
  is submitted through the unbatched class, one job per request; the class is chosen at submit.
- `workers_per_device` from `execution-profile@7.0` reaches pydra's `WorkerClass.workers_per_device`.
- The contract-test generator emits `test_batch_invariant_<backend>` for every backend: outputs at size 1 and at each
  probed size equal under run-config thresholds, run on the backend's env (tier `env`, ORCD H100).
- `batched=` is declared on the compiled node's class (Task 4d-2), the one task the pool runs. pydra records a batched callable as `py@1` (`pydra/utils/identity.py:149-150`), which Task 4d-2's invariant refuses: pydra follow-up E-5 (in r13, 4d-1g) records a versioned task's batched callable by name and version. The bucket index is in no key; the grid id is in `call`.

- [ ] **Step 1: Failing tests (local, fake stack):** `test_invariant_backend_submits_batched_class`,
  `test_keyed_backend_one_job_per_request`, `test_backend_without_invariance_evidence_unbatched`,
  `test_batched_outputs_equal_single_outputs` (64 items), `test_resource_fault_at_load_not_bisected` (R-257),
  `test_mixed_content_and_oom_request_resends_resource_items` (R-258), `test_workers_per_device_reaches_worker_class`,
  `test_generator_emits_batch_invariance_per_backend`, `test_batched_node_record_holds_no_py_digest`,
  `test_batched_call_notes_run_facts_per_job`, `test_golden_records` re-cut for batched classes.
- [ ] **Step 2:** if pydra's bisection fails R-257 or R-258, that test is `xfail(strict=True)` naming F5 or F6 and the
  rule is written in `execution.md` (amendment "Phase 4 batching"); senselab adds no bisection of its own.
- [ ] **Step 3: Implement; run** `uv run --no-sync pytest packages/senselab-core/tests/runtime/execution/warm_batch_test.py -m "logic or contract"`.
- [ ] **Step 4 (ORCD H100):** the batch-invariance tests of the shipped backends; Task 0 Step 4 rerun through the
  batched class; must show per-item time at the probed N below size 1 and every output equal to size 1.
  `workers_per_device` stays 1 in packaged profiles; its derivation names this measurement.
- [ ] **Step 5:** review, compact, commit `feat(core): batched worker calls, workers per device, batch invariance`; CI
  green; merge; register R-327, R-328 closed; R-257, R-258 closed or re-pointed to F5, F6.

### Task 8: Dataset profiles and the P-12 check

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
  None`, `columns: Mapping[str, ChannelInfo]`, `rate: float | None`, `clock_id: str`; Task 10's reader consumes it),
  `fitted: Mapping[str, float | None]` (`None` = unfitted), `artifacts: Mapping[str, ArtifactRef]`.
- Not in Phase 4 (owner decision 33): `TaskProtocol`, the `protocol` record view, `lexicons` and `cohort` land with
  their first reader, in a later `dataset-profile` version; Task 2's `out-of-protocol` cause has no reader until then.
- A task declares `profile_slices=("dataset.fitted.<group>", ...)`; the slice is in its key (I-1). A declared slice
  holding `None` makes that node `Absent(content, unfitted)` for every record at plan time, compiled as a constant
  (Task 6a), recorded in the plan and listed by `explain`.
- `check_dataset_coupling.py`: (a) structural (AST, all of `packages/*/src`): no subscript or attribute read of a
  record's `entities` or `sidecar` with a literal key in task or pipeline modules; dataset facts reach code only as
  declared slices; (b) a deny-list of profile names and sidecar key paths (not entity sources) from the fixture
  profiles in CI and from any profile passed with `--profile`.

- [ ] **Step 1: Failing tests:** `test_threshold_change_rekeys_only_its_readers`,
  `test_sidecar_mapping_change_rekeys_only_readers`, `test_unfitted_slice_plans_absent_without_job`,
  `test_undeclared_slice_read_raises`, `test_coupling_check_flags_literal_sidecar_read`,
  `test_coupling_check_flags_profile_sidecar_key`, `test_coupling_check_clean_on_packages`.
- [ ] **Step 2: Implement; run** the three test files with `-m "logic or contract"`.
- [ ] **Step 3:** review, compact, commit `feat(core): dataset profiles and the coupling check`;
  push; CI green. Spec: ADR-006 row `dataset-profile@1.0`; P-12's check names the script.

### Task 9: Full dataset adapters

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract. **Implements:** design §4.6 (adapters), P-11,
P-12 (the two exit profiles), I-7, H-6; R-281. **Depends on:** Task 8.

**Files:** modify `kernel/dataset.py`, `runtime/bids.py`, `runtime/datasets.py`; tests `runtime/{bids,datasets}_test.py`,
`runtime/bids_tree_fixture.py`; create `tests/fixtures/profiles/{adult-speech-fixture,synthetic-cohort}/`,
`testing/synth_cohort.py` (moved here from Task 24 Steps 2-3 by owner decision 33).

**Interfaces:**
- `IgnoredReason = Literal["outside-grammar", "derivative", "symlink-out-of-root", "entity-mismatch", "caseless-collision",
  "unreadable"]`; `BidsDataset.ignored: Mapping[IgnoredReason, tuple[str, ...]]`.
- `bids_dataset(root, *, profile: DatasetProfile | None = None, datatype=None, suffix=None, extensions=(".wav", ".flac"))`:
  `fullmatch` names; a filename entity equals its directory's; sidecar fields through `profile.sidecar`; entities,
  levels and views from the profile (BIDS defaults without one).
- `Dataset.groups(by: str) -> Iterator[tuple[str, Dataset]]` (sorted, closed under `by`, I-7);
  `Dataset.layers() -> Mapping[str, Dataset]` (BIDS `derivatives/<pipeline>/` as annotation layers, never raw records).
- `datasets.from_frame(frame, *, id_column="id")`, `datasets.from_hf(dataset, *, columns: Mapping[str, str])`,
  `datasets.from_mapping(mapping)`; pandas and `datasets` imported lazily.
- **The two P-12 exit profiles** (neutral names): `adult-speech-fixture` for the public LibriSpeech BIDS fixture
  (BIDS entities, its sidecar mapping, views), and `synthetic-cohort` with another entity scheme (`participant`,
  `visit`, `activity`) and `fitted` values `null`; `testing/synth_cohort.py` synthesizes its recordings (tones, noise,
  a two-voice mix) as an in-memory dataset and as a BIDS-like tree.

- [ ] **Step 1: Failing tests:** `test_every_requested_file_is_record_or_ignored`, `test_fullmatch_names`,
  `test_filename_entity_must_equal_directory`, `test_derivatives_never_raw_records`, `test_layers_expose_derivatives`,
  `test_groups_closed_under_level`, `test_sidecar_read_through_profile_mapping`,
  `test_same_pipeline_runs_on_bids_and_frame` (P-11), `test_both_fixture_profiles_load`,
  `test_synthetic_has_disjoint_entities`, `test_coupling_check_clean_with_both_profiles`.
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

**Files:** create `signal/tasks/{channels,filter,rescale,crop}.py`, `signal/data/filter.yaml`; scipy added to the root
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
  channel `type`; profiles in `signal/data/peak_profiles/{accel_step,ecg_rpeak}.yaml` with band, refractory period,
  prominence and rate prior; the `speech_syllable`, `cough_onset` and `breath` profiles had only triage readers and
  are deferred with it, owner decision 33); a value a dataset must fit is `null` in the packaged profile and read from
  `dataset.fitted.peaks.<profile>`. The task declares `dataset.fitted.peaks.{profile}`, filled from the node's params
  at plan time (Task 8), so `profile` needs a concrete default: a None cannot fill it, and the choice by channel
  `type` happens when the node is built, not in the body. The body reads slices by their resolved name
  (`dataset.fitted.peaks.ecg_rpeak`), as `LogicalPlan` and `DeclaredSlices` hold them, never by the template.

- [ ] **Step 1–3:** `test_synchronize_recovers_planted_offset_and_drift`, `test_impute_records_what_was_imputed`,
  `test_regularize_never_zero_fills`, `test_detect_peaks_profile_by_channel_type`, `test_unfitted_peak_value_is_absent`,
  `test_detect_peaks_one_engine_all_profiles`; contract tests; review, commit, CI green.

*Built 2026-12-14 (design 4.15 amendment).* `profile` defaults to `ecg_rpeak` and `default_profile(channel_type)` is the
choice by channel type when a node is built; `signal.detect_peaks` gives two `Events` ports (`peaks`, `prominences`,
R-352); `signal.regularize` takes a `Recording` and gives a `RegularSeries`, not `like=` (R-353); the values of a node's
slices reach its body (design 4.15).

### Task 12c: Environment grouping mechanism (P-24)

**Model:** sonnet implements; opus reviews (env identity). **Tier:** logic, contract. **Implements:** design §4.11,
P-24, owner decision 3 (mechanism early). **Depends on:** Task 0b. Every task that adds an env (13, 14, 16-19) uses
it.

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
  `test_feature_not_offered_by_backend_refused`; `test_member_<name>_parity` per C-5 member owned
  here (at the Task 1 mark; the triage member `voice_phonation_pitch` is deferred, owner decision 33) on the
  LibriSpeech fixture (ORCD); `test_batch_invariant_praat`,
  `test_batch_invariant_opensmile`; `test_defaults_declared_per_member`; review, commit, CI green; C-5 closed.

### Task 14: C-1 completed: SSL embeddings as a backend of `audio.embeddings`

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract, env (ORCD H100). **Implements:** C-1 (owner
decision 8); alpha PR #649's behaviour. **Depends on:** Tasks 1b, 11c, 12c.

**Files:** `audio/tasks/embeddings/{transformers,transformers_backend}.py` written from the 1.x `ssl_embeddings/` (not
moved); `audio/tasks/embeddings/windowing.py` deleted, windows from `signal.windows` (one windowing engine; the
speechbrain outputs stay byte-equal, so no key changes).

**Interfaces:** the `transformers` backend returns one vector, the mean over frames of the output layer
(`layers="output"`, `pool="mean"`, the one-vector ruling of 2026-11-29), so it declares no `supports`; encoder-decoder
models use the encoder only (#649). The brief's wider `supports` (`last`, `all`, integer tuples, `none`) needs an
unpooled output type and was R-358; the owner decided on 2026-12-17 that all layers are an option (Task 14b below).

- [x] **Step 1–3 (PR 711; the ORCD runs, review and C-1 closing are owed):** contract tests; `test_encoder_decoder_uses_encoder_only` (tiny config, no download);
  `test_member_ssl_embeddings_parity` (1.x, ORCD, cpu and H100); `test_speechbrain_outputs_unchanged_by_signal_windows`;
  `test_batch_invariant_transformers_embeddings`; review, commit, CI green; C-1 closed; ledger (if #649 is open, the row
  names the PR head SHA and Task 1 reconciles on merge).

### Task 14b: all layers of `audio.embeddings` (owner decision, 2026-12-17)

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract, env, usecase (ORCD H100). **Implements:** C-1's `extract_ssl_embeddings`; R-358. **Depends on:** Task 14.

**Interfaces:** `EmbeddingsParams.layers` (`output`, `all`) and `.pool` (`mean`, `none`); outputs `embedding` and `layer_embeddings` (`LayerEmbeddings`, `layer-embeddings@1.0`), one `Absent`; `BackendSpec.supports` on `speechbrain`; per-model `ALL_LAYERS_SAMPLES` under a 4 GiB per-worker budget.

- [x] **Steps:** result type with its comparison, identity policy and samples; task `audio.embeddings`@2; the `transformers` encoder returning every hidden layer; plan-time refusal by `speechbrain`; parity against 1.x on LibriSpeech for both models (`step-ssl.sh`); the limits measured; derivations and R-358; review, CI green.

### Task 15: explore_conversation and health_measurements as pipelines

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract, usecase (ORCD). **Implements:** design §6.2,
P-9, P-11. **Depends on:** Tasks 4b-4, 5, 9, 11a, 12a, 13, 14.

**Files:** `pipelines/explore_conversation.py`, `pipelines/health_measurements.py`, written from the 1.x modules
(not moved; tutorials import them); tests `packages/senselab/tests/pipelines/`.

**Interfaces:** each module exposes `build(config: LoadedProfile | None = None) -> Pipeline`, models and windows from
the run config (`run.pipelines.<name>`):
- explore_conversation: `signal.resample` → `signal.channels(mean)` → `audio.diarize` → `signal.crop(turns)` →
  `map` → `audio.speech_to_text`, `audio.embeddings` (speaker model; and SSL model, a second node of the same task),
  `audio.voice_features` → `gather` per record → `signal.place` (transcripts and feature intervals back on the
  recording's clock). Every edge validates through `like=` (an `Audio` in, `Audio` elements out).
- explore_conversation's per-turn chain (`signal.crop` element → `audio.speech_to_text`, `audio.embeddings`,
  `audio.voice_features`) is its own builder, `turn_pipeline(config) -> Pipeline`, nested by `build` (Task 31 Step 3
  runs it alone and nested).
- health_measurements: `audio.voice_features(praat)` per record, then `signal.summarize` with `over=` the dataset's
  top grouping level (Task 31 Step 2's exit pipeline).

- [ ] **Step 0 (R-376):** declare `pipelines` in `RunConfigFile`: a mapping of pipeline name to slice, each slice checked against its module's `SETTINGS` (`pipelines/voice_activity.py` reads `model`), so a run config file the packaged pipelines read is not refused as an unknown key; test that one file serves both `build` and the run.
- [ ] **Step 1–3:** `test_explore_conversation_graph_validates`, `test_health_measurements_graph_validates`,
  `test_turn_pipeline_nested_keys_equal_standalone`, each end to end on the fake stack (logic); usecase on a two-speaker mix of two LibriSpeech fixture utterances and on the
  LibriSpeech BIDS fixture (ORCD, CPU and H100): every node completes; outputs compared to the 1.x workflow on the same
  inputs under run-config thresholds; review, commit, CI green; ledger rows.

### Task 16: Merge C-6: `audio.classify` (scores) and `labels.membership`

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract, env (ORCD). **Implements:** merge C-6.
**Depends on:** Tasks 0b, 1b, 12c.

**Files:** written from 1.x `classification/` (with `label_scores.py` and `level_probe.py`; not moved):
`audio/tasks/classify/{common,transformers,transformers_backend,yamnet,yamnet_backend}.py`,
`labels/tasks/membership.py` (a module `labels/membership.py` collides with the generated function), and
`audio/tasks/item_audio.py` (the reader `speech_to_text` and `classify` share); no `yamnet_class_names.json` (an
isolated worker places Python modules only; the pinned archive carries its class map); YAMNet env (TensorFlow);
catalogue pinned by commit.
`labels.ontology` (C-18) and `labels/data/ontologies/` leave Phase 4 (owner decision 33): its AudioSet source
categories are a Phase 5 task, its triage members are deferred.

**Interfaces:**
- `audio.classify` (`Audio` → `Intervals` with every label's score per window); Params `win_length_s`, `hop_length_s`;
  backends `transformers` (AST and emotion models by `model`, host) and `yamnet` (tf, isolated). Scene and emotion
  recognition are model choices.
- `labels.membership` (`Intervals` of scores → `Intervals` of the top labels per window); Params `top_k: int = 1`
  (from the kept members `top_label` and `top_k_labels`; the triage member's `floor` is not a parameter). Host task;
  changing it never reruns the model.

- [x] **Step 1–3 (PR 712; the ORCD runs, review and CI are owed):** contract tests; `test_member_<name>_parity` per C-6 member (1.x `classify_audios` with AST, YAMNet
  and an emotion model at the Task 1 mark; `top_label` and `top_k_labels` for C-17) on the fixture (ORCD);
  `test_membership_change_does_not_rekey_classify`; `test_batch_invariant_ast`, `test_batch_invariant_yamnet`;
  `test_defaults_declared_per_member`; review, commit, CI green; C-6 closed (its Phase 5 members aside). The batch-invariance
  tests are the generated `test_batch_invariant[...]` cases of `audio.classify/transformers` (AST) and `yamnet`; the
  C-6 group stays open for `emotion2vec` and `hear_events` (Phase 5), and R-359 is provisional and R-360 is resolved by the split of `classify_emotions`. The parity reference is alpha `c4bb902b71725dd758dfad92b9f6fc182c71fef6`, the 1.x parent of the Task 1 mark (a 2.x commit that cannot run `classify_golden_1x.py`).

### Task 17: Speech enhancement (SepFormer)

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract, env (ORCD H100). **Implements:** C-24 (1.x
`speech_enhancement`), 1.x `scene_quality/brouhaha.py`; general backends (owner decision 33). **Depends on:** Tasks
0b, 1b, 12c.

**Files:** `audio/tasks/enhancement/{speechbrain,speechbrain_backend}.py` written from 1.x `speech_enhancement/` (not
moved), in the speechbrain env group; `audio/tasks/scene_quality/{brouhaha,brouhaha_backend}.py` from 1.x
`scene_quality/brouhaha.py`, with the env lock `env_locks/brouhaha.txt`; `audio/tasks/pinned_speechbrain.py` (the pinned
snapshot load the `speechbrain` embeddings worker and `sepformer` share) and `audio/tasks/isolated_host.py`.

**Interfaces:** `audio.enhance` (`Audio` → `Audio`, the input's rate and length); backend `sepformer`. The `residual`
port had only triage readers and is not declared (owner decision 33). Task 17 also ports Brouhaha as
`audio.scene_quality` (`Audio` → `Intervals` of per-frame VAD, SNR and C50; backend `brouhaha`, isolated).

- [x] **Step 1–3 (PR 713; the ORCD runs, review and CI are owed):** contract tests (length and rate preserved); parity against 1.x on the
  fixture (`test_member_enhance_audios_parity`, `test_brouhaha_frames_parity`); the generated `test_batch_invariant_sepformer` and
  `test_batch_invariant_brouhaha`; review, commit, CI green. C-24 stays open for `spectral-mask`, `clearvoice` and `driftse`
  (Phase 5); R-361 and R-362 are the owner's.

### Task 18: The NeMo stack: Sortformer and Canary-Qwen (C-7)

**Model:** sonnet implements; opus reviews (env and license). **Tier:** contract, env (ORCD H100). **Implements:**
a diarization backend and an ASR backend (general backends, owner decision 33); P-8; C-7 (a model or stack is a backend, never a task). **Depends
on:** Tasks 0b, 1b, 12c.

**Files:** env group `nemo` (lock excludes the quarantined `lightning` 2.6.2 and 2.6.3); backends of `audio.diarize`
(`speaker_diarization/sortformer*.py`) and of `audio.speech_to_text` (`speech_to_text/canary_qwen*.py`), written from
the 1.x subprocess workers; catalogue, env and model license records.

- [x] **Step 1–3 (PR 715; the cuda runs, review and CI are owed):** contract tests; `test_no_task_per_backend`; env
  `nemo` built and run on cpu; parity against 1.x on the fixture (`test_member_diarize_sortformer_parity` DER 0.0,
  `test_member_transcribe_canary_qwen_parity` WER 0.0; the model emits no word times, so the brief's word times are
  `audio.align`'s, Task 19); the generated `test_batch_invariant_sortformer` and `test_batch_invariant_canary-qwen`
  (the case is named by the backend, which keeps its hyphen); review, commit, CI green. C-7 and C-22 stay open;
  R-367 to R-370 are the owner's.

### Task 19: Qwen3-ASR and `audio.align` (Qwen3 aligner, MMS, pasketti-phonetic) (C-7)

**Model:** sonnet implements; opus reviews. **Tier:** contract, env (ORCD H100). **Implements:** an ASR backend and
`audio.align` (general backends, owner decision 33); the two child-speech models the owner asked for on 2026-12-12;
C-7, C-23. **Depends on:** Tasks 0b, 1b, 4b-4, 12c.

**Files:** env group `qwen-asr`; backends `speech_to_text/qwen_asr*.py`; task `audio.align` in
`audio/tasks/forced_alignment/` with backends `qwen-aligner` (qwen-asr group), `mms` (transformers, host, the
per-language adapter pinned by commit) and `pasketti-phonetic`. Whether `audio.align` runs after a recognizer with
native word times is a run config choice, not a second path. Catalogue entries for both child-speech models, pinned by
commit, each with its `bigcode-openrail-m` license record.

**Interfaces:**
- `audio.align` (`Audio` + `Transcript` → `Transcript` with word spans); Params `language: Language | None`.
- `drivendata/pasketti-word`, a Qwen3-ASR fine-tune for child speech, is a model of the `qwen-asr` backend of
  `audio.speech_to_text`, run through `qwen_asr` with vLLM (GPU); a catalogue entry, not a backend.
- `drivendata/pasketti-phonetic`, WavLM-Large with a CTC head, is the phoneme recognition and alignment backend
  `pasketti-phonetic` of `audio.align`: IPA phones and word boundaries on its 20 ms frame grid, so the output carries
  `time_step_ns` from the model's conv strides (Task 4b-4). It runs in fp32 only; the backend declares no other
  dtype.

- [x] **Step 1–3 (PR 717; the cuda runs, review and CI are owed):** contract tests; env `qwen-asr` built and run on cpu; parity against 1.x on the fixture (`test_member_transcribe_qwen_parity`, `test_member_align_qwen_aligner_parity`, `test_member_align_mms_parity`: text equal and word boundaries within one frame; `test_pasketti_word_parity_and_error_rate_on_the_fixture`; `test_pasketti_phonetic_on_the_fixture`), `test_pasketti_phonetic_time_step_from_conv_strides`, `test_pasketti_phonetic_refuses_non_fp32`; the generated `test_batch_invariant_qwen-asr`, `..._qwen-aligner`, `..._mms` and `..._pasketti-phonetic` (the case is named by the backend, which keeps its hyphen); review, commit, CI green. C-7 and C-23 stay open; R-371 to R-375 are the owner's. Fix round 1 (B-1, I-1 to I-4 of the review): context decode and edge words without a span for `pasketti-phonetic`, per-segment outcomes, `qwen-asr` batch of one and a 120 s limit, `align_words_mms_fa` open.
  (original text, kept for the record: ORCD parity against 1.x for Qwen3-ASR and both aligners (word boundary error under
  run-config thresholds); `test_pasketti_phonetic_time_step_from_conv_strides`,
  `test_pasketti_phonetic_refuses_non_fp32`; ORCD: `pasketti-word` and `pasketti-phonetic` on the fixture (WER, word
  boundary error) recorded; `test_batch_invariant_qwen_asr`, `test_batch_invariant_qwen_aligner`,
  `test_batch_invariant_mms`, `test_batch_invariant_pasketti_phonetic`; review, commit, CI green, ledger rows.

### Task 19b: Merge C-11: voice activity as pipelines

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract, env (ORCD). **Implements:** merge C-11: the 1.x
`detect_human_voice_activity_in_audios` becomes a composition, not a task. **Depends on:** Tasks 5, 12a.

**Files:** `pipelines/voice_activity.py`: `build(config) -> Pipeline` = `audio.diarize` → `signal.spans(union)`. No
`strategy` parameter: the energy composition had only audio_analysis members and is not migrated (owner decision 33;
it is `signal.envelope` → `signal.activity`, both 2.x tasks). No `audio.voice_activity` task.

- [x] **Step 1–3 (PR 718; the cuda run, review and CI are owed):** `test_member_detect_voice_activity_parity` (the one member this task ports; the other three are not migrated or Phase 5) on two-speaker LibriSpeech recordings against 1.x at alpha `c4bb902b`, cpu;
  `test_diarization_vad_reuses_pipeline_diarize` (logic: the nested diarize node and a direct `audio.diarize` on the same recordings are one job) and `test_diarization_vad_runs_diarize_once_on_real_weights` (usecase: `finished` twice, `cache_hit` twice); `test_defaults_declared_per_member`; review, commit, CI green. C-11 stays open for the Phase 5 `qc_voice_activity_detection`; R-376 is the owner's.
  (original text, kept for the record: `test_member_<name>_parity` per C-11 member on the fixture (ORCD for the diarization strategy);
  `test_diarization_vad_reuses_pipeline_diarize` (inside a larger pipeline, diarization runs once);
  `test_defaults_declared_per_member`; review, commit, CI green; C-11 closed.)

### Task 20c: Merge C-10: speaker enrollment and similarity

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract, env (ORCD). **Implements:** merge C-10.
**Depends on:** Task 14.

**Interfaces:** `audio.speaker_enrollment` (`list[Embedding]` (+ `Intervals`) → `Embedding`, run `over=` a grouping
key); Params derived from the kept member `estimate_speaker_embedding` only (owner decision 33; the triage
`enroll_session` and `enroll_participant` are deferred). `audio.speaker_similarity`
(`Embedding` × `Embedding` → `Annotation` with a score); Params `measure: Literal["cosine", "centred_cosine"]`.

- [x] **Step 1–3 (PR 728; the ORCD runs and the review are owed):** `test_member_<name>_parity` per member (1.x
  `estimate_speaker_embedding_from_audios`, `speaker_verification`, `centred_cosine_similarity`);
  `test_enrollment_vector_from_n_recordings`; `test_defaults_declared_per_member`; contract tests; review, commit, CI
  green; C-19 closed, C-10 stays open for its deferred triage members. `audio.speaker_enrollment` takes the embeddings
  alone: the `Intervals` of the brief name a window grid that is `signal.windows`' to give, and `min_speech_s`
  belongs to deferred members. The cluster rejection is an option of enrolment, and centring is `audio.embedding_mean` and
  `audio.embedding_centre` upstream of the cosine (owner, 2026-12-19; R-380).

### Task 29a: Merge C-12: `audio.redact`

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract. **Implements:** merge C-12. **Depends on:**
Task 1b.

**Interfaces:** `audio.redact` (`Audio` + `TextSpans` + `Transcript` → `Audio` with `Intervals` masked); Params
`pad_s` (1.x `padding_ms`; padded spans that overlap merge), `fill: Literal["silence", "bleep"]`, `bleep_hz: float |
None`, each from the 1.x `plan_redactions` and `apply_redactions` (no parameter of a deferred member, owner decision
33). The 1.x `detect_pii_in_audios` becomes the `speech_pii` pipeline (Task 29c, deferred with video),
not a task.

- [x] **Step 1–3 (PR 727; review and CI are owed):** `test_member_plan_redactions_parity` and `test_member_apply_redactions_parity` (1.x at alpha `c4bb902b`, LibriSpeech, cpu: silence bit for bit, bleep within the run config's `samples` bound, measured 0.0); `test_defaults_declared_per_member`; contract tests; review, commit, CI green; C-12 closed; R-379 is the owner's.
  (original text, kept for the record: `test_member_<name>_parity` per member (1.x `plan_redactions`/`apply_redactions` at the Task 1
  mark); `test_defaults_declared_per_member`; contract tests; review, commit, CI green; C-12 closed.)

### Task 30: Environment grouping and identity-noise measurements

**Model:** sonnet implements (ORCD submission); opus reviews. **Tier:** env (ORCD). **Implements:** owner decision 3
(measurement late); the `close` precisions rederived over every shipped backend. **Depends on:** Tasks 4b-3,
13-19.

- [ ] **Step 1 (ORCD):** `scripts/env_grouping.py` over every lock; env count and per-worker resident memory of
  explore_conversation and of one run of every shipped backend, with the grouping and with one env per backend, on one
  H100 node. Must show fewer envs and
  every member's parity test passing in its group env. The numbers go into `env_grouping.yaml`'s derivation.
- [ ] **Step 2 (ORCD, H100 and a CPU partition):** `benchmarks/identity/noise.py` rerun over every shipped backend
  (the Phase 4 types included: enhanced audio, NeMo, Qwen and pasketti outputs, the new signal and label types): which types
  still differ across hardware, and whether any difference exceeds its `comparison.yaml` tolerance. Must show the
  table; a type over its tolerance is flagged to the owner.
- [ ] **Step 3:** commit; spec: design §4.11 measured line.

### Task 31: Phase 4 exit checks

**Model:** sonnet implements; opus reviews; the P-1 check uses a fresh sonnet agent with no repository access.
**Tier:** all. **Depends on:** Tasks 0-30 outside § Deferred. The identity checks read `st/data/golden_records.json`; caches written before Task 4d-2 are refused (`senselab-identity@4`) and recomputed once.

- [ ] **Step 1 (quick gate):** `2x-tests` green at the head of `2x/phase-4`, `core-pydra` included. Not part of the
  heavy evidence (owner decision 13).
- [ ] **Step 2 (P-12, ORCD CPU; owner decision 33: no B2AI):** `health_measurements.build()` planned and run on the
  public LibriSpeech BIDS fixture under `adult-speech-fixture` and on the synthetic cohort under `synthetic-cohort`
  (Task 9), changing only the dataset profile; its `signal.summarize` groups by each profile's top grouping level: the
  two graph digests are equal; every node of every record completes or is a typed `Absent`; each typed content fault
  is a failure, explained per element in the evidence; `check_dataset_coupling.py` with both profiles finds nothing in
  `packages/`. The unfitted-threshold clause is met by Task 8's `test_unfitted_slice_plans_absent_without_job`, since
  no kept pipeline reads a fitted slice. Must show 0 unexplained failed elements on both runs.
- [ ] **Step 3 (P-9):** explore_conversation's `turn_pipeline(config)` (Task 15) run standalone on a turn, then
  nested in `explore_conversation.build()` on the recording holding it: the run's events show every inner node of the nested run served from the store (keys computed at
  run time). `explain` after the standalone run counts every inner node as a reuse on a host session and reports
  `deferred` on a remote one (Task 5's one rule).
- [ ] **Step 4 (P-26):** `signal.spectrum` and `signal.activity` as one task object on the LibriSpeech fixture and on
  the manifest's public accelerometry recording read through `open_series`; a planted tone's band power on synthetic
  accelerometry matches its known value under run-config thresholds.
- [ ] **Step 5 (P-10, P-5, ORCD):** `explore_conversation` over 1000 LibriSpeech records planned under `laptop` and
  `orcd`: one plan hash, placement-only diff (the plan hash covers graph, manifest, pins, profile slices and the
  identity policy, none of which needs a run; job keys below the roots are `deferred` in both); interrupted at a third
  and resumed: the resume's events show executions = elements with no committed result, everything else served, no ref
  resolution. Cross-hardware: the same 100 records run on an H100 node and on a CPU node under `close`: each node's
  port identities are compared across the two runs (same precision → same digest), the equality rate is recorded per
  type, and a CPU rerun after the H100 run (reuse policy `equivalent`, `verify: 0`, the diarizer forced to recompute)
  serves every job whose input digests came out equal; the types Task 4b-3 Step 0 flagged are listed in advance as
  expected reruns. Then Task 6b's `test_resume_takes_recorded_branch` and Task 6c's
  `test_resume_replays_loop_rounds_from_store` run on the ORCD warm pool; the evidence states that routes and loops
  have no shipped Phase 4 pipeline yet.
- [ ] **Step 5b (batching, ORCD H100):** on Step 5's run, model loads per residency (must equal the residency count)
  and per-item time at the probed batch against batch 1, recorded.
- [ ] **Step 5c (content cutoffs, evidence):** on the Step 2 and Step 5 runs, count per node the jobs whose inputs were
  served because a recomputed upstream gave digests equal under the policy (cutoffs); recorded as evidence.
- [ ] **Step 6 (the heavy run, ORCD, CPU and H100, at the head):** the full packages suite, every tier, serial; env
  builds for every shipped lock and group; R-306's provenance read and write cost at 10× Step 5's size, recorded.
- [ ] **Step 7 (P-1):** the fresh agent receives only `sl.describe()` output and a dataset path, composes a two-node
  pipeline as `graph@2.0` JSON, `sl.validate` returns no issue and `sl.plan(...).run()` runs it.
- [ ] **Step 7b (P-37):** every `consolidation.md` group whose members Phase 4 ported is closed with parity evidence
  per member; the open-group count is below Task 1b's; every remaining open group names a Phase 5 task or is
  `deferred (triage)`; a `not migrated` group is neither open nor closed (owner decision 33).
- [ ] **Step 8:** Task 1 again (P-39). Every evidence line names its reference mark; a provisional mark is a named
  open PR head (#649, #660). `T` and `2x/alpha-stack-ref` are retired (owner decision 33): no exit evidence names
  them. Every pydra follow-up below is merged into the pinned integration branch or
  carried by a register row naming its owner. The evidence records the pinned pydra commit and the release form
  (owner decisions 27-29): the vendored copy `senselab_core/vendor/pydra/`, whose `SOURCE.json` the evidence quotes.
- [ ] **Step 9:** evidence in `reviews/phase4-exit-evidence.md` on `2x/phase-4-spec`, one line per step `<sha> <job
  id> <summary> <reference mark>`.

### Task 32: Phase 4 docs and spec pass

**Model:** sonnet implements; opus reviews. **Tier:** contract (docs build). **Depends on:** Task 31.

- [ ] **Step 1 (pages):** reference pages for pipelines, `graph@2.0`, datasets and dataset profiles, `sl.signal`,
  generated from the code; example pages on public data (explore_conversation on LibriSpeech, the accelerometry
  spectrum); the status page gains pipeline, dataset-profile and signal rows; README states what 2.x now
  delivers; a docs line on seeding `numpy-sinc` equivalence evidence with `verify` (R-270, N-8).
- [ ] **Step 2 (spec):** design §4.5, §4.6, §4.11, §4.15, §6.2 (Phase 4 done), §6.4; ADR-001, 002, 005, 006, 010
  amendments dated; `testing.md` (usecase tier populated); `execution.md` (batched calls, workers per device).
- **Step 3 (deferred with triage, owner decision 33):** the dated review of the triage decision layer against
  `roadmap.md` (ADR-009, P-36), `reviews/phase4-flywheel-review.md`, moves to the triage rebuild.

### Task 33: Phase 4 exit adversarial round (P-35)

**Model:** opus lead, effort high, with up to 5 sonnet subagents; claims verified by haiku (P-40). **Tier:**
read-only. **Depends on:** Task 32.

- [ ] **Step 1:** brief the lead with the Phase 4 surfaces: `Absent` and the reuse rule, `graph@2.0` and `validate`,
  the builder, element identity and the registered hashes, the compiler (nesting, element splits, groups, routes,
  loops, absence), resume of routed and looped runs, the reuse walker, the loader, dataset profiles and unfitted values,
  the coupling check, the adapters and the two fixture profiles, the series reader, `sl.signal`, every ported backend
  (the child-speech models included) and pipeline, the env grouping, every C-n merge, batch invariance. Not the
  deferred or not-migrated surfaces (§ Deferred). Goal: inputs, races and misuse that break ADR-001, 002,
  005, 006, 009, 010 or the Phase 4 exit; plus the P-37 duplicate pass over `packages/` (two tasks that differ only by
  configuration is a finding) and a check that no merged task's default differs from a member's without its row saying
  so.
- [ ] **Step 2:** findings become register rows from the next free id, lens `EXT4`; saved under
  `reviews/phase4-exit-adversarial/`; commit on `2x/phase-4-spec`.

### Task 34: Phase 4 exit fix round

**Model:** per finding from the roster; each fix reviewed by a different model. **Depends on:** Task 33.

- [ ] **Step 1:** fix blocking and important findings by an architectural change (P-35); nits to the exit register.
  A finding on a deferred or not-migrated surface goes to the register, not to a Phase 4 fix.
- [ ] **Step 2:** CI green; rerun the affected Task 31 steps at the new head.
- [ ] **Step 3:** `STATE.md`: Phase 4 done, head SHA, evidence by SHA; merge `2x/phase-4` into `2.x`.

## Deferred and not migrated (owner decision 33, 2026-12-12)

No task above depends on a task in this section. The tasks below keep their text as planned before 2026-12-12, so
their parity marks still name `T`, which is retired; when one returns it is re-planned from its new source.

### Not migrated: audio_analysis (Tasks 21, 22a, 22b, 23)

audio_analysis is the older workflow and is not migrated to 2.x. Tasks 21 (the L1 votes), 22a (the fold), 22b (the
analysis pipeline) and 23 (the adaptive loop) are removed; their groups C-28..C-30, C-32..C-37 and C-47 are `not
migrated` in `consolidation.md`, and the module table is in `migration-ledger.md`. Its general computations are not
lost: they are the Phase 5 additions below (`audio.loudness`, `audio.normalize_loudness`, `audio.noise_floor`,
`audio.speaker_change`, `text.phonemize`, the AudioSet source categories of `labels.ontology`,
`audio.enhancement_leakage`); every other computation in it duplicates a 2.x task or is the workflow's glue.

### Deferred: triage (rebuilt off the updated triage stack)

Triage will be rebuilt later off the triage stack being updated to separate dataset config, not ported from `T`.
Groups with triage members deferred here: C-3, C-5, C-8, C-9, C-10, C-14, C-16, C-17, C-18, C-21, C-25, C-48 (the
members are listed in `consolidation.md`); the peak profiles `speech_syllable`, `cough_onset` and `breath` (Task 12b);
`audio.enhance`'s `residual` port (Task 17); `TaskProtocol`, the `protocol` view, `lexicons`, `cohort` and the
`out-of-protocol` cause (Task 8).

#### Task 24 Step 1: the `b2ai-voice` profile

Deferred with triage. Steps 2-3 (the `synthetic-cohort` fixture) moved to Task 9.

- [ ] **Step 1 (cross-repo deliverable):** a b2aiprep PR, authorised by the owner, adds the `b2ai-voice` profile
  (`dataset-profile@1.0`): entities, sidecar mapping (per-recording stimulus text and speech type), views, the task
  protocol from the 1.x profile's task list at `T` (48 entries), lexicons, cohort conditions and every fitted value with
  the run it came from. senselab ships none of it; its tests use `tests/fixtures/profiles/adult-speech-fixture/`
  (neutral names).

#### Task 25a: Triage signal-level measures: admit checks and background

Deferred with triage (owner decision 33).

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract. **Implements:** triage rows `nodes/admit.py`,
`nodes/background.py`. **Depends on:** Tasks 12b, 20b, 24.

**Files:** `audio/tasks/triage/` profiles only: admit checks are `signal.qc` profiles (`signal/data/qc.yaml` entries
for decode, all-zero, constant and changing-bytes); background wiring is `audio.background_floor` with values from the
profile's `fitted` section (#628's split of method and numbers).

- [ ] **Step 1–3:** parity against the 1.x modules at `T` on the fixture profile; synthetic profile: every check runs
  or is `Absent(content, unfitted)`; review, commit, CI green, ledger rows.

#### Task 25b: Triage signal-level measures: airway

Deferred with triage (owner decision 33).

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract. **Implements:** triage rows `breath_pattern.py`,
`cough_pattern.py`, `nodes/airway_task.py` (measurement part). **Depends on:** Task 25a.

**Interfaces:** cough onsets are `signal.detect_peaks` (`cough_onset` profile) over `signal.envelope` of
`signal.filter` (band from the profile); breath bursts are `audio.breath_bursts` (`Audio` → `Intervals`: coherent
broadband rises split by voicing, with flatness tests; not a peak profile, Task 1b adjudication); the breath train is
`signal.spans` over the bursts.

- [ ] **Step 1–3:** parity at `T` on the fixture profile; `test_unfitted_cough_rise_is_absent_on_synthetic`; review,
  commit, CI green, ledger rows.

#### Task 26a: Triage protocol measures: extent, events, content

Deferred with triage (owner decision 33).

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract. **Implements:** triage rows `task_extent.py`,
`task_events.py`, `task_content.py`. **Depends on:** Tasks 20a, 25b.

**Interfaces:** `audio.task_extent(transcript: Transcript, events: Intervals, protocol: TaskProtocol) -> Intervals`;
`audio.task_events(audio: Audio, floor: Intervals, protocol: TaskProtocol) -> Intervals`;
`audio.task_content(transcript: Transcript, events: Intervals, protocol: TaskProtocol) -> Intervals`. `protocol` is the
record's bound view (Task 8).

- [ ] **Step 1–3:** parity at `T` on the fixture profile; synthetic: runs or `out-of-protocol`; contract tests;
  review, commit, CI green, ledger rows.

#### Task 26b: Triage transcript measures

Deferred with triage (owner decision 33).

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract. **Implements:** triage rows `stimulus.py`,
`task_lexicon.py`, `task_speech.py`, `residue.py`, `finding_placement.py`, `task_audio.py`. **Depends on:** Task 26a.

**Interfaces:** `audio.stimulus_alignment(transcript, protocol) -> Intervals`; `text.task_lexicon(protocol) ->
TextSpans`; `audio.task_speech(transcript, extent, protocol) -> Intervals`; `text.residue(transcript, protocol) ->
TextSpans`; `audio.finding_placement(findings: Intervals, transcript) -> Intervals`; `task_audio` is `signal.crop` over
the extent (no task).

- [ ] **Step 1–3:** parity at `T` per task; synthetic runs or is typed-absent; contract tests; review, commit, CI
  green, ledger rows.

#### Task 27a: Triage voice measures: speaker share and phonation

Deferred with triage (owner decision 33).

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract. **Implements:** triage rows `speaker_share.py`,
`voice_phonation.py` (over `audio.voice_features`, C-5). **Depends on:** Tasks 13, 17, 26b.

**Interfaces:** `audio.speaker_share(turns: Intervals, extent: Intervals) -> Intervals`; phonation attempt is
`audio.voice_features(features=("f0", "hnr", "cpp"), output="track")` over the input and `audio.enhance`'s `enhanced` and `residual` ports,
then `signal.activity` for phonation continuity (disordered phonation is measured, not flagged).

- [ ] **Step 1–3:** parity at `T`; synthetic runs or is typed-absent; review, commit, CI green, ledger rows.

#### Task 27b: Triage syllable-train measures

Deferred with triage (owner decision 33).

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract. **Implements:** triage rows `nodes/ddk.py`,
`ddk_task.py` (measurement part). **Depends on:** Task 27a.

**Interfaces:** syllable events are `signal.detect_peaks(profile="speech_syllable")` over `signal.envelope`; rate and
regularity are `audio.event_rhythm(events: Events, extent: Intervals) -> Intervals` (inter-event interval statistics).

- [ ] **Step 1–3:** parity at `T`; synthetic runs or is typed-absent; review, commit, CI green, ledger rows.

#### Task 27c: Triage classifier measures

Deferred with triage (owner decision 33).

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract, env (ORCD). **Implements:** triage rows
`nodes/taxonomy.py`, `background_speech.py`. **Depends on:** Tasks 16, 17, 27b.

**Interfaces:** taxonomy is `labels.ontology` over `audio.classify` scores, consolidated by `labels.consolidate(scores:
list[Intervals]) -> Intervals` (`collect` from the classifier nodes); background speech is `audio.classify(yamnet)` on
`audio.enhance`'s `residual` port, then `labels.membership`.

- [ ] **Step 1–3:** parity at `T`; review, commit, CI green, ledger rows.

#### Task 27d: Triage quality measures and SQUIM

Deferred with triage (owner decision 33).

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract, env (ORCD H100). **Implements:** triage rows
`quality_join.py`, `task_squim.py`, `nodes/quality.py` (measurement part). **Depends on:** Task 27c.

**Interfaces:** `audio.quality_join(floor: Intervals, extent: Intervals) -> Intervals`; `audio.speech_quality` (`Audio` +
`Intervals` → `Intervals` with STOI, PESQ, SI-SDR estimates per window; C-25), backend `squim` (torchaudio, env group per
Task 12c).

- [ ] **Step 1–3:** parity at `T`; `test_batch_invariant_squim`; contract tests; review, commit, CI green, ledger rows.

#### Task 28: The voice measurement pipeline (the exit pipeline)

Deferred with triage (owner decision 33).

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract, usecase (ORCD). **Implements:** design §6.2
Phase 4 exit, P-12. **Depends on:** Tasks 6b, 27d.

**Files:** `labels/protocol.py` (`labels.protocol_kind(protocol: TaskProtocol) -> bool`, Params `kind: str`, one
parameterised predicate task); `pipelines/voice_measurements.py`: `build(config) -> Pipeline`, the triage measurement
chain (admit QC → background → diarize, ASR ×n → word consensus → extent and events → voice, airway and syllable
measures → quality → PII), with one ordered-case route on protocol kind (one case per kind the run config lists),
nothing dataset-specific in code.

- [ ] **Step 1–3:** Task 8's check on this module; fake-stack end-to-end on both fixture profiles (logic); review,
  commit, CI green; ledger: triage `pipeline` rows the chain covers.

### Deferred: Tasks 20a and 20b

Their general members are Phase 5 tasks (C-8's `fuse_word_streams` as `audio.word_consensus`; C-9's per-band floor as
`audio.noise_floor`); their triage members are deferred with triage and their audio_analysis members are not migrated.

#### Task 20a: Merge C-8: `audio.word_consensus`

Deferred (owner decision 33).

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract. **Implements:** merge C-8. **Depends on:** Task
1b.

**Interfaces:** `audio.word_consensus` (`hypotheses: list[Transcript]`, fed by `collect` edges from each recognizer node,
→ `Transcript` with per-word agreement and member
confidence); Params `grouping: Literal["sequence", "time"]`, `similarity: Literal["phonemic", "orthographic"]`,
`timing: Literal["consensus", "arbitrate"]`, `calibrator: str | None` (a fitted artifact by identity).

- [ ] **Step 1–3:** `test_member_<name>_parity` per member (1.x `fuse_word_streams`, audio_analysis word fusion at the
  Task 1 mark; triage `consensus`, `word_arbitration` at `T`) on recorded fixture hypotheses;
  `test_defaults_declared_per_member`; contract tests; review, commit, CI green; C-8 closed.

#### Task 20b: Merge C-9: `audio.background_floor`

Deferred (owner decision 33).

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract. **Implements:** merge C-9. **Depends on:** Task
12a.

**Interfaces:** `audio.background_floor` (`Audio` + optional speech `Intervals` → `Intervals` with floor level, hum
frequency and power, impulse events); Params `scope: Literal["recording", "residual"]`, `exclude: Literal["none", "speech"]`; bounds in `data/` with
derivations. The session scope is `audio.session_floor` (`list[Intervals]` of per-recording floors → `Intervals`,
run `over=` the session key; C-48), since a replacement never calls another task.

- [ ] **Step 1–3:** `test_member_<name>_parity` per member (1.x `global_floor_dbfs`; audio_analysis `noise_floor`,
  `floors`; triage `background_model`, `session_background` at `T`);
  `test_background_floor_on_planted_hum_and_noise`; `test_defaults_declared_per_member`; contract tests; review, commit,
  CI green; C-9 closed.

### Deferred (owner, 2026-12-12): video, revisit later

Tasks 29b, 29c and 29d-29h, the `Video` kernel type, `multimodal.*`, the `ffmpeg` and PyAV envs and the cross-modal
`speech_pii` pipeline (with R-268) leave Phase 4. The open 1.x PRs #625, #636 and #646 stay unported. Open questions
for the owner, kept for the revisit:

1. Answered by Task 11c: `intervals@3` has value columns, so a score column exists. It was needed for `metrics.interval_detection(measure="map")` and a window-vote
   score in `signal.merge_windows` (ruling P4-17).
2. The default `video.embeddings` model: the V-JEPA 2 models of #646.
3. The Qwen3-Omni license record for `video.localize_events`.
4. The GPL-2.0-or-later `ffmpeg` build with libx264 that `video.standardize` needs.
5. Model input targets (`input:` catalogue section): only entries read from a processor config at the pinned commit
   are carried; the rest of #625's input specs are unverified.
6. #636's metrics left for later (per-label presence, repeat-count error, variant confusion, the shuffled floors).
7. Scope of the other video work: #591, #593, pose estimation and target speaker extraction.

#### Task 29b: `Video` and `multimodal.demux`

Deferred (owner, 2026-12-12): revisit later.

**Model:** sonnet implements; opus reviews (ADR-005). **Tier:** logic, contract, env (ORCD). **Implements:** design
§4.11 (bridges in `sl.multimodal`), owner decision 5. **Depends on:** Task 12c.

**Files:** `kernel/media.py` (`Video(Recording)`: a stamped container with stream metadata; frames not decoded);
`multimodal/demux.py` (`multimodal.demux`: `Video` → `Audio` on the video's clock, backend `pyav`, env group per Task
12c).

- [ ] **Step 1–3:** `test_demux_audio_shares_video_clock`, `test_video_stamp_detects_rewrite`, contract tests;
  `test_batch_invariant_pyav`; review, commit, CI green; spec ADR-005 amendment.

#### Task 29d: Merge C-49: `video.standardize`

Deferred (owner, 2026-12-12): revisit later.

**Model:** sonnet implements; opus reviews (ADR-005, ADR-009). **Tier:** logic, contract, env (ORCD CPU and typed
L40S). **Implements:** merge C-49; alpha PR #625's behaviour. **Depends on:** Tasks 0b, 12c, 29b.

**Files:** `video/tasks/standardize/{api,ffmpeg_backend}.py`, written from the 1.x
`video/tasks/standardize_encoding/` at #625's head `4e2a8237` (not moved); `video/data/standardize.yaml` (the
`archival` and `transient` profiles: preset, CRF, GOP rule, audio bitrate, thread count, check tolerances, each with
its derivation in `config-derivations.md`); the `ffmpeg` env lock and license record; tests under
`packages/senselab/tests/video/`.

**Interfaces:**
- `video.standardize` (`Video` → `Video`, `like=` its input), `@task(name="video.standardize", version="1",
  kind="transform")`. Params `profile: Literal["archival", "transient"]`, `resolution: int | tuple[int, int] | None`,
  `resolution_mode: Literal["fit", "pad", "crop", "stretch"]`, `resolution_multiple: int | None`, `fps: float | None`,
  `audio_rate: int | None`, `audio_channels: int | None`; `None` keeps the source. The output is H.264 High, `yuv420p`,
  AAC, `+faststart`, metadata stripped, native timestamps kept, no B-frames, a keyframe every `round(fps)` frames,
  rotation applied, odd sizes cropped to even, first video and first audio stream only.
- This is the first task whose output is an encoded file. The store keeps it as a content-addressed blob and the
  output `Video` is stamped over it (spec: ADR-005 and ADR-009 amendments). A conforming source is remuxed (video
  copy, audio-only re-encode when only audio differs); the mode is recorded in provenance.
- Backends `libx264` (CPU, the reference; byte-reproducible for one ffmpeg build and thread count) and `nvenc` (GPU,
  `devices=("cuda",)`; its `-cq` is not x264's CRF, so it serves `transient` only and refuses `archival` at plan time
  through `supports`). Both run in the isolated `ffmpeg` env (a pixi env per design §4.4, ffmpeg and ffprobe built
  with libx264; its license record is GPL-2.0-or-later). The 1.x `backend="auto"` is the execution profile's choice
  (P-8), not a parameter.
- The post-encode check (frame count, timestamps within one frame of the source, GOP pattern, no B-frames,
  geometry, audio within tolerance) runs inside the task; a failing check is a `ContentFault` and leaves no output.
  The 1.x error codes map to `ContentFault` and `Absent` causes (`no-video`, `no-frames`, `unreadable`).
- Model input targets (1.x `ModelInputSpec`) become an optional `input:` section of a model's catalogue entry
  (resolution, mode, multiple, fps, audio rate and channels, each with its source), read at plan time by a
  pipeline that standardizes for a model. Only entries read from a processor config at the pinned commit are carried.
- 1.x only: `cache_dir` and its key (the store does this), the `max_seconds` window (a `signal.crop` upstream, Task
  29e), the benchmark script (its rows become `benchmarks/manifests/video_standardize.yaml`).

- [ ] **Step 1: Failing tests:** `test_keyframes_every_round_fps_frames` (CFR 25, 30, 60, 29.97, 23.976),
  `test_no_b_frames`, `test_vfr_timestamps_preserved`, `test_audio_copied_or_reencoded`, `test_rotation_applied`,
  `test_odd_size_cropped_to_even`, `test_metadata_stripped`, `test_conforming_source_is_remuxed`,
  `test_resolution_modes`, `test_fps_resampling_sets_gop`, `test_failed_check_leaves_no_output`,
  `test_nvenc_refuses_archival_at_plan_time`, `test_output_video_stamped_over_store_blob`,
  `test_catalogue_input_targets_from_processor_config`, `test_member_standardize_video_encoding_parity` (1.x at #625's
  head, synthetic clips), `test_defaults_declared_per_member`, `test_batch_invariant_libx264`, contract tests.
- [ ] **Step 2–3:** implement; run `packages/senselab/tests/video`; review, compact, commit; push; CI green.
- [ ] **Step 4 (ORCD, two CPU partitions of different CPU models and a typed L40S; H100 and A100 have no NVENC):**
  `libx264` output bytes equal across the two CPU models at one env lock, and `nvenc` passes the check. Must show
  equal digests for every synthetic clip; spec: ADR-005 and ADR-009 amendments, `consolidation.md` C-49 row, ledger
  row (provisional mark #625's head; Task 1 reconciles on merge). C-49 closed.

#### Task 29e: `signal.windows` and `signal.crop` over a `Video`

Back in scope (owner, 2026-12-14); design in the ADR-005 amendment of 2026-12-20 (Task 29e).

**Model:** sonnet implements; opus reviews (ADR-002, ADR-005). **Tier:** logic, contract, env. **Implements:** C-14
and C-21 extended to `FrameSequence`, so a video is cut into clips by the same two tasks as a series (P-26, P-37).
**Depends on:** Tasks 11a, 11c, 29b.

**Files:** `signal/tasks/{windows,crop}.py` (a `FrameSequence` input path), `multimodal/frames.py` (the pyav frame
reader used inside workers), tests under `packages/senselab/tests/signal/`.

**Interfaces:**
- `signal.windows` accepts a `Video` and returns `Intervals` on the video's clock with `time_step_ns` its frame
  duration (VFR: the median frame step); `align="frames"` puts window edges on frame times.
- `signal.crop` accepts a `Video` and returns `list[Video]` (`like=` its input), one per interval: frames are not
  decoded in the kernel. Each element's identity is its frames (P4-14): the digest of its decoded frames, computed in
  the pyav worker on the `content_identity` grid, so a clip cropped from two containers with the same frames shares
  one job. Its anchor is the parent clock and the span's start.
- One frame-sampling rule, `frames.sample(times, fps)` (nearest earlier frame), used by every video backend (Tasks
  29f, 29h); the 1.x `_resample_indices` of #646 is its parity reference.

- [ ] **Step 1: Failing tests:** `test_video_windows_on_frame_times`, `test_video_windows_state_frame_step`,
  `test_video_crop_keeps_class`, `test_video_crop_identity_is_its_frames`,
  `test_equal_frames_from_two_containers_share_one_job`, `test_crop_then_place_round_trips_video_times`,
  `test_frame_sampling_nearest_earlier`, `test_batch_invariant_pyav_crop`, contract tests.
- [ ] **Step 2–3:** implement; run the touched files; record the cost of the frame digest per minute of 720p30 video
  in `config-derivations.md`; review, compact, commit; push; CI green.

#### Task 29f: Merge C-50: `video.embeddings`

Deferred (owner, 2026-12-12): revisit later.

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract, env (ORCD H100). **Implements:** merge C-50;
alpha PR #646's behaviour. **Depends on:** Tasks 0b, 12c, 14, 29e.

**Files:** `video/tasks/embeddings/{transformers,transformers_backend}.py`, written from the 1.x
`video/tasks/ssl_embeddings/` at #646's head `5807154f` (not moved); catalogue entries for the V-JEPA 2 models,
pinned by commit with their license records; tests under `packages/senselab/tests/video/`, with #646's vendored
V-JEPA 2 ViT-g processor config.

**Interfaces:**
- `video.embeddings` (`Video` → `Embedding`, one vector per item; `space` the resolved model identity), Params
  `fps: float`, `frames_per_clip: int`, `layers="output"`, `pool: Literal["mean"]`. `fps` and `frames_per_clip`
  default from the model's catalogue `input:` section (Task 29d), so a model's clip geometry is data. An item shorter
  than one clip is `Absent(content, too_short)`.
- Per-clip embeddings of a long video are a composition, as for audio (C-1): `signal.windows` → `signal.crop` →
  `map(video.embeddings)` (Task 29e). The 1.x `(n_clips, hidden)` tensor and its trailing-clip drop are that
  composition with the window grid dropping a partial window.
- Backend `transformers` (`AutoModel` and `AutoVideoProcessor` at the resolved commit; frames decoded in the worker by
  Task 29e's reader), `devices=("cuda", "cpu")`, env group per Task 12c, `supports={"layers": ("output",), "pool":
  ("mean",)}`. The 40-hex check of 1.x is the core's `ResolvedModel` (§4.3), not a task check.
- 1.x only: `VideoSSLEmbeddings` and its provenance dict (the core records both).

- [ ] **Step 1: Failing tests:** `test_one_vector_per_clip`, `test_space_is_resolved_model_identity`,
  `test_short_item_is_absent_too_short`, `test_clip_geometry_from_catalogue`,
  `test_preprocess_from_vjepa2_processor_config` (vendored config, tiny random model, no download),
  `test_windows_crop_map_equals_1x_clip_loop` (tiny model), `test_member_extract_ssl_embeddings_from_video_parity` (1.x
  at #646's head; ORCD, cpu and H100), `test_defaults_declared_per_member`, `test_batch_invariant_transformers_video`,
  contract tests.
- [ ] **Step 2–3:** implement; run `packages/senselab/tests/video`; review, compact, commit; push; CI green.
- [ ] **Step 4 (ORCD, typed H100 and a CPU partition):** parity and the env test on the pinned default model over a
  public CC-licensed clip (docs.md fixture policy); peak GPU memory recorded. Must show parity within the packaged
  `embedding` tolerance; spec: `consolidation.md` C-50 row, ledger row (provisional mark #646's head). C-50 closed.

#### Task 29g: Merge C-51, C-52: `metrics.interval_detection` and `metrics.event_detection`

Deferred (owner, 2026-12-12): revisit later.

**Model:** sonnet implements; opus reviews. **Tier:** logic, contract. **Implements:** merges C-51 and C-52; alpha PR
#636's metrics half. **Depends on:** Tasks 1b, 4b-4.

**Files:** `metrics/tasks/{interval_detection,event_detection}.py`, written from #636's `metrics.py` (not moved);
`metrics/data/detection.yaml` (the tIoU thresholds 0.3..0.7, the ActivityNet and OpenTAD convention, with its
derivation); tests under `packages/senselab/tests/metrics/`.

**Interfaces:**
- `metrics.interval_detection` (`reference: Intervals`, `hypothesis: Intervals` → `Metric`), Params `measure:
  Literal["precision", "recall", "f1", "ap"]`, `tiou: float | None` (`None` with `ap` averages the packaged
  thresholds), `label: str | None` (`None` pools labels). Inputs agree on `clock_id`. `ap` is the average precision
  of one recording and ranks by the `score` value column of `hypothesis`; a hypothesis without one is a run-time
  `ContentFault` (a graph's ports carry no value-column knowledge; ruling P4-17). Dataset-level mAP (`map_tal`,
  `binary_map`) is a Phase 5 task over gathered recordings (owner, 2026-12-22).
- `metrics.event_detection` (`reference: Events`, `hypothesis: Events` → `Metric`), Params `measure:
  Literal["precision", "recall", "f1"]`, `tolerance_frames: int` (within that many of the reference's
  `time_step_ns`, as `comparison.yaml`'s frames rule), `label: str | None`.
- Pooled over a dataset through `Metric`'s numerator and denominator, as the other metrics. Expected distinct from
  `metrics.span_f1` (text offsets, exact match), recorded in `consolidation.md`.
- Phase 5 (C-51 stays open for them): per-label presence with balanced accuracy and MCC, repeat-count error, variant
  confusion; the shuffled and whole-recording floors are compositions over these metrics. 1.x only: `rasterize`.

- [ ] **Step 1: Failing tests:** known-answer tests (one match at tIoU 0.5, a point event inside and outside the
  tolerance), `test_tolerance_is_in_frames_of_the_reference_step`, `test_pooled_over_items_by_parts`,
  `test_map_refused_without_a_score`, `test_member_<name>_parity` for `seg_prf`, `event_prf`, `tiou` (1.x at #636's
  head), `test_defaults_declared_per_member`, contract tests.
- [ ] **Step 2–3:** implement; run `packages/senselab/tests/metrics`; review, compact, commit; push; CI green;
  `consolidation.md` C-51, C-52 rows.

#### Task 29h: Merge C-53, C-54: `video.localize_events`, `signal.merge_windows`, the `localize_events` pipeline

Deferred (owner, 2026-12-12): revisit later.

**Model:** opus implements; opus reviews (prompt and reply validation are identity-relevant). **Tier:** logic,
contract, env, usecase (ORCD typed H200). **Implements:** merges C-53 and C-54; alpha PR #636's localization half.
**Depends on:** Tasks 4b-4, 5, 12a, 29d, 29e, 29g.

**Files:** `video/tasks/localize_events/{api,vllm_omni_backend,reply}.py` and `signal/tasks/merge_windows.py`, written
from the 1.x `video/tasks/event_localization/` at #636's head `7dbff3ae` (not moved);
`video/data/localize_events.yaml` (prompt template, default window length and hop, `gap_s`, each with its derivation;
#636's `specs/20261105-video-event-localization/design.md` measurements move to `config-derivations.md`);
`data/server_settings/localize_events_vllm_omni.yaml`; `pipelines/localize_events.py`; the catalogue entry for
Qwen3-Omni, pinned by commit with its license record.

**Interfaces:**
- `video.localize_events` (`Video` → outputs `segments: Intervals` and `points: Events`, times relative to the item's
  start, P4-14). Params `instruction: str`, `labels: Mapping[str, str]` (label to definition, in prompt order; the
  closed set), `point_labels: tuple[str, ...]`, `strict: bool`. The prompt is built from the packaged template, so
  template and labels enter the key; the reply is constrained by the label set as a JSON-schema enum, then
  validated (labels outside the set, bad or reversed times, clamping, a reply cut off mid-list). Validation counts
  (`bad_label`, `folded`, `salvaged`, `clamped`, …) go to the result's provenance.
- **Time step.** Both outputs carry `time_step_ns` (`intervals@2`, `events@2`): the coarser of the model's temporal
  grid at the sampled fps (Qwen3-Omni: temporal patch over fps, from the pinned `config.json`) and the reply's
  resolution (the template asks for 0.1 s). `comparison.yaml`'s `{close: frames}` then compares localized times
  within frames of that step, so two hardware runs one grid step apart match for comparison (Task 4b-4).
- A window the server refuses as too long is halved inside the element, down to the profile's minimum, and the
  halves' replies are rebased onto the element's clock; a window still refused is `Absent(content, too_long)`.
- Backend `vllm-omni` (`Env.server("vllm-omni-server")`, `devices=("cuda",)`, greedy decoding, each item alone, so
  `batch_invariant=True`), on the stack design §4.4 already names.
- `signal.merge_windows` (`list[Intervals]` on window clocks + `windows: Intervals` → `Intervals` on the parent clock),
  Params `gap_s`, `min_duration_s`: each element rebased by its window's start with `signal.place`'s rebase (one
  implementation), then same-label spans within `gap_s` chained with C-16's span algebra. The output's `time_step_ns`
  is its inputs' (mixed steps are refused).
- `pipelines/localize_events.py`: `video.standardize(profile="transient")` (keyframes every second, so windows cut on
  keyframes) → `signal.windows` (length and hop from the run config) → `signal.crop` → `map(video.localize_events)` →
  `signal.merge_windows`; point events are placed with `signal.place`.
- 1.x only: the caller-supplied `ask(window)` loop (the pipeline replaces it), the window-vote score (ruling P4-17:
  the merge emits no score), `WindowReply` and `LocalizationResult`.

- [ ] **Step 1: Failing tests:** `test_reply_labels_outside_set_dropped_and_counted`,
  `test_reversed_and_out_of_window_times_clamped_or_dropped`, `test_truncated_reply_salvaged`,
  `test_strict_accepts_exact_labels_only`, `test_schema_enum_is_the_label_set`, `test_prompt_template_enters_the_key`,
  `test_localized_times_state_the_models_temporal_grid_step`, `test_refused_window_halved_then_absent`,
  `test_merge_windows_chains_within_gap`, `test_merge_windows_refuses_mixed_steps`,
  `test_merged_times_on_parent_clock`, `test_localized_events_within_a_frame_match_under_close`,
  `test_member_<name>_parity` for `plan_windows`, `split_window`, `shift_segments`, `parse_reply`, `merge_windows`
  (1.x at #636's head, synthetic replies), `test_defaults_declared_per_member`, `test_batch_invariant_vllm_omni`
  (stub), contract tests.
- [ ] **Step 2–3:** implement; run `packages/senselab/tests/video` and `packages/senselab/tests/signal`; review,
  compact, commit; push; CI green.
- [ ] **Step 4 (ORCD, typed H200; usecase):** the pipeline on the synthetic clips of #636's design (24 clips, five
  known events each) and on one public CC-licensed clip, scored with Task 29g's metrics; peak GPU memory of the
  server recorded. Must show the matched counts at tIoU 0.5 per condition beside #636's table; a visual-event
  condition below its 1.x count is reported to the owner; spec: `consolidation.md` C-53, C-54 rows, ledger row
  (provisional mark #636's head). C-53, C-54 closed.

Amended 2026-12-22 (as built, PR #740): the formats are `intervals@3` and `events@2`; the task takes the clip and its
audio (`Audio`, an `Absent` accepted) as two inputs; `fps` is an exact rate (Task 29f); the backend is `vllm` in the
isolated `vllm-video` env (R-392); the validation counts are a `validation` note in provenance (ADR-010 amendment);
`pipelines/localize_events.py` maps the task over the clips beside the recording's whole demuxed audio, which the
task cuts to each clip's span (no audio crop node; R-391 stays as the general zip gap); the env license records are one
file per env, `data/env_licenses/<env>.yaml` (fixture budget, without the exempt directory).

#### Task 29c: The cross-modal pipeline `speech_pii`; R-268

Deferred (owner, 2026-12-12): revisit later.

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
  - [x] `speech_pii` built and its logic and contract tests pass (PR 741): `test_speech_pii_has_no_conversion_nodes`, ten mutants killed; a `Transcript` is a `Text` (R-395); R-383's exposure recorded (R-396).
  - [x] ORCD peak GPU memory of `text.pii_spans`, transformers backend, H100 (job 34209075): 73 079 MiB used of 81 559 MiB, over 40 GiB; ruling: route to vllm. The backends declare it: vllm first in the declared order, each with its device memory (`device_memory_bytes`, `DeviceTooSmall`), and the vllm server takes the share of the card it starts on that its bytes are (R-268).
  - [x] Fix round 2 (re-review of 2026-12-23): an untimed segment spans all the audio it was placed in (R-383 reopened and closed again); the declared vllm need includes the memory held outside vLLM's budget (job 34298976); an unreadable card is a typed error and the first card is the one checked; no share of a card is a setting.
  - [x] Fix round 1 (review of 2026-12-23): `audio.align` keeps a segment's span, the word-level ASR segments span the audio (R-383 closed for the in-tree producers, R-396); the memory is bytes, not a share of one card; the usecase evidence records the words left without a span.
  - [ ] ORCD memory step on vllm and the usecase on the Wikitongues CC BY clip on vllm at the pushed commit (jobs and results in the report); review; CI; R-268 closed.

### Phase 5 additions (owner decision 33)

General tasks taken out of the deferred and not-migrated work, added to Phase 5's remaining tasks:

| Task | Input → output | From |
|---|---|---|
| `audio.word_consensus` | `list[Transcript]` (`collect`) → `Transcript` with per-word agreement | 1.x `fuse_word_streams` (C-8) |
| `audio.loudness` | `Audio` → `Intervals` of short-term LUFS, with integrated LUFS, loudness range and true peak | audio_analysis `lufs_track`, `level.py` (C-27) |
| `audio.speech_quality`, backend `squim` | `Audio` (+ `Intervals`) → `Intervals` of STOI, PESQ, SI-SDR estimates | 1.x `torchaudio_squim.py` (C-25) |
| `audio.normalize_loudness` | `Audio` → `Audio` at `target_lufs` under a true-peak ceiling | audio_analysis `level.py` gain functions |
| `audio.noise_floor` | `Audio` (+ exclusion `Intervals`) → `Intervals` of per-band floor dB and stationary tonal sources | audio_analysis `noise_floor.py` (C-9) |
| `audio.speaker_change` | windowed `Embedding`s → `Intervals` of adjacent-window distance; change points by `signal.detect_peaks` | audio_analysis `identity_repair.py`, `joint.py` (C-31) |
| `text.phonemize` | `Transcript` → `Transcript` of phones per word (backend `g2p_en`) | audio_analysis `harvesters.py` |
| `labels.ontology`, AudioSet source categories | `Intervals` of `audio.classify` scores → `Intervals` of mass per category | audio_analysis `sound_sources.py` (C-18) |
| `audio.enhancement_leakage` | `Audio` + enhanced `Audio` → `Intervals` of suppression depth and leakage margin dB | audio_analysis `foreground.py` |
| a proper BIDS adapter | a BIDS tree → `Dataset`, validated and read with the BIDS schema tools | owner decision 34 (Task 9 reads a BIDS-like layout) |

---

## Loop requirements (owner decision 12)

Loops are pydra's `workflow.loop`. senselab requires of them, each pinned by a Task 6c test:

| Id | Requirement | Who provides it |
|---|---|---|
| L1 | a loop stops when the body's `until` output is true or `Absent` | pydra |
| L2 | `max_rounds`, when given, stops it and sets `stopped` | pydra |
| L3 | a round whose carried inputs equal an earlier round's under the identity policy stops it (pydra's repeated-checksum stop, `stopped="cycle"`) | pydra, given content keys on every edge (Task 4b) and no round index in a round body's checksum (Task 6c). Not a pydra follow-up |
| L4 | rounds with different carried inputs have distinct checksums | pydra's checksum over a round body whose record holds content-keyed references and no round index (Task 6c) |
| L5 | a resume replays committed rounds from the store and runs only the rest | pydra's loop state over senselab's store |
| L6 | round `k`'s nodes have distinct ids in events and provenance, never in checksums | senselab (Task 6c, ADR-010 amendment) |
| L7 | `until` and route gates are read as `bool` or `Absent` in the coordinator | senselab: typed `bool` outputs filled from the stored result's `scalars` (Task 4c) |

senselab writes no convergence mechanics; a pipeline's convergence rule is a declared task whose `bool` output is the
body's `until` (its first planned user, Task 23, is not migrated; owner decision 33).

## pydra follow-ups

Each is a draft PR on a nipype/pydra stack, cut into an integration branch of the owner's fork from `$PYDRA_EXT` (r5 for
Task 4d-1's five; r7 for B-20, G-8, G-9 and G-10, Task 4d-1c; r8 for G-11 and G-12, Task 4d-1e; r11 for G-13..G-16, Task
4d-1f; r12 for the rows marked "in r12", Task 4d-1g), with tests on `debug` and `cf` and on Slurm where the area touches
it, reviewed against senselab's principles. senselab takes a cut only through `scripts/vendor_pydra.py` (Task 4d-1b);
the vendored copy is never edited.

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
| F11 | withdrawn: no checksum is supplied | — | — |
| F12, F13 | withdrawn by owner decision 17 (no serving across differing hashers; no confirm on the loop cycle stop) | — | — |

| Id | Item | Stack | File | What | senselab deletion that follows | Blocks |
|---|---|---|---|---|---|---|
| E-1 | new | E | `pydra/utils/digest.py`, `pydra/utils/identity.py`, `pydra/engine/context.py` | `register_digest(..., versioned=False)` (opt-in, decision 21): the type's distribution is left out of `task.values` | none; enables decision 18 | **4d-2** |
| E-2 | new | E | `pydra/utils/identity.py` (`walk_classification`, `task_record`) | a versioned task whose walk recorded no reference has empty package overrides in `walk` | none | nothing: unchanged record when the variable is unset, so no bump whenever it lands; in 4d-1's repin |
| E-3 | new | E | `pydra/compose/base/field.py`, `task.py` (`_checksum_inputs`) | `arg(keyed=False)`: carried, not in the record | `JobDoc` | **4d-2** |
| E-4 | new | E | `pydra/engine/resident.py` (`ProvidedBy`), `pydra/utils/identity.py:138-146` | `Annotated[T, ProvidedBy(name, keyed=False)]`: the field is left out of `task.provided`; opt-in, no existing record moves | none; a wire-protocol bump no longer rekeys | **4d-2** |
| D-1 | 14 | D | `pydra/engine/portable/store.py` | `PortableStore.verdict(job)`: first candidate and `Verdict`, `context.json` only, no `served`; `expected_hits` asks the reuse hook | `portable.admits` (`portable.py:436-443`) | 4d-10, Task 5; in r12 |
| F-15 | 15 | F | `pydra/workers/pool/pool.py` (`bind`) | `bind(report, on_event=None)`: `claimed`, `reclaimed`, `held`, `expired` per job | the `queued`-for-`started` mapping of 4d-9 | nothing; in r12 |
| F-16 | 16 | F | `pydra/workers/pool/pool.py` (`_listing_failed`, `PoolSettings`) | no progress on a successful listing breaks the class | `NoProgress`, `PoolSession.working`, `claim_leases` (`warm.py:314-329, 394-415`; `runner.py:609-615`) | nothing |
| F-17 | 17 | F | `pydra/workers/pool/pool.py` | public `coordinator_live(root)` | `warm.coordinator_live` (`warm.py:554-575`) | nothing |
| F-18 | 18 | F | `pydra/workers/pool/pool.py:1717-1734` | the classified fault on the errored `Result` | `FAULT_MARK`, `item_failure`, `ItemFailed`'s JSON message (`warm.py:55, 66-76, 542-551`) | nothing; in r12 |
| E-5 | new | E | `pydra/utils/identity.py:149-150` | a versioned task's `batched` callable is recorded as name and version, not `py@1` | none | Task 0b; in r12 |
| A-19 | 19 | A | `pydra/engine/store.py` | an in-memory `ResultStore` | `SenselabStore`, `_EpochLease` (`runner.py:142-224`) | nothing |
| B-20 | 20 | B area; the next PR of the chain on top of stack F (#1122-#1126), so #1127 or later | `pydra/engine/lease.py` (`DirectoryLease`, `DirectoryLease.at`, `_Heartbeat`), `pydra/utils/storagedir.py` | a descriptor-relative lease: `DirectoryLease.at(lockfile, settings, *, directory: StorageDir \| None = None, mode: int \| None = None)`; with `directory`, every operation is relative to it and follows no symlink; lease and token directories are made with `mode`; the path form is unchanged | `sc/runtime/locks.py`'s `Lease` and its errors (about 590 lines), `JobLease.check_bound` | **4d-11** (through the r6 cut, vendored by `scripts/vendor_pydra.py`) |
| F-21 | 21 | F | `pydra/workers/pool/pool.py:1736-1742` | a pool report carrying `Committed` without loading outputs | `served_ref`'s decode (`runner.py:973-997`) | **4d-7** (dropped if 4d-0's probe is green) |
| G-11 | new | G | `pydra/workers/pool/worker.py` (`Worker.in_process`), `pydra/engine/resident.py` | a process resident budget: the class grant less the worker's measured baselines | `process_cache`, `model_cache_budget_bytes` (4d-4) | 4d-4; landed in r8 (nipype #1133) |
| G-12 | new | G | `pydra/engine/resident.py` (`ResidentSet`) | `ResidentSet` measures the loaded state; evict after load | none | 4d-4; landed in r8 (nipype #1134) |
| G-13 | new | G | `pydra/workers/pool/classes.py` (`WorkerClass`), `pydra/workers/pool/substrate.py` (both substrates) | `WorkerClass.env: Mapping[str, str]`, applied by both substrates to the workers they start. Why: under the default CUDA allocator, overlapping loads (G-12's evict-after-load) leave segments the resident budget never charges (4d-4 ORCD diagnostic, 20-58 MiB per eviction on H100); `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` frees them | `warm.worker_classes` sets `expandable_segments:True` for host workers, a user's own `PYTORCH_CUDA_ALLOC_CONF` winning | nothing; landed in r11 (nipype #1135) |
| G-14 | new | G | `pydra/workers/pool/worker.py` (`check_hardware`), `pydra/workers/pool/samples.py` (`read_hardware`) | `check_hardware` fills a class's `mem` from the worker's own host memory (or its allocation's) when it is None, as it fills `gpu_mem`. Why: a Slurm class without `mem` reaches the worker unbounded, so its resident set never evicts host state (4d-4 review I-3) | `warm.worker_classes`' `ClassMemoryUnstated` refusal of a non-local class without `mem_bytes` is lifted | nothing; landed in r11 (nipype #1136) |
| G-15 | new | G | `pydra/workers/pool/worker.py` (`check_hardware`) | `check_hardware` clamps a declared `gpu_mem` to the memory of the card the worker sees. Why: `worker_classes` maps `memory_cap_bytes` to `gpu_mem`, and a cap above the card (80 GiB against about 79.6 GiB on H100) budgets memory the card does not have | none; the mapping stays | nothing; landed in r11 (nipype #1137) |
| G-17 | new | G | `pydra/workers/pool/classes.py` (`WorkerClass`), `pydra/workers/pool/worker.py` (`check_hardware`, `Worker.run`) | `WorkerClass.mem_required: bool`; a worker whose `check_hardware` leaves `mem` None exits at start, as on `WrongHardware`. Why: a Slurm class without `mem_bytes` at a site with no cgroup memory limit holds its allocation while every load it claims is refused, budget-many times each (4d-1f review I-1) | `SENSELAB_MEM_FROM_ALLOCATION`, `providers.check_host_budget` and its calls in both providers' `load` (`worker_classes` sets `mem_required` instead) | nothing; in r12 (4d-1g does the deletion) |
| G-16 | new | G | `pydra/engine/portable/store.py`, `pydra/engine/portable/entry.py` | `PortableStore.read(entry, task, *, outputs=None)`: verify `entry.json` and `context.json`, then the named outputs' members only; `outputs=()` is the context alone; read-only roots | none; enables 4d-7 | 4d-7; landed in r11 (nipype #1138) |
| G-18 | new | G | `pydra/engine/portable/store.py` (`find`, `_serve`, `_digest_of`), `pydra/engine/runner.py` (`find_before_dispatch`) | `find(job, *, probe=False, outputs=None)` threaded to `_read_entry(outputs=)`; a `Hit` holds those outputs alone; `_digest_of` reads with `outputs=()`; `find_before_dispatch(..., outputs=None)` | the coordinator's whole-entry read on a hit (`_Driver._found`, `SenselabReuse.served`) | **4d-7**; in r12 |
| G-19 | new | G | `pydra/engine/portable/store.py` (`read_committed`) | `read_committed(job, committed, *, outputs=None)`, still bound to `committed.committed_digest` | `ref_of`'s whole read | **4d-7**; in r12 |
| G-20 | new | G | `pydra/workers/pool/worker.py`, `pool.py`, `pydra/engine/job.py` (`_reusable`) | every worker-served settle looks up with `outputs=()`, accepts and writes its commit record; under `by_reference=True` a `done` with no record is `Failed(CommitRecordMissing)`; `PoolSettings.by_reference` reaches the workers | the follower's `job.result()` fallback | **4d-7**, Task 0b; in r12 |
| G-21 | new | G | `pydra/workers/pool/codec.py`, `pydra/engine/job.py` | `job_fields(job)` and `worker_job(task, fields, store)` (raises `PayloadMismatch`); `Job.on(submitter, *, task=None, name=None, resources=None)` | `JobDoc`, the pickled pool job, `PoolSession.job`'s second `Job` | **4d-7**, Task 6a; in r12 |
| G-22 | new | G | `pydra/engine/runner.py`, `pydra/engine/plan.py`, `pydra/engine/job.py` | `ElementPath`; `Job.workflow_elements`; `path` on `JobErrorEntry`, `Unrunnable`, `AbsentNode`, `LoopClosed`, `PlanNode`; `JobErrorEntry.reported`; `GraphRunner.all_entries` (phase `"nodes"` for a nested workflow whose nodes errored) | `self.reported`, the label join and string parse of frame paths | **4d-9**, Task 5, 6a-6c; in r12 |
| G-24 | new | G | `pydra/engine/partial.py` (`classify`, `operand_axes`, `_aligned_key`) | a scalar splitter over upstream-state terms pairs them by state key (keyed zip): the carrier's elements, each aligned upstream read at its projection; tied axes are one compound axis | the positional element derivation (`item_elements`, `node_elements`, the picks in `node_fragment`) | **4d-8**; in r13 |
| G-23 | new | G | `pydra/engine/state.py` (`_connect_splitters`), `pydra/engine/partial.py` | `("_U", ..., field)` pairs upstream states with one inner field (`State.aligned`); never a barrier, a node error when it cannot pair | `check_runnable`'s three element refusals and `_check_one_per_element_parent` | **4d-8**; in r13 |
| G-25 | new | G | `pydra/engine/partial.py` (rule 6, the combiner) | a combiner naming an aligned operand's field resolves to the carrier's path on the same axis; today it falls back to a barrier, refused on ragged data | `compiler._element_field`'s carrier choice: senselab combines over the first per-element operand's field, the one pydra takes as carrier | nothing |
| G-27 | new | G | `pydra/engine/partial.py` (the combined partial node's groups) | an empty upstream group of a combined partial node is an empty group, as it is for the inner field | `check_runnable`'s refusal of a gather over a per-element node not itself split | nothing |
| G-28 | in r16 | G | `pydra/engine/runner.py` (`_lazy_reads`, the `isinstance(value, LazyField)` test), `pydra/engine/node.py` (`_get_upstream_states`), `pydra/engine/workflow.py` (graph edges from `LazyOutField` values only) | an input holding a list of lazy outputs is resolved per element (each read, paired by state key, and an edge of the graph); today the list passes through unresolved and its node is released before its sources (probe: `Join(vs=[b.out, a.out])` ran before `b` with the lazy fields as text) | `check_runnable`'s refusal of a `collect` edge | Task 5 (`collect`) |
| G-29 | in r16 | G | `pydra/engine/state.py` (combiner; the rectangular `inner_len` of a static split), `pydra/engine/partial.py` | gather a node's record-split results per group of records: a combiner over a split field grouped by a static key, or a ragged static outer split `[group, member]`; today a combiner removes a split field whole and a static outer split is rectangular | `check_runnable`'s refusal of `over` | Task 5 (`over`); the alternative, one nested workflow per group, repeats each record-split ancestor per group and maps `(group, member)` to a row: owner decision |
| G-30 | new | G | `pydra/engine/partial.py` (`_carrier`, `_aligned_key`), `pydra/engine/state.py` | a per-record node reads its group's value: a projection through `Grouping.positions`; today pydra refuses the zip (lineage) and takes the outer product without a splitter | `planner._check_groups`'s refusal of a per-record read of a group value | Task 5 part 2 |
| G-31 | new | G | `pydra/engine/state.py` (`_complete_prev_state` ~571-583, `_remove_repeated` ~588-592) | a node whose scalar splitter pairs `_records`, a state derived from the records and one element field keeps its splitter across a second `update_connections`; today the first call collapses the derived states into `_records`, and the second nests them in a list and raises `TypeError: unhashable type: 'list'` (state.py:590) | `planner._check_hoisted`'s refusal of a pipeline reading a per-record input beside a split hoisted node | Task 5 fix round 1 |
| U-1 | issue | upstream | `pydra/engine/state.py` | two upstream issues, each with its three-line reproduction (G-23/G-24 design § 0.1): sibling states of one ancestor multiply while an ancestor read directly joins; the `.` in `[("_side", "_items"), "v"]` is dropped silently | none: senselab never leaves pairing to the default | nothing |


### senselab follow-ups

| Id | What senselab needs | Raised by | Blocks |
|---|---|---|---|
| S-1 | With `workers_per_device` above 1, sizing reserves each worker's request headroom (activations and the workspace torch keeps cached after a request) beside the resident budget, which counts resident state only (`execution.md`, amendment 2026-12-03) | 4d-4b review, N-1 | any class with `workers_per_device` above 1 |

## Consolidation groups (initial, for Task 1b)

Amended 2026-12-12 (owner decision 33): owners of deferred and not-migrated members are rewritten in
`consolidation.md`; the owners below are the planning record.

Amended 2026-11-29 (Task 1b review): task modules live under `<namespace>/tasks/` (`signal/tasks/`,
`metrics/tasks/`), so a namespace package's attribute is always its generated task, never a module.

Amended 2026-11-28 (Task 1b): superseded by [`consolidation.md`](../consolidation.md), 48 groups at file:line, after the
verifier adjudication. Groups below that named several replacements are split so each has one (C-14..C-23, C-48);
C-21, C-24..C-47 are new. Owners added: Task 11a C-21; 11c C-14 (and `flatness` in C-3's `measures`); 12a C-15,
C-16; 12b C-26; 16 C-17, C-18; 17 C-24, `audio.scene_quality`; 18 C-22; 19 C-23; 20b C-48; 20c C-19; 21
C-27..C-31, C-37; 22a C-33, C-35, C-36, C-47; 22b C-32; 23 C-34; 27d C-25.
A merge task's "C-n closed" means its own members are ported; members owned by Phase 5 keep the group open
(`consolidation.md` § Plan amendments). The table below is kept as the planning record.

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
| C-49 | 1.x `standardize_video_encoding` (#625) | `video.standardize` (`profile`, targets; backends `libx264`, `nvenc`) | 29d |
| C-50 | 1.x `extract_ssl_embeddings_from_video` (#646) | `video.embeddings` (`fps`, `frames_per_clip`, `pool`); clips from `signal.windows`, `signal.crop` | 29e, 29f |
| C-51 | 1.x `event_localization` `seg_prf`, `tiou`, `map_tal` (#636) | `metrics.interval_detection` (`measure`, `tiou`, `label`) | 29g |
| C-52 | 1.x `event_localization` `event_prf` (#636) | `metrics.event_detection` (`measure`, `tolerance_frames`, `label`) | 29g |
| C-53 | 1.x `event_localization` `localize_events`, `build_prompt`, `parse_reply`, `segment_list_schema`, `split_window` (#636) | `video.localize_events` and the `localize_events` pipeline | 29h |
| C-54 | 1.x `event_localization` `merge_windows`, `shift_segments` (#636) | `signal.merge_windows` (`gap_s`, `min_duration_s`) | 29h |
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
| R-268 | `pii_spans` transformers dequantises to 58 GiB | Task 29c, deferred with video (owner decision 33) |
| R-270 | Float output identities differ across CPU architectures | Closed under N-8 (owner decision 7); docs line in Task 32 |
| R-271 | `bounds.pool-slurm` has no wall bound | Task 31: each run's bound is the plan's full work (every root job plus every `deferred` job counted as executing, at its placed class's estimate) times the profile's margin, an upper bound since hits can only shorten it; cancel-by-prefix documented |

Also scheduled: R-208 → Task 4c; R-281 → Task 9; R-282 → Task 7; R-305 → Task 5; R-306 → Task 31 Step 6; R-320 →
Task 7; R-327, R-328 → Task 0b. R-113 (the nightly) is not on the exit's path (owner decision 13). R-303, R-304 stay
"after the Phase 3 exit"; R-297 stays Phase 5; R-265 is resolved by the `usecase` tests of Tasks 15, 17-19 and 31 Step 2.

## Open 1.x work (alpha, 2026-11-28)

`origin/alpha` is `c4bb902b`, the parity reference (P-39). "Moves the reference" means a merge changes `src/`
behaviour that a Phase 4 parity step compares against. No Phase 4 task waits on an unmerged PR.

| PR | What | Phase 4 handling | Phase 4 waits? | Moves the reference |
|---|---|---|---|---|
| The triage stack on #607: #607 (design), #608, #609, #612, #613, #618, #627, #628, #633, #634, #635, #637, #638, #639, #642 | dataset profiles for triage: identity once, profiles supply B2AI data, tasks as data, method vs numbers, B2AI modules to b2aiprep (#639), drivers into the package (#642) | Not ported in Phase 4 (owner decision 33): triage is rebuilt later off this stack once it separates dataset config; `T` is retired | No | Not for Phase 4 (no Phase 4 member reads triage) |
| #660 | `resample_audios` computes in float64; results record their environment | Carried by `signal.resample`@3 (float64 sum, float32 out); C-20's reference is its head `87401965`, a provisional mark pinned like `T`; Task 1 reconciles on merge | No | Yes (`audio/tasks/preprocessing`, `utils/provenance`) |
| #649 | `ssl_embeddings` uses the encoder of encoder-decoder models | Ported in Task 14 from the PR head; reconciled on merge | No | Yes (`audio/tasks/ssl_embeddings`) |
| #641 | ppgs venv pins `espnet<202609` | Left on 1.x; Phase 5 ports ppgs with the pin | No | Yes (venv lock; outputs bit-identical per the PR) |
| #646, #636, #625 | video `ssl_embeddings`, `event_localization`, `standardize_encoding` | Deferred with video (owner, 2026-12-12): Tasks 29d-29h, planned from the PR heads `5807154f`, `7dbff3ae`, `4e2a8237`, are in § Deferred | No | Not for Phase 4 |
| #645 | evaluation; an `events` data structure | Left on 1.x; `events` superseded by kernel `Events`/`Intervals` | No | Yes (`utils/evaluation`) |
| #643 | schedules the 2.x nightly from the default branch | Not a port; not on the exit's path (owner decision 13) | No | No |
| #640, #622, #623 | CLAUDE.md; dependabot bumps of the 1.x lock | None; the 2.x line keeps its own `uv.lock` | No | Possibly (1.x dependency versions; Task 1 notes any parity step affected) |

PRs #524, #236 and #207 target other branches and are outside Phase 4's reference.

## Self-review notes

- **Spec coverage, design §6.2 Phase 4 (as amended by owner decision 33).** `Pipeline` with ports, nesting, routing,
  loops, `Absent` → Tasks 2-6c. Full dataset adapters and profiles → 8, 9. Merged config loader → 7. Generic
  `sl.signal` tier → 10-12b. Env grouping → 12c, 30. explore_conversation and health_measurements → 13-15. General
  backends → 16-19. audio_analysis not migrated; triage, video and the cross-modal pipeline → § Deferred.
- **Exit criteria.** Two profiles changing only the profile, another entity scheme, every node runs or is
  typed-absent, static check → 31 Step 2 (built by 8, 9, 15); unfitted → typed `Absent` → Task 8. Pipelines nest
  unchanged → 5, 15, 31 Step 3. One generic task on audio and accelerometry → 11c, 31 Step 4.
- **Architect pre-flight.** B-1 → 4b, 11a (`signal.crop`), 15. B-2 → 5, 6c. B-3 → § Loop requirements L3, 4b, 6c. B-4,
  B-5 → Task 1 Steps 3-4, provisional mark `T`, no wait. B-6 → Global Constraints (ports rewrite) and every port task.
  I-1 → 1b Step 3. I-2 → 13, 16, 19b, 21. I-3, I-11 → 11a-c, 6a-c, 22a-b, 25a-27d, 29a-c, `signal.summarize`. I-4 →
  0b and Review Focus 7. I-5 → 5. I-6 → 8. I-7 → 3, 28. I-8 → 31. I-9 → 12c. I-10 → 1b Step 5. I-12 → Task 0, 1, 7,
  8, 10, `STATE.md`.
- **Owner decision 17 (2026-11-29, revision 5).** The confirm, input locators, the `inputs` context section, sketches,
  `max_candidates`, `serve_from`, `lookup_keys`, `entry_key`, F12 and F13 are removed: a policy is a set of per-type
  hashers, `close` takes its precisions from `comparison.yaml`, matching is exact checksum equality (4b-1..4b-3). The
  identity check's findings below are superseded where they concern those mechanisms.
- **Identity check of `c74dd34a`.** B-1 → 4b-3 (the confirm in `SenselabReuse.verdict`, `SERVE`/`SKIP`, on the lease
  holder; `Servable.CONFIRM`; `VERIFY` stays verify sampling). B-2 → 4b-2 (input locators recorded), 4b-3 (unreadable
  is `SKIP`). B-3 → 4b-2 (`inputs` context section: a rerun has its own address). B-4 → 4b-1 (`precision` apart from
  `thresholds`, the bucket rule, `sketch`), 4b-3 Step 0 (measured noise, hit-rate floor). B-5 → 4b-1
  (`identity_ignore`, `comparison@1.1`). B-6 → 4b-2 (`entry_key`), 4b-3 (`lookup_keys`, F12).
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
  (3); `Pipeline`, `Composable`, `Port`, `NodeRef` (4); `content_identity`, `IdentityPolicy`, `TypeHasher`,
  `canonical_form`, `Grid`, `policy_slice` (4b-1); `Keyed`, `ResultRef.port_identities`/`port_hashers`,
  `PlanFragment.reads`, `keys.identity_slice` (4b-2); `ElementRef`, `UpstreamRef.item`,
  `ResultRef.element_identities`/`scalars`, `register_kernel_hashes` (4c); `collect`, `like=` (3); `Plan.groups`,
  `SenselabStore.expected_hits` (5); `ProfileKind`, `ProfileRef`, `LoadedProfile`, `load_profile` (7); `DatasetProfile`,
  `TaskProtocol`, `EntitySpec`, `ViewSpec` (8); `IgnoredReason`, `Dataset.groups`, `Dataset.layers` (9);
  `Accelerometry`, `SeriesLayout`, `open_series` (10); `BackendSpec.supports` (1b); `Video` (29b); `frames.sample`
  (29e).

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
- **P4-17** Video tasks reuse the kernel types (`Video`, `Embedding`, `Intervals@2`, `Events@2`, `Metric`); no video
  result type is added. `intervals@3` (Task 11c) carries value columns, so a `signal.merge_windows` window-vote score and
  `metrics.interval_detection(measure="map")` read a score column of `Intervals` (a column named `score`).

## Owner decisions (2026-11-28)

Recorded as given; each is applied in the tasks named.

1. **`b2ai-voice` profile:** a user file supplied by b2aiprep through an owner-authorised PR; senselab ships only
   neutral fixtures; the exit evidence records the profile's digest (Tasks 24, 31). Superseded by decision 33: deferred
   with triage, and the exit runs without B2AI.
2. **Triage stack:** no hard wait; port from the stack top at a pinned SHA `T`, reconcile on merge; the exit does not
   chain on it (Task 1 Steps 3-4, Task 31 Step 8). Superseded by decision 33: triage is not ported from `T`.
3. **Env grouping:** adopted in Phase 4; mechanism early (Task 12c), measurement late (Task 30); design §6.4 amended.
4. **General audio backends:** every 1.x default model of these tasks (Tasks 16-19), ported as general backends, not
   as audio_analysis's (reworded by decision 33).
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
14. **Content identity on every edge** (replaces ruling P4-4; mechanism as revised by decision 17): every edge,
    ordinary ones included, keys on content identity, at a per-type precision so results from different CPUs and GPUs
    match. Keys below a node not yet run are unknown at plan time and reported `deferred`; the affected exit steps and
    the R-271 bound are rewritten. ADR-002 has one identity rule (Tasks 4b-1, 4b-2, 5, 31).
15. **Identity policies:** a named policy maps types to hashers; senselab ships `bytes` and `close` (names disjoint
    from `ReusePolicy`'s `exact`/`tolerant`); users register or select policies through the config (in `config_hash`) or
    the API; the policy slice is part of every key and the policy is recorded in provenance; a key under one policy is
    served to another only when all its applied hashers are exact (Tasks 4b-1, 4b-3, 7).
16. **The anchor rule (P4-14) stands,** and is consistent with content keys everywhere (Tasks 4b-1, 4c).
17. **(2026-11-29) An identity policy is a set of registered per-type hashers, nothing more.** Matching stays pydra's
    exact checksum comparison: a job's checksum is the key over each input's registered digest; `find` is an exact
    address lookup. Each hasher fixes a value to the policy's precision before hashing, so outputs differing by far
    less than the tolerance give one digest and downstream jobs hit; a miss happens only when a precision is badly set,
    never a wrong hit. `close` takes each type's precision from its existing `comparison.yaml` tolerances; a type
    already bytewise stable needs nothing beyond `bytes`. The confirm, input locators, refused-candidate addresses,
    sketches, `max_candidates`, cross-policy serving and pydra follow-ups F12 and F13 are removed (Tasks 4b-1..4b-3).

**Remaining for the owner:** no values to review. The one touchpoint is Task 4b-3 Step 0's flag (and its rerun in
Task 30 Step 2): any type whose cross-hardware difference exceeds its `comparison.yaml` tolerance.

## Owner decisions (2026-12-02)

18. **pydra computes a job's checksum.** senselab registers per-type hashers and the identity policy's choice of
    effective hasher; pydra's `record_checksum` combines the per-input digests and matches (Task 4d-2).
19. **Order:** Task 4c with its interim refusals, then the pydra alignment block, then Task 5.
20. **No supplied checksum:** the pool runs the node's task, carried as JSON by identity; the worker reads its
    inputs and results return by reference (Task 4d-7).
21. **E-1** is opt-in: `register_digest(..., versioned=False)`.
22. **E-2** is raised upstream: a versioned task's record ignores `PYDRA_USER_PACKAGES`.
23. **E-3** is a public pydra option, `arg(keyed=False)`.
24. **A provider's name and protocol version never key** (E-4). senselab keys what changes results.
25. **The env lock is keyed by policy.** `IdentityPolicy.environment` maps a backend (`*` for the rest) to `context`
    (default: the lock stays in the entry's slot and the reuse policies and equivalence classes apply) or `keyed`
    (the lock digest is a keyed input: one checksum per lock, no cross-lock lookup). Users and libraries select or
    register it as any identity policy (Task 4d-2).
26. **senselab's leases are pydra's.** `runtime/locks.Lease` and every caller move onto `DirectoryLease` inside the
    alignment block, so one `LeaseSettings` check bounds every lease. `senselab-core` depends on pydra; the kernel
    and `senselab-worker` do not. Blocked on pydra B-20, a descriptor-relative lease, the next PR of the chain on
    top of stack F (Task 4d-11). The lease's on-disk form changes with no compatibility reader: checkouts from
    before and after Task 4d-11 must not share a `SENSELAB_CACHE` concurrently, and nothing enforces it.
27. **Release form of the pydra dependency.** If pydra is not released, a copy of the pinned commit is included in
    senselab itself as a vendored package and used. Decisions 28-30 make that copy the one senselab tests with
    now, under a private import name (Task 4d-1b); Task 4d-11 depends on it.
28. **pydra is vendored now.** A copy of the pinned pydra commit lives inside senselab and its tests, CI and ORCD
    campaigns use it; there is no git dependency on pydra. All pydra changes happen on the pydra stacks and reach
    senselab only through `scripts/vendor_pydra.py`, which records the source commit and refuses one not on an
    `integration/senselab-r*` branch; a lint, a pre-commit hook and a CI step refuse a vendored tree that is not
    the recorded commit's tree under the scripted rewrite (Task 4d-1b).
29. **The copy has a private import name.** It lives at `senselab_core/vendor/pydra/` and is imported only as
    `senselab_core.vendor.pydra`; there is no separate distribution, no `ForeignPydra`, and a user's own pydra
    coexists (Task 4d-1b).
30. **Everything pydra says about its own name is rewritten at copy time.** The refresh rewrites import statements
    and every string pydra uses as an import or module path (scheduler and beater code, the pool worker's module,
    plug-in scanning, `module:attr` references, package data, the engine check), deterministically and failing
    closed on a self-name it cannot classify. Records name pydra's classes by the vendored path and are not made
    canonical, so they do not match a plain pydra's checksums; that is accepted. There is no upstream PR for this
    (S-1 is withdrawn); B-20 remains the next pydra PR in the chain (Task 4d-1b).
31. **pydra's integration branches live in the owner's fork** (`https://github.com/satra/pydra`); only stack PR
    branches go to nipype/pydra. The vendored copy is refreshed only by the script, from an
    `integration/senselab-r*` commit of the fork, and records name `senselab_core.vendor.pydra.*` (Task 4d-1c).
32. **The engine context records pydra at its commit plus its dependency closure**, through pydra's own
    engine-identity hook (G-8, in r7), and is unknown beside another pydra (Task 4d-1c).

## Owner decision 33 (2026-12-12)

33. **Phase 4 ports general, non-duplicate tasks.** audio_analysis is not migrated; its general computations are
    Phase 5 tasks (§ Deferred, Phase 5 additions). Triage is rebuilt later off the triage stack being updated to
    separate dataset config, not ported from `T`; `T` and `2x/alpha-stack-ref` are retired. Video (Tasks 29b-29h) is
    deferred, to be revisited later. Tasks 16-19 stay as general backends, and Task 19 gains the two child-speech
    models. Word consensus, `audio.loudness` and `audio.speech_quality` with `squim` move to Phase 5. Tasks 13, 16,
    17, 19b, 20c, 29a and 12b keep only their general members, and 20a and 20b are deferred; no `Params` value exists
    only for a deferred member. The P-12 exit runs on the public fixture and the synthetic cohort, with no B2AI;
    `TaskProtocol`, lexicons and cohort land with their first reader. Recorded in `owner-requests.md`; decisions 1 and
    2 are superseded and decision 4 is reworded.
