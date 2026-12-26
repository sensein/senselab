# Migration ledger (P-39)

One row per 1.x area: the last `alpha` commit whose 1.x changes are reconciled into 2.x. Update it
in the same PR as the reconciliation. A 1.x module may be deleted only when its mark equals
`alpha`.

Base: the design branch was cut from `alpha` at `19834fdd`. No commits had landed on `alpha`
since then as of 2026-10-30. P-39 reconciliation at Phase 2 start (2026-11-01): `origin/alpha` is `22d2c103`, already merged into `2x/phase-2` at `90615bac`. Four commits landed since `19834fdd` (`078471b3`, `1101ca0d`, `e4b7f087`, merge `22d2c103`); all touch only `.github/` CI and `src/tests/scripts/docs_deploy_test.py`, so none touches an area Phase 2 ports (Tasks 13-17) and no port-task rows are added.
P-39 reconciliation at Phase 2 exit (2026-11-02): `origin/alpha` is `36aa9615`, merged into `2x/phase-2`. Of the commits since `22d2c103`, only `48ea265d` (uv-managed interpreters) touches an area Phase 2 ported, and `envs.py` already carries it, so no port-task row is added.
P-39 reconciliation at Phase 3 start (2026-11-03): `origin/alpha` is `d5b1b20a`, merged into `2x/phase-3` by merge commit `06aea676`. Eight commits since `36aa9615` (PR #626, scrub of local paths and personal partitions). Under `src`, `scripts`, `tutorials` only `ef423730`, `666fd4e0`, `781a9af0`, `3eac1c48`, `597bb7fb`, `033e47c5`, `7b8fa8fd` land; none touches an area Phase 2 ported, so no port-task row is added. One merge conflict, in `.pre-commit-config.yaml` (both sides added hooks), kept both; `src/` carries no edit. The new `local-paths` hook flagged five synthetic example paths in the 2.x spec dir, rewritten to the generic `user` account.

P-39 reconciliation at Phase 3 task 21 (2026-11-08): `origin/alpha` is `c4bb902b`, merged into `2x/phase-3`. Two commits since `d5b1b20a`: `3300d8c9` (#631, `drivendata/pasketti-word` routed through the Qwen3-ASR backend) touches only unported 1.x speech_to_text and audio_analysis, so no port-task row is added; `c4bb902b` (#632, `resample_audios` band-limits with a Kaiser sinc filter) is already carried by `signal.resample` (`numpy-sinc`, Kaiser window, 80 dB stop band against #632's >100 dB), so no port-task row is added.

P-39 reconciliation at Phase 4 start (2026-11-28): `origin/alpha` is `c4bb902b`, merged into `2x/phase-4` by merge commit `b9b3aa7c`. Three commits since `d5b1b20a`, all under `src`, none under `scripts` or `tutorials`: `d9556367` (#629) -> none, 1.x `utils/reproduce` is not ported; `3300d8c9` (#631) and `c4bb902b` (#632) -> as the rows below. The merge was clean. No commit since `c4bb902b`. Provisional triage mark `T` = `90ddfe50` (#642 head); `2x/alpha-stack-ref` = merged head `b9b3aa7c` plus `T`, merge commit `365b9e9e`, never merged into `2.x`. On that branch `src`, `scripts` and `tutorials` take `T`'s side and `pyproject.toml`, `.pre-commit-config.yaml` and the lock keep 2.x's; triage parity runs under the 2.x `uv.lock`.

| Area (1.x paths) | Where | Mark | Reconciled changes (commit → 2.x handling) |
|---|---|---|---|
| `src/senselab/audio/tasks/` | on alpha | `c4bb902b` | `3300d8c9` (`speech_to_text/api.py`, `doc.md`: pasketti-word added to `_QWEN_ASR_PREFIXES`) -> none; speech_to_text/Qwen not ported. `c4bb902b` (`preprocessing/preprocessing.py`: `resample_audios` uses a Kaiser sinc) -> already ported: `packages/senselab/src/senselab/signal/resample.py` is Kaiser-windowed (80 dB vs 100 dB) |
| `src/senselab/video/tasks/`, `src/senselab/text/tasks/` | on alpha | `c4bb902b` | — (no change under this area since `19834fdd`) |
| `src/senselab/audio/workflows/audio_analysis/` | on alpha | `c4bb902b` | `3300d8c9` (`stages.py` `stage_asr`: pasketti-word takes the Qwen native-timestamps opt-out) -> none; audio_analysis is not ported |
| `src/senselab/audio/workflows/triage/` | on alpha | `c4bb902b` (the provisional `T` = `90ddfe50` is retired, owner decision 33) | `ef423730` (placeholder in `data/breath_pattern.yaml`, a comment only) → none; triage is not ported |
| `src/senselab/utils/` | on alpha | `c4bb902b` | `d9556367` (`reproduce/sandbox.py`: sweep skips unreachable mounts) -> none; `utils/reproduce` is not ported. `c4bb902b` (`cached_inference.py` `CACHE_SCHEMA_VERSION` 26 -> 27) -> none; 2.x caches by content identity, not this constant |
| `scripts/` (1.x scripts), `tutorials/` | on alpha | `c4bb902b` | `666fd4e0`, `781a9af0`, `3eac1c48`, `597bb7fb` (new `scripts/check_local_paths.py` and its `local-paths` hook) → kept as merged, passing on the 2.x tree; `ef423730`, `033e47c5`, `7b8fa8fd` (`scripts/triage_review_serve.py` placeholder) → none, 1.x script only |

"On alpha": the module is developed on `alpha`, and its copy under `src/` on the 2.x line is the
source pool it ports from (ADR-009). No 1.x module has moved into `packages/` yet.

**`src/` is 1.x as it stands on `alpha`** (owner decision D-6,
[`decisions-2026-11-01.md`](decisions-2026-11-01.md); ADR-009). Phase 1 rounds edited 97 files under
`src/` (the Task 7 and Task 9 rewires, H9c, H-R42). Those edits are undone by restoring `src/` to the
freeze commit `19834fdd`, and `alpha` is then merged, so each mark above becomes the merged `alpha`
commit. The restore brings back the 1.x modules core replaced before H10 (`file_lock`,
`model_revision`, `prov_store`, `prov_bep028`, `cuda_probe`): core's versions are 2.x code beside
them, not moves, and the 1.x copies leave `src/` only when their last use case moves. **2.x never
edits `src/`:** a file leaves it only by a rename-only `git mv` commit into `packages/`, followed by a
modify commit.

## Moved in Phase 2

| 1.x module (alpha `36aa9615`) | Moved to | Task |
|---|---|---|
| `src/senselab/utils/subprocess_venv.py`, `uv_tools.py`, `venv_lock.py`, `cuda_probe.py` | folded into `packages/senselab-core/src/senselab_core/runtime/envs.py` | 9a1 |
| `src/senselab/utils/vllm_server.py` | `packages/senselab-core/src/senselab_core/runtime/vllm_server.py` | 9b |
| `src/senselab/audio/tasks/preprocessing/` `resample_audios` (torch, speechbrain) | rewritten, not ported: `packages/senselab/src/senselab/signal/resample.py` (numpy Kaiser-windowed sinc, task `signal.resample`, ruling P2-59) | 12 |
| `src/senselab/audio/tasks/speech_to_text/` `huggingface.py`, `token_confidence.py` | `packages/senselab/src/senselab/audio/tasks/speech_to_text/` (backend `transformers`, host; `token_confidence` is the one word-confidence engine, P2-56) | 13 |
| `src/senselab/audio/tasks/speech_to_text/crisperwhisper.py` | `packages/senselab/src/senselab/audio/tasks/speech_to_text/` (`crisperwhisper.py` the isolated worker, `crisperwhisper_backend.py` the declaration, `item_faults.py` the typed faults shared with `huggingface.py`; one backend `crisperwhisper`, `engine: ct2 \| transformers` a backend param) | 14 |
| `src/senselab/text/tasks/pii_detection/` `redaction_review.py`, `redaction_policy.py`, `data/` | rewritten, not ported (moved whole then removed, P2-3): `packages/senselab/src/senselab/text/tasks/pii_spans/` (`engine.py` the prompt and parsing engine, `transformers.py` the isolated worker, `transformers_backend.py` the declaration; task `pii_spans`, Text in, TextSpans out; profile slice `data/profiles/pii_spans.yaml`) | 17a |

Unported in Task 13, each at its `alpha` source `36aa9615:src/senselab/audio/tasks/speech_to_text/`: `huggingface.py`:
`HuggingFaceASR` and its class-level pipeline cache (the model cache and `load` replace them), `_attach_token_confidence`
and `_set_confidence` (word confidence replaces the per-line fields), the `ScriptLine`, `Language`, `DeviceType`, `HFModel`
and `load_hf_resilient` plumbing (kernel types, the catalogue's pinned commit and `ensure_env` replace them);
`api.py` `transcribe_audios` dispatch (never moves, P2-36; the generated `speech_to_text` task replaces it).
`token_confidence.py`: `token_entropy`, `no_speech_prob` and the no-speech token lookup are removed (no 2.x consumer; the 1.x uncertainty loop read them); `torch` is imported lazily and each block gains `tokens` and `token_logprob`.
Open for Task 22a: a mixed batch whose window count differs from its item count gets no word confidence (`_block` returns none), so batch formation owns its alignment.

Unported in Task 14, each at its `alpha` source `36aa9615:src/senselab/audio/tasks/speech_to_text/crisperwhisper.py`: `CrisperWhisperASR` and its `serve_in_venv` call (the worker client replaces them); `_CRISPER_REQUIREMENTS` and the venv name (the committed `crisperwhisper` lock replaces them); the capped-context redecode (`CONTEXT_CAPPED`, `_decode_capped`, `CrisperWhisperDecoderPositionsExceeded`): a position overrun is a typed content fault, since `Transcript` has no `decode_strategy`; `_WordConfidence` (teacher-forced re-scoring), replaced by `token_confidence` (P2-56), so word confidence on the `transformers` engine comes from generate logits and is none where the library's words do not divide the generated tokens; the ct2 torn-entry discard (a conversion is published by one atomic rename); the library-supplied per-word `probability` probing.

Unported in Task 17a, each at its `alpha` source `36aa9615:src/senselab/text/tasks/pii_detection/`: `redaction_review.py` (the review prompt, its REASONING/PROPOSAL/CONDITION/SPEAKERS headings and states, `ReviewResult`, the stdin worker script and its `ReviewWorker` process, `review_transcript`, the transcript block and haystack quoting): the task marks spans and holds no judgement, route or proposal; `redaction_policy.py` and `data/redaction_policy.yaml` (the fold's masking and release by kind: dates, ages, places, kinship) and `data/safe_harbor.yaml` (`safe_harbor_codes`): the policy is the fold's, not a measurement, and the identifier list is condensed into the slice's instruction and categories; `data/task_guidance.yaml` becomes `families` of the slice, its `natures` are dropped. Still in `src/`, unported: `rules.py`, `local_llm.py`, `subprocess_backend.py`, `api.py`, `redaction_review_vllm.py` (Task 17b), `__init__.py`, `doc.md`.

Rewritten in Phase 3 Task 13, not moved (ruling P3-31): `src/senselab/utils/work_pool.py` stays in `src/`, because
`src/senselab/utils/reproduce/{slurm,spec,restricted}.py` and five 1.x tests still import it (R-128). It is the named
source of `packages/senselab-core/src/senselab_core/runtime/execution/queue.py`, rewritten from the ADR-003 design:
items are plan fragments under the fragment digest, claims are `Lease`s (`runtime/locks.py`), claim order comes from
slots in segment directories (`segments/<seq>/slot-<n>`, each made by an exclusive `symlink`, never appended; a full,
resolved segment is retired in place by a `retired` mark) rather than a directory scan, and each item has one
first-writer-wins outcome, `outcome/<digest>`, `done` or `dead`. Not carried over: `Item` and its `payload_digest`,
`WorkPool.create` and its pool settings (lease and heartbeat seconds, attempt budgets, success codes; the profile's
`pool` and `lease` sections replace them), staged claims by rename, `heartbeat` (the lease's renewer replaces it),
`reap` (a stale claim is broken by the next claimer), `fail` exit-code budgets (`Claim.dead` takes a `FaultRecord`;
budgets are the `Pool`'s, P3-33), the separate `done/` and `dead/` trees (one outcome name replaces them), the
host-check failure log, `status`, and `pool_tag` (the label digest replaces it).

The queue itself was replaced by pydra's warm pool in Phase 4 (Tasks 4d-1a..4d-9). Its remnants were deleted in Phase 4
Task 4d-10 with no senselab replacement, each caller moved to pydra's API: the batching of one node's jobs
(`form_batches`, `Batch`, `one_node`, `one_call`; pydra's `batched=`, Task 0b), the item faults (`ItemCrashedWorker`,
`CorruptItem`, `WrongKey`, `MissingItem`; pydra's fault records), `Admission` and `PlanFragment.attempt`, the claim
event kinds (`claimed`, `yielded`, `verify`, `reclaimed`, `LeaseBreak`), the supervisor's adoption of orphans
(`Orphan`, `adopting`, the subreaper: no senselab process enters an adopting supervisor, and a worker's group is
pydra's), `portable.admits` (`PortableStore.verdict`) and `FAULT_MARK` with `item_failure` (`Result.fault`). The copies
that stay until pydra gives their replacement: `PoolSession.working`, `claim_leases` and `NoProgress` (F-16),
`warm.coordinator_live` (F-17), `SenselabStore` and `_EpochLease` (A-19). `tests/lint/dead_runtime_names_test.py` fails
when a deleted name reappears and lists the copies that stay.

Unported in Task 9a1 (ruling P2-3), each at its `alpha` source `36aa9615:src/senselab/utils/<module>`:

- `subprocess_venv.py`: `FileRef`, `call_in_venv`, `_SHIM`, `_pack_value`, `_unpack_value`, `parse_subprocess_result`,
  `stage_portable_audio_io`, `_clean_subprocess_env` (the worker protocol replaces the one-shot IPC);
  `provisioned_venv_dirs`, `record_venv_use`, `_note_venv_use`, `venv_environment` (the env record and
  `EnvHandle.context_fields` replace them); `_resolve_lock` with `compile_lock=True`, `_VenvLockLost` and its retry,
  `SENSELAB_VENV_CACHE`, `SENSELAB_VENV_LOCK_TIMEOUT` (the profile's `env_roots` and `Lease` replace them).
- `venv_lock.py`: `requirements_sha256`, `load_lock`, `lock_path`, `LOCK_DIR`, `Backend`, `discover_backends`,
  `compile_lock`, `_compile`, `resolved_packages`, `torch_only_cuda_packages`, `top_cuda_tag`, `wheel_on_index`,
  `torch_targets`, `IPC_REQUIREMENTS`, `QUARANTINED` (lock checking and compiling; `EnvLock.read` keeps header parsing).
- `uv_tools.py`: `requirements_sha256`, `normalize_name`, `is_torch_family`, `TORCH_NAMES`,
  `TORCH_VARIANT_PREFIXES`, and `find_uv(install=True)`'s `pip install uv` (`Uv.find` never installs).
- `cuda_probe.py`: `SENSELAB_TORCH_INDEX_URL` (the profile's `envs.torch_index` replaces it, P-14, P-18).

Unported in Task 9b, at `36aa9615:src/senselab/utils/vllm_server.py`: `ensure_vllm_venv`, `VLLM_VENV`, `VLLM_VERSION`,
`VLLM_PYTHON`, `VLLM_REQUIREMENTS`, `VLLM_MAX_CUDA` (`ensure_env` over `Env.server("vllm-server")` and
`env_locks/inputs.yaml` replace them, P2-78); `engine_identity` (the attestation replaces it); `utilisation`;
`transcribe` and its multipart helpers; `option_name`, `refused_arg`, `CONTENT_LOGGING_PREFIXES`,
`CONTENT_LOGGING_FLAGS`, `REFUSED_FLAGS` (a server takes only the known settings, each bound as `--flag=value`);
`expected_version` (the reported version is attested, not compared). The start `fcntl.flock` is replaced by `Lease`
(P-37). The 1.x tests `src/tests/utils/vllm_server_test.py` and `reproduce/engine_test.py` stay with 1.x.

1.x importers left under `src/` and `scripts/` (`lock_subprocess_venvs.py`, `extend_*.py`) are 1.x and outside the
2.x checks (D-6).

## Open 1.x work (2026-11-28, Phase 4 Task 1)

`origin/alpha` is `c4bb902b`, merged into `2x/phase-4`; every PR below is still open (checked 2026-11-28). Open PRs into `alpha` that touch an area Phase 4 ports, and how each is handled; the
full table, with which of them Phase 4 waits for, is in [`plans/phase-4.md`](plans/phase-4.md) § Open 1.x work.
Phase 4 Task 1 updates this list at each reconciliation; a merge sets the area's mark above.

| PR | Area | Handling |
|---|---|---|
| the stack on #607 (#607, #608, #609, #612, #613, #618, #627, #628, #633, #634, #635, #637, #638, #639, #642) | `audio/workflows/triage/`, `scripts/` | not ported in Phase 4 (owner decision 33, 2026-12-12): triage is rebuilt later off this stack once it separates dataset config; `T` and `2x/alpha-stack-ref` are retired; decision layer stays on 1.x; B2AI modules leave senselab (#639) |
| #660 | `audio/tasks/preprocessing/`, `utils/` | already carried by `signal.resample` |
| #649 | `audio/tasks/ssl_embeddings/` | ported into `audio.embeddings` from the PR head `e785d91580676a880976f6461ceaa4505d4952d2` (Phase 4 Task 14, PR 711; every hidden layer in Task 14b); reconciled on merge |
| #641 | `utils/` venv lock (ppgs) | left on 1.x; Phase 5 |
| #625 | `video/tasks/standardize_encoding/` | ported into `video.standardize` (Phase 4 Task 29d; C-49) from the PR head `4e2a823766190d43a848b0b79f74aea76cc9efc4`, the provisional mark; Task 1 reconciles on merge |
| #646 | `video/tasks/ssl_embeddings/` | ported into `video.embeddings` (Phase 4 Task 29f; C-50) from the PR head `5807154f8cb21f676d2a61e23038b3128a61e492`, the provisional mark; Task 1 reconciles on merge |
| #636 | `video/tasks/event_localization/metrics.py` | ported into `metrics.interval_detection` and `metrics.event_detection` (Phase 4 Task 29g; C-51, C-52) from the PR head `7dbff3ae70cbec217cc8ddc3d6b433add48bba8f`, the provisional mark; Task 1 reconciles on merge; `api.py`, `parsing.py`, `windows.py` and `merge.py` are ported into `video.localize_events` and `signal.merge_windows` (Task 29h; C-53, C-54) at the same mark; `rasterize` is 1.x only |
| #591, #606 | `video/tasks/scene_description/` | ported into `video.sample_frames`, `video.frame_metrics`, `video.describe_scene` and `signal.changes` (Phase 4, PR 828; C-55 to C-58) at the mark `156acfc2`; the MLX backend is #831 and batching is #830 |
| #645 | `utils/evaluation/`, `utils/data_structures/events*` | left on 1.x; events superseded by kernel `Events`/`Intervals` |
| #643, #640, #622, #623 | `.github/`, `CLAUDE.md`, 1.x lock | not ported |

## Moving a use case

1. Merge `alpha` into the 2.x line, so the source pool carries every 1.x change (P-39). Set the
   area's mark to the merged `alpha` commit.
2. A rename-only commit: `git mv src/<path> packages/<package>/src/<path>` for the modules the use
   case needs, with their tests and data, and nothing else in the commit.
3. A modify commit that ports them onto the kernel and runtime. From here 2.x's checks apply to
   them.
4. When the last use case of a 1.x module has moved, delete what is left of it under `src/` and set
   its row to "moved".

## Triage and audio_analysis: module classes (Phase 4 Task 1b)

Amended 2026-12-12 (owner decision 33): audio_analysis is not migrated, and triage is rebuilt later off the triage
stack being updated to separate dataset config, so neither is ported in Phase 4 (§ Not migrated and deferred). The
classes below are the record of what each workflow holds. Triage's decision layer is superseded by the flywheel
(`roadmap.md`). Every module has one class, decided from its code; a module that mixes measurement with decision is classed by the part that ports
and its reason names the rest:

- **task**: written as a 2.x task (P3-31: rewritten, not moved), naming its group in
  [`consolidation.md`](consolidation.md) when it holds members;
- **pipeline**: a builder module under `senselab.pipelines`, or a pipeline over a dataset;
- **plot**: not ported in Phase 4 (P4-11): plots, Label Studio, the run layout, review pages and viewers;
- **drop**: superseded by the 2.x runtime (store, keys, loaders, provenance, kernel result types);
- **decision layer**: superseded by the flywheel; stays on 1.x.

The row groups the port tasks were to take (all now not migrated or deferred): Task 21 the audio_analysis L1 `task` rows (C-27..C-31, C-37 and the four
vote tasks), Task 22a the L2 rows (C-33, C-35, C-36, C-47, `aggregate.py`, `influence.py`, `reliability.py`,
`global_summary.py`, `floors.py`), Task 22b the `pipeline` rows of audio_analysis and C-32, Task 23 the `adaptive/`
`task` and `pipeline` rows (C-34 and its members of C-15, C-21, C-26, C-31, C-47); Tasks 25a-27d the
triage `task` rows named in their `Implements` lines, with the groups below.

### Triage modules at `T` (`90ddfe50`)

At `T`, `b2ai_hints.py`, `cohort.py` and `task_registry.py` are gone (#639) and the triage scripts under `scripts/`
are wrappers of the `drivers/` modules, classed with them.

| Module | Class | Groups | Reason |
|---|---|---|---|
| `__init__.py` | pipeline | - | package entry of the graph |
| `background_model.py` | task | C-9, C-48 | recording floor, hum and impulses |
| `background_speech.py` | task | - | another voice in the enhancement residual: `audio.classify(yamnet)` then `labels.membership` (Task 27c) |
| `breath_pattern.py` | task | - | breath bursts are `audio.breath_bursts` (Task 25b); the pattern and train are compositions |
| `classifier_ontology.py` | task | C-18 | HeAR to AudioSet label maps |
| `cohort_fold.py` | decision layer | - | what VERDICT reads off COHORT |
| `cohort_stage.py` | task | C-10 | speaker enrollment and corpus quantiles are measurements; its VERDICT readings are decision layer |
| `config.py` | drop | - | the triage config loader, superseded by the merged loader (Task 7) |
| `consensus.py` | task | C-8 | consensus word stream and time arbitration |
| `corpus_report.py` | decision layer | - | counts a corpus's decisions |
| `cough_pattern.py` | task | - | cough onsets over the narrowband spectrogram; a composition (Task 25b) |
| `dataset_profile.py` | drop | - | the triage profile loader, superseded by `DatasetProfile` (Task 8) |
| `ddk_task.py` | task | - | syllable runs are a composition over C-26 and C-16, cycles are `audio.event_rhythm` (Task 27b); the decision is decision layer |
| `decision.py` | decision layer | - | the reason vocabulary |
| `decision_tables.py` | decision layer | - | decision and evidence tables |
| `discard_replaced_task.py` | decision layer | - | discard rules |
| `drivers/__init__.py` | pipeline | - | driver package |
| `drivers/analyze_routing_evidence.py` | decision layer | - | routing detector scoring |
| `drivers/build_classifier_ontology_map.py` | task | - | generates C-18's ontology data |
| `drivers/check_identity.py` | pipeline | - | a corpus identity check over a dataset |
| `drivers/evaluate_task_events.py` | decision layer | - | scores decisions against listening labels |
| `drivers/extend_background_floor.py` | pipeline | - | adds a measurement to finished runs: a pipeline over a dataset |
| `drivers/extend_clip_amplitudes.py` | pipeline | - | adds a measurement to finished runs |
| `drivers/extend_cohort.py` | pipeline | - | corpus quantiles and enrollment over a dataset; COHORT readings are decision layer |
| `drivers/extend_diarization.py` | pipeline | - | adds a measurement to finished runs |
| `drivers/extend_llm_review.py` | pipeline | - | REVIEW over a finished corpus |
| `drivers/extend_ppg_praat.py` | pipeline | - | adds measurements to finished runs |
| `drivers/extend_quality.py` | decision layer | - | re-decides QUALITY |
| `drivers/extend_refold.py` | decision layer | - | re-decides a corpus |
| `drivers/extend_replay_decisions.py` | decision layer | - | re-decides from TAXONOMY |
| `drivers/extend_reprocessed_outputs.py` | pipeline | - | refreshes derivable measurements |
| `drivers/extend_second_opinion.py` | pipeline | - | SECOND_OPINION over a finished corpus |
| `drivers/extend_session_floor.py` | pipeline | - | session floor over a dataset (`over=` session) |
| `drivers/extend_task_audio.py` | pipeline | - | task-extent cuts over a dataset |
| `drivers/extend_task_squim.py` | pipeline | - | task-extent SQUIM over a dataset |
| `drivers/extend_withdraw_clips.py` | decision layer | - | withdraws clip spans on fold readings |
| `drivers/fit_profile.py` | pipeline | - | fits dataset-profile statistics from a pilot corpus |
| `drivers/free_speech_review_page.py` | plot | - | a review page |
| `drivers/gate_family_matrix.py` | decision layer | - | family x gate matrix |
| `drivers/measure_session_background.py` | pipeline | - | measurement distribution over a corpus |
| `drivers/score_taxonomy_ruleset.py` | decision layer | - | ruleset scoring |
| `drivers/select_replay_manifest.py` | pipeline | - | a corpus manifest |
| `drivers/triage_audio.py` | pipeline | - | runs one recording through the graph |
| `drivers/triage_corpus.py` | pipeline | - | runs a corpus manifest |
| `drivers/triage_corpus_report.py` | decision layer | - | corpus decision report |
| `drivers/triage_gate_breakdown.py` | decision layer | - | gate breakdown |
| `drivers/triage_measure_stats.py` | pipeline | - | measurement distributions |
| `drivers/triage_profile_template.py` | drop | - | profile templates, superseded by `DatasetProfile` (Task 8) |
| `drivers/triage_recording_vectors.py` | plot | - | corpus vectors for the viewer |
| `drivers/triage_replay_diff.py` | decision layer | - | replay differences |
| `drivers/triage_rerender.py` | plot | - | re-renders REPORT |
| `drivers/triage_review_cache_backfill.py` | decision layer | - | reviewer cache |
| `drivers/triage_review_page.py` | plot | - | the review page |
| `drivers/triage_review_rows.py` | decision layer | - | reviewer rereads |
| `drivers/triage_review_serve.py` | plot | - | serves the review page |
| `drivers/triage_scan_audit.py` | decision layer | - | PII scan audit for release |
| `drivers/triage_speaker_vectors.py` | pipeline | - | one speaker vector per subject: C-10 `over=` participant |
| `drivers/triage_table.py` | decision layer | - | `triage.tsv` |
| `drivers/triage_vectors_viewer.py` | plot | - | the vectors viewer |
| `drivers/verify_derivatives_copy.py` | drop | - | a copy check of derivative trees, superseded by the store |
| `drivers/verify_task_squim.py` | pipeline | - | a measurement comparison |
| `enrollment.py` | task | - | the enrollment input type (a data model of C-10, no function) |
| `extend.py` | drop | - | store reading and re-export for drivers, superseded by the store and pipelines over a dataset |
| `finding_placement.py` | task | - | `audio.finding_placement` (Task 26b) |
| `fit.py` | pipeline | - | fits a dataset profile's statistics from a pilot corpus |
| `hint_record.py` | drop | - | the hint as recorded, superseded by runtime provenance and the protocol view (Task 8) |
| `identity.py` | drop | - | recording identity, superseded by the dataset adapter's entities (Task 9) |
| `identity_check.py` | pipeline | - | a corpus identity check over a dataset |
| `label_membership.py` | task | C-17 | top-K over a floor |
| `live_evidence.py` | decision layer | - | routing evidence |
| `measure_stats.py` | pipeline | - | measurement distributions over a corpus |
| `nodes/__init__.py` | pipeline | - | node package |
| `nodes/admit.py` | task | - | admit measures are `signal.qc` profiles (Task 25a); the admit verdict is decision layer |
| `nodes/airway.py` | task | - | breath and cough measurement (Task 25b); the branch judgement is decision layer |
| `nodes/airway_task.py` | task | - | breath train and cough onsets (Task 25b) |
| `nodes/background.py` | task | - | own floor, session floor, background (Task 25a, C-9) |
| `nodes/branches.py` | pipeline | - | align/detect dispatch is pipeline structure; expectations are decision layer |
| `nodes/common.py` | drop | - | node result shapes and store conventions, superseded by the runtime |
| `nodes/ddk.py` | task | - | syllable-train measures (Task 27b) |
| `nodes/figure.py` | plot | - | draws a run's store |
| `nodes/gates.py` | decision layer | - | gates and bounds |
| `nodes/preprocess.py` | task | - | the conditioning pass: each whole-file model is its 2.x task; `clip_amplitudes` is C-4; the writers are dropped |
| `nodes/quality.py` | task | - | the join is `audio.quality_join` (Task 27d); its verdict is decision layer |
| `nodes/redact.py` | task | - | a pipeline node over C-16 padding, C-12 masking and verification (Task 29a) |
| `nodes/report.py` | plot | - | renders a run's store |
| `nodes/review.py` | task | - | an LLM reader over releasable transcripts (Task 29c) |
| `nodes/routing.py` | decision layer | - | branch choice |
| `nodes/second_opinion.py` | task | - | a decision model's readings (Task 29c) |
| `nodes/speech.py` | task | - | consensus, speakers, PII and quality measurements (Tasks 20a, 26a-27d); the expectation is decision layer |
| `nodes/taxonomy.py` | task | - | `labels.ontology` and `labels.consolidate` over `audio.classify` (Task 27c) |
| `nodes/verdict.py` | decision layer | - | the graph's decision |
| `nodes/voice.py` | task | - | sustained phonation (Task 27a); the branch judgement is decision layer |
| `profile_template.py` | drop | - | profile templates, superseded by `DatasetProfile` (Task 8) |
| `prov_types.py` | drop | - | provenance entity types, superseded by runtime provenance |
| `quality_join.py` | task | - | `audio.quality_join` (Task 27d) |
| `recording_vectors.py` | plot | - | corpus vectors for the viewer |
| `recruited_conditions.py` | decision layer | - | cohort conditions |
| `replay_diff.py` | decision layer | - | replay differences |
| `residue.py` | task | - | `text.residue` (Task 26b) |
| `review_inputs.py` | task | - | the redaction lexicon (C-12 data) and the reviewer policy (a profile slice of Task 29c) |
| `review_page/__init__.py` | plot | - | review page |
| `review_page/page.py` | plot | - | review page |
| `review_page/records.py` | plot | - | review page |
| `review_page/shards.py` | plot | - | review page |
| `review_page/spectrogram.py` | plot | C-3 | review page spectrogram; `band_powers` is C-3 |
| `routing_analysis/__init__.py` | decision layer | - | routing analysis |
| `routing_analysis/detectors.py` | decision layer | - | routing detectors |
| `routing_analysis/families.py` | drop | - | task id to family, superseded by the protocol view (Task 8) |
| `routing_analysis/features.py` | decision layer | - | routing evidence |
| `routing_analysis/gate_matrix.py` | decision layer | - | gate matrix |
| `routing_analysis/gate_plot.py` | plot | - | gate matrix heatmap |
| `routing_analysis/labels.py` | decision layer | - | detector label sets |
| `routing_analysis/report.py` | decision layer | - | detector scoring |
| `routing_analysis/ruleset.py` | decision layer | - | the taxonomy ruleset |
| `routing_analysis/tables.py` | decision layer | - | routing tables |
| `run.py` | pipeline | - | drives one recording through the graph (Task 28) |
| `session_background.py` | task | C-48 | session background over per-recording floors (C-48) |
| `speaker_share.py` | task | C-16 | `audio.speaker_share` (Task 27a); its interval algebra is C-16 |
| `speaker_vectors.py` | task | - | per-subject vectors: C-1 then C-10 `over=` participant, with store I/O (Task 20c) |
| `stimulus.py` | task | - | `audio.stimulus_alignment` (Task 26b) |
| `task_audio.py` | task | C-21 | `signal.crop` over the extent (C-21, Task 26b) |
| `task_catalogue.py` | drop | - | the task list, superseded by the profile's task protocol (Task 8) |
| `task_content.py` | task | - | `audio.task_content` (Task 26a) |
| `task_events.py` | task | - | `audio.task_events` (Task 26a) |
| `task_extent.py` | task | - | `audio.task_extent` (Task 26a) |
| `task_lexicon.py` | task | - | `text.task_lexicon` (Task 26b) |
| `task_speech.py` | task | - | `audio.task_speech` (Task 26b) |
| `task_squim.py` | task | C-14 | SQUIM over the extent: C-14 then C-25 (Task 27d); its branch gating is decision layer |
| `triage_table.py` | decision layer | - | `triage.tsv` |
| `viewer/__init__.py` | plot | - | vectors viewer |
| `viewer/build.py` | plot | - | vectors viewer |
| `vocabulary.py` | decision layer | - | the shared vocabulary and file-level fold |
| `voice_phonation.py` | task | C-5 | phonation attempt: a composition over C-5, C-24 and `signal.activity` (Task 27a); its f0-excluding hum is its own task |
| `word_arbitration.py` | task | C-8 | word timing arbitration |
| `workflow.py` | drop | - | stage selection, superseded by the pipeline builder |

### audio_analysis modules at the Task 1 mark (`b9b3aa7c`)

| Module | Class | Groups | Reason |
|---|---|---|---|
| `__init__.py` | pipeline | - | package entry of the workflow |
| `acoustic.py` | task | C-11, C-27 | loudness track and energy speech confidence; `level_above_floor_track` is a composition (C-2 then C-9) |
| `adaptive/__init__.py` | pipeline | - | package entry of the loop |
| `adaptive/audio_io.py` | drop | C-21 | file reads superseded by the runtime's fetch; `crop` is C-21 |
| `adaptive/backends.py` | task | C-1, C-11, C-23 | gateways to model tasks; `transcribe_crop` is a composition (C-21, C-7, `signal.place`) |
| `adaptive/belief.py` | drop | - | the loop's vote store, superseded by the result store and the loop carry |
| `adaptive/convergence.py` | task | - | convergence marks; round summaries are loop outputs (Task 23) |
| `adaptive/corroboration.py` | task | C-35, C-47 | independent presence evidence |
| `adaptive/evaluate.py` | plot | - | scores against a Label Studio export |
| `adaptive/fusion.py` | task | C-8 | word-slot voting; `build_final_outputs` and the writers are dropped |
| `adaptive/identity_repair.py` | task | C-26, C-31 | change points and re-clustering |
| `adaptive/interventions.py` | task | - | `audio.uncertainty.interventions` (Task 23); the outcome loaders are dropped |
| `adaptive/loop.py` | pipeline | - | `pipelines/adaptive.py`, a `p.loop` (Task 23) |
| `adaptive/ls_final.py` | plot | - | Label Studio final tracks |
| `adaptive/plot.py` | plot | - | loop timeline |
| `adaptive/policy.py` | task | - | round planning is `audio.uncertainty.interventions` (Task 23); `load_policy` is the run config |
| `adaptive/provenance.py` | drop | - | revision attribution, superseded by runtime provenance (ADR-010) |
| `adaptive/regions.py` | task | C-15 | hysteresis region proposal |
| `adaptive/triage.py` | decision layer | - | gate decisions over P(speech); `dsp_snr_series` is a composition (C-2 then C-9) |
| `adaptive/types.py` | drop | - | internal record shapes, superseded by kernel result types |
| `aggregate.py` | task | - | per-voter presence reading inside the fold (Task 22a) |
| `aggregators.py` | task | C-33 | the fold's aggregator |
| `asr.py` | task | C-8 | word consensus and the asr-axis vote (Task 21) |
| `attribution.py` | task | - | speaker-axis composition measures (Task 21) |
| `axes.py` | pipeline | - | axis declarations: pipeline structure and run config |
| `background_mask.py` | task | C-18, C-37 | background-mask vote and target label sets |
| `calibration.py` | task | C-36 | degradation mapping; profile loading is the merged loader (Task 7) |
| `clustering.py` | task | C-29 | label harmonisation by embedding clusters |
| `compute.py` | pipeline | - | `pipelines/audio_analysis.py` (Task 22b) |
| `contracts.py` | drop | - | the stage-DAG conformance checker, superseded by `graph@2.0` validation |
| `degradation.py` | task | C-36 | scene degradation scores |
| `disagreements.py` | plot | - | a ranked report over the fused axes |
| `embeddings.py` | task | C-30 | window speaker clustering; `calibrate_cosine_uncertainty` is its own task |
| `estimates.py` | drop | - | the round-estimate artifact shape, superseded by the store |
| `floors.py` | task | - | the fold's weight floor: a `data/` value of C-33, not a background level |
| `foreground.py` | task | - | foreground suppression: a composition over `audio.enhance` with an input fallback (Task 22b) |
| `fuse.py` | task | C-33 | the fold and the mask re-derivation |
| `global_summary.py` | task | - | run-level scalar over the fold (Task 22a) |
| `grid.py` | task | - | the grid library function of Task 21 (not a task) |
| `harmonize.py` | task | C-29 | speaker label harmonisation; `harmonize_transcripts` is an asr-axis measure (Task 21) |
| `harvesters.py` | task | C-17 | L1 reads of model outputs (Task 21) |
| `identity_binding.py` | task | C-29, C-32 | label binding and per-speaker presence |
| `influence.py` | task | - | uncertainty-gated weights inside the fold (Task 22a) |
| `invariance.py` | pipeline | - | invariance probes: reruns of a model under perturbations |
| `io.py` | drop | - | parquet writers, superseded by the store |
| `joint.py` | task | C-31 | speaker change series |
| `keys.py` | drop | - | measurement keys, superseded by content keys (ADR-002) |
| `l1_plot.py` | plot | C-2, C-18, C-45 | the evidence figure; its measurement functions are members of C-2, C-18, C-45 |
| `l2_plot.py` | plot | - | round timeline |
| `labelstudio.py` | plot | - | Label Studio bundle |
| `layout.py` | plot | - | run-directory layout |
| `level.py` | task | C-4, C-27 | loudness measures and gains; `clipped_fraction` is C-4 |
| `mask_harvest.py` | task | - | background-mask vote harvest (Task 21) |
| `measurements.py` | drop | - | native-shape storage, superseded by the store |
| `noise_floor.py` | task | C-9, C-48 | band floors (C-9), cross-recording baseline (C-48); stationary-source detection and the recorder floor are their own tasks over C-9 (Task 20b) |
| `occupancy.py` | task | C-28 | speaker occupancy and count posterior |
| `perturbations.py` | pipeline | - | the perturbation set is the pass nested twice (Task 22b) |
| `pii.py` | pipeline | - | a composition over `text.pii_spans` across recognizers (Tasks 22b, 29c) |
| `plot.py` | plot | - | aggregate timeline |
| `quality.py` | task | - | scene-quality harvest (Task 21) |
| `reliability.py` | task | - | perturbation stability weights inside the fold (Task 22a) |
| `resolution.py` | task | - | series resolution conversion: the grid library function of Task 21 |
| `rounds.py` | task | C-34 | round convergence |
| `run_config.py` | drop | - | the run-config loader, superseded by the merged loader (Task 7) |
| `sampler.py` | drop | - | a cached query layer over signals, superseded by the store and the grid library |
| `shapes.py` | drop | - | measurement shapes, superseded by kernel result types |
| `signal.py` | drop | - | the measurement envelope, superseded by runtime provenance |
| `sound_sources.py` | task | C-18 | AudioSet category map and label mass |
| `sources.py` | task | C-3 | background source screening (Task 20b inputs); `spectral_flatness` is C-3 |
| `speaker.py` | task | C-32 | speaker-axis vote and per-speaker tracks |
| `speaker_identity.py` | task | C-28, C-32 | speaker count posterior and per-speaker presence; `build_speaker_identity` is a composition (Task 21) |
| `speech_presence.py` | task | - | speech-presence evidence: the `audio.uncertainty.speech_presence` vote (Task 21) |
| `speech_presence_link.py` | task | C-30 | presence linking (Task 21) and window clusters |
| `stage_context.py` | drop | - | per-pass run environment, superseded by the runtime |
| `stage_io.py` | drop | - | capability-passing I/O, superseded by the runtime |
| `stages.py` | pipeline | - | per-task stages of one pass (Task 22b) |
| `statistics.py` | task | - | confidence, variability and entropy estimators: library functions of Tasks 21, 22a |
| `summary.py` | plot | - | run summary page |
| `support.py` | task | C-35, C-47 | cross-signal corroboration |
| `types.py` | drop | - | workflow dataclasses, superseded by kernel result types |
| `votes.py` | task | - | linking and scene coupling (Task 21) |

### Not migrated and deferred (owner decision 33, 2026-12-12)

**Not migrated: audio_analysis.** Phase 4 Tasks 21 (L1 votes), 22a (the fold), 22b (the analysis pipeline) and 23
(the adaptive loop) are removed. Its members that duplicate a 2.x task or are the workflow's glue are not migrated:
the whole of groups C-28, C-29, C-30, C-32, C-33, C-34, C-35, C-36, C-37 and C-47, and the audio_analysis members of
C-1, C-2, C-3, C-4, C-8, C-11, C-15, C-17, C-18 (`target_labels_for`), C-21, C-23, C-26 and C-48
(`consolidation.md` names each). Every module above classed `pipeline`, `drop`, `plot` or `decision layer`, and every
`task` module not listed next, is not migrated. Its general computations are not lost; they become Phase 5 tasks:

| Phase 5 task | From (audio_analysis at the Task 1 mark) |
|---|---|
| `audio.loudness` (C-27) | `acoustic.lufs_track`; `level.integrated_lufs`, `loudness_range_lu`, `true_peak_dbtp` |
| `audio.normalize_loudness` | `level.normalization_gain_db`, `peak_limited_gain_db`, `apply_gain_db` |
| `audio.noise_floor` (C-9) | `noise_floor.estimate_noise_floor`, `estimate_band_floor_db`, `third_octave_bands`, `estimate_recorder_floor_db`, `detect_stationary_sources` and helpers; `calibration.quantile_bias_correction_db` |
| `audio.speaker_change` (C-31) | `adaptive/identity_repair.change_point_trajectory`, `joint.speaker_change_series` |
| `text.phonemize` | `harvesters.g2p_phonemes`, `normalize_arpabet` |
| `labels.ontology`, AudioSet source categories (C-18) | `sound_sources.py`; `l1_plot.scene_composition` |
| `audio.enhancement_leakage` | `foreground.project_onto`, `suppression_depth_db`, `leakage_margin_db` |

**Deferred: triage.** Phase 4 Tasks 24 Step 1 and 25a-28 are deferred until triage is rebuilt off the updated
triage stack; every triage member in `consolidation.md` is `deferred (triage)`. Tasks 20a and 20b are deferred: their
general members (`fuse_word_streams`, C-9's per-band floor) are Phase 5 tasks.

## Retired task names (Phase 4 Task 1b Step 5)

Every task is namespaced (owner decision 10; metrics by controller ruling, 2026-11-28). A bare name is refused with
`RetiredTask` naming its replacement; no alias serves it and no stored entry under it is read (P-14). Each
replacement is a new task name, so every key changes.

| Retired | Replacement | Version |
|---|---|---|
| `speech_to_text` | `audio.speech_to_text` | 1 |
| `diarize` | `audio.diarize` | 1 |
| `speaker_embeddings` | `audio.embeddings` (package `audio/tasks/embeddings/`) | 1 |
| `pii_spans` | `text.pii_spans` (its profile slice keeps the name `pii_spans`) | 1 |
| `wer`, `der`, `eer`, `span_f1`, `resample_error` | `metrics.wer`, `metrics.der`, `metrics.eer`, `metrics.span_f1`, `metrics.resample_error` | 1 |
| `signal.resample`@1 | `signal.resample`@2 (output `like="series"`; backend `numpy-sinc`@2) | 2 |

## Retired provenance formats

2.x reads only `provenance@3.0` (ADR-010). Two formats are retired, and no converter exists for either (H-R47,
P2-44, P-14).
- 1.x provenance stores (`provenance@1`, including historical `kind` records) remain readable by 1.x (alpha and
  the freeze branch).
- `provenance@2.0` JSONL stores were written by 2.x before ADR-010 was implemented.

Migrating either is re-running the pipeline under 2.x. `ProvStore.read` refuses a file in a run's `prov/` that
declares any format but `provenance@3` with `ProvenanceFormatRefused`, whose message points here.

## Untagged digests in 1.x (H-R20)

The strict form of the tagged-digest data-flow lint (`untagged_digests(..., strict=True)`, deleted in H9e with
R-106), run over every allowlisted module outside `packages/`, reported 28 sites where `json.dumps`, `str`,
`repr` or `format` output reaches a hash call. They are migration debt under ADR-006, not fixed in Phase 1: each
is ported when its module moves (P-39). Line numbers are at `deb84049`. Replacements name the 2.x mechanism:
`identity_digest(<tag>, value)` from `senselab_worker.digest` with a tag registered in `IDENTITY_TAGS` for any
structured value, `file_digest("file@1", path)` for a file as written, `npy_digest("npy@1", array)` for an
array, or a typed identity from `senselab_core.kernel.identity`. There is no public digest of bytes in memory
(H-R36): serialised data is never hashed as a blob. The lint is gone; the table is the list it produced.

An earlier count of 32 included four `dict.update` calls fed by `str()` (`cohort_stage.py:317`,
`recording_vectors.py:1144`, `speaker_vectors.py:479`, `reproduce/source.py:830`). The guard now counts
`.update` only on a receiver a hash constructor made, so they are no longer reported and have no row.

| Site | Function | What it keys | 2.x replacement |
|---|---|---|---|
| `scripts/free_speech_review_page.py:496` | `finding_key` | review-page finding id from stem, categories and extent (`sha1` of a pipe-joined string) | `identity_digest` over `[stem, categories, start, end]` under a registered review-finding tag |
| `scripts/verify_grid_unification.py:232` | `check` | printed fingerprint of word texts and confidences, a diagnostic only | `identity_digest` over the same mapping, or drop: it keys nothing |
| `src/senselab/audio/workflows/audio_analysis/adaptive/policy.py:62` | `load_policy` | `policy_hash` of the merged adaptive policy | `identity_digest` under a registered policy tag; the policy becomes a `Frozen` config with `canonical_digest()` |
| `src/senselab/audio/workflows/audio_analysis/run_config.py:301` | `load_run_config` | `config_hash` of the merged run config (`default=str` stringifies non-JSON values) | `ExecutionContext` config field digested by `identity_digest("context@3", …)`; non-JSON values refused, not stringified |
| `src/senselab/audio/workflows/triage/cohort_stage.py:144` | `_digest` | cohort-stage parameter and input digests (`default=str`) | `identity_digest` under a registered cohort tag; the stage's key becomes a `LogicalKey` |
| `src/senselab/audio/workflows/triage/cohort_stage.py:1715` | `write_quantile_artefact` | sha256 of the artefact file's bytes, written as indented `json.dumps` | key it by `identity_digest` over the record, or hash the written file with `file_digest` |
| `src/senselab/audio/workflows/triage/config.py:203` | `load_triage_config` | `config_hash` of the merged triage config (`default=str`) | as `load_run_config`: one config identity through `identity_digest("context@3", …)` |
| `src/senselab/audio/workflows/triage/review_page/page.py:259` | `index_of` | review-page build id over the page index (`default=str`) | `identity_digest` under a registered review-page tag |
| `src/senselab/audio/workflows/triage/task_audio.py:293` | `cut_key` | cache key of a task-audio cut: input digest, definition, sample range, extras (`default=str`) | `LogicalKey` of the cut node, digested by `identity_digest("logical-key@3", …)` |
| `src/senselab/audio/workflows/triage/task_squim.py:322` | `measure_key` | cache key of a SQUIM measurement: input, extent, windows, weights | `LogicalKey` with the weights as a `ModelIdentity` (`weights@3`) |
| `src/senselab/utils/reproduce/build.py:663` | `build_config_sha256` | key of an sdist build configuration | `identity_digest` under a registered reproduce-build tag |
| `src/senselab/utils/reproduce/env.py:191` | `env_key` | key of a reproduce environment spec | `identity_digest` under a registered reproduce-env tag |
| `src/senselab/utils/reproduce/env.py:263` | `_write_json` | sha256 of a JSON marker file as written (indented `json.dumps`) | write JCS and hash the bytes with `sha256_bytes` |
| `src/senselab/utils/reproduce/env.py:420` | `checks_digest` | digest of the venv checks (`pip_check_expected`, `smoke_imports`) | `identity_digest` under the reproduce-env tag |
| `src/senselab/utils/reproduce/env.py:490` | `kernels_sha256` | digest of an installed kernel tree's listing | a content root over the tree (`content-root@2`) |
| `src/senselab/utils/reproduce/run.py:1736` | `_r_env` | recorded sha of the R session environment | `identity_digest` under a registered run-env tag |
| `src/senselab/utils/reproduce/run.py:2219` | `_record` | `argv_sha` of a step's argument vector in provenance | `identity_digest` under the run tag |
| `src/senselab/utils/reproduce/sandbox.py:413` | `_sha` | sha of a sandbox environment mapping | `identity_digest` under the run-env tag |
| `src/senselab/utils/reproduce/source.py:345` | `patch_set_sha256` | digest of a patch set | `identity_digest` under a registered patch-set tag |
| `src/senselab/utils/subprocess_venv.py:262` | `venv_environment` | `dependencies_digest` over a venv's full distribution listing | done (Task 9a1): `identity_digest("wheel-set@1", …)` as `EnvHandle.wheel_set` in `runtime/envs.py` |
| `src/senselab/utils/tasks/cached_inference.py:353` | `audio_signature` | audio identity: `str(sampling_rate)` into a hash update | `ContentIdentity` of the audio (`audio@4` over the canonical `.npy`, the rate and the channels; `@4` adds the channels, R-181) |
| `src/senselab/utils/tasks/cached_inference.py:355` | `audio_signature` | audio identity: `str(shape)` into the same hash | as the row above: one `audio@4` identity |
| `src/senselab/utils/uv_tools.py:88` | `requirements_sha256` | digest of a requirements set with its header fields | not ported in Task 9a1 (moved and removed); the lock header's tagged digest is Task 9a2's |
| `src/senselab/utils/venv_worker.py:116` | `_digest` | short digest of a worker call payload (`default=str`) | the worker wire's canonical form: `identity_digest("value@2", …)` with non-JSON values refused |
| `src/senselab/utils/vllm_server.py:476` | `_path_label` | path digest shown in an error message instead of the name, a label only | a label, not a key: `identity_digest` under a registered label tag, or `sha256_bytes` of the path's UTF-8 |
| `src/senselab/utils/vllm_server.py:527` | `content_part` | digest of the media directory shown in an error message, a label only | as the row above |
| `src/senselab/utils/work_pool.py:286` | `Item.payload_digest` | idempotence key of a work-pool item | done (Phase 3 Task 13, replaced): a queue item is named by the fragment digest, `identity_digest("plan-fragment@1", …)` of its `plan-fragment@1.0` JSON form, in `runtime/execution/queue.py` |
| `src/senselab/utils/work_pool.py:1315` | `pool_tag` | eight-hex pool name in Slurm job names, from the resolved root path | done (Phase 3 Task 13, replaced): a queue's directory is the label digest of its name, `identity_digest("label@1", …)`, in `runtime/execution/queue.py` |

## Name-based digests in 1.x (H9e, H-R36)

These 1.x sites compute a name-based digest outside the digest module. They are migration debt like the
rows above and are replaced when their module moves. Once `src/` is restored (D-6) they carry no `# noqa`
mark, since 2.x does not lint `src/`.

| Site | Name | What it is | 2.x replacement |
|---|---|---|---|
| `src/senselab/audio/data_structures/audio.py:187` | `uuid.uuid3` | `Audio.generate_id`, a name-based UUID of `str(self.waveform)` (a truncated tensor repr) and the rate | `identity_digest` over the content identity (`audio@4`, which covers the channels since R-181) |
| `src/senselab/video/data_structures/video.py:201-202` | `uuid.uuid3` | `Video.generate_id`, a name-based UUID of `str(self.frames)`, the frame rate and the audio id | a registered identity over the frames' `npy_digest` |
| `src/senselab/utils/constants.py:5` | `uuid.uuid3` | `SENSELAB_NAMESPACE`, the namespace of the two ids above | removed with them |

## Retired wire formats

2.x reads the signal wire formats `recording@2`, `audio@2` and `regular-group@2` (written `@2.1`, ADR-006). Their `@1`
forms, whose source stamps carry no chunk digests, are retired with no converter (P2-44): `from_wire_form` refuses
them with `WireFormatRetired`. Migrating a value is re-reading its source file (`open_audio`) or recomputing it; a
stored output in an `@1` form is recomputed after its store entry is removed (Phase 2 Task 11b).

`metric@1` is retired likewise (Phase 3 Task 3): `Metric` of `metric@2` carries the numerator and denominator of its
ratio. A stored metric output is recomputed. A `benchmark-result@1` `result.json` is refused with
`BenchmarkResultRetired`; the suite is run again to write `benchmark-result@2`.

`transcript@1` is retired likewise (Phase 3 Task 4a): `Transcript` of `transcript@2` declares the extent its spans lie
within. A stored transcript output is recomputed; a hand-built timed transcript gains an `extent`.

`transcript@2`, `intervals@1` and `events@1` are retired likewise (Phase 4 Task 4b-4): `transcript@3`, `intervals@2` and
`events@2` carry `time_step_ns`, the step of the model grid their times lie on. `intervals@2` is retired likewise (Phase 4
Task 11c): `intervals@3` adds optional value columns (`values`, `value_names`, `value_units`). A stored output is
recomputed; a hand-built value states the resolution its times were written at (1 ns for times rounded from seconds) and
gains `values` only if it measures the spans.

- `pii-review-vllm` lock (1.x `redaction_review_vllm`): not ported; superseded by `Env.server("vllm-server")` (Task 17b).

## Retired store formats

2.x reads `result@2` and `execution-context@4` store members, any minor, under `store@6/` (Task 20R-S2). `result@1`,
`execution-context@1` and `execution-context@2` are retired with no converter (P2-44; `@2` by Phase 2 Task 34d, whose
`@3` adds the env license): a store read of a retired context raises `StoreFormatRetired`, naming the member, and
leaves the entry in place. A `STORE_DIR` major holds one member format pair (ADR-006 amendment 2026-11-08), so a
retired `result.json` beside a current `context.json` is corruption: set aside and recomputed. Migrating it is removing the entry and recomputing it under this version. An entry written in a later major, or
a later minor whose context carries fields this version does not know, is another version's: it is skipped, never
quarantined (Phase 2 Task 34a).

`execution-context@3.1` (Phase 3 Task 20R-S1) writes `host` as a host token, not a name; the shape is `3.0`'s. A 3.0
member is read as written, its name left in place and not rewritten; a 3.0 reader reads a 3.1 member. Provenance
documents already written keep their `senselab:context` records as they were. No converter. A run directory's
`manifest.json`, `inputs.json` and `placements/` moved under `private/`; a run written before it is re-run.
`placement@2.0` and `plan-fragment@3.0` drop `NodePlacement.env_root`; a run's placements and queue items written
under `@1.0`/`@2.0` are not read, and a run with such items is re-run. The pydra work directory, Slurm worker logs and
a run's own profile file moved under `<run>/private/`.

## Records carry the torch build (Phase 3 Task 20R-S2, 2026-11-08)

`execution-context@3` and `store@5` are not read: 2.x reads `result@2` and `execution-context@4` members under
`store@6/`. `ExecutionContext.driver["torch_index"]` (a URL) is replaced by `driver["torch_build"]`; the fingerprint is
`context@5`. No converter, shim or dual read (owner, 2026-11-08, nothing released for 2.x). Recomputing under this
version migrates; an old `store@5/` tree can be deleted.
