# senselab 2.x: working state

Read this first when resuming. Update it at the end of every work session, and whenever a phase,
task or decision changes state. Newest log entries go first.

## Branches and PRs

| What | Where |
|---|---|
| Integration branch | `2.x`. All 2.x work merges here, never into `alpha` (owner item 30). It carries the 2.x workflows (`2x-tests.yaml`, `2x-docs-preview.yaml`). |
| Spec (current) | `2x/phase-4-spec` → `2.x` (P-27), draft PR #663 (the Phase 4 plan). Every spec change is made here: ADRs, principles, design, plans, registers, rulings, reviews and this file. Phase 3 used `2x/phase-3-spec`; Phase 1 used `senselab-2x-api` (PR #617). |
| Code (current) | `2x/phase-4`, cut from `2.x` once the pydra repin (#662) merges (Phase 4 Task 0) → `2.x`. Code and tests only. Phase 3 used `2x/phase-3`; Phase 1 used `2x/phase-1` (PR #619). `2x/alpha-stack-ref` holds the provisional 1.x triage reference `T` and is never merged (Phase 4 Task 1). |
| 2.x workflows | merged: #620 (on `alpha`, 1.x and 2.x workflows separated) and #621 (on `2.x`). Previews are at `sensein.group/senselab/2x/pr-<N>/`. |
| 1.x | developed on `alpha`; freeze branch `freeze-1x-2026-10-30` → `19834fdd` (= `1.4.0-alpha.11`). |
| pydra | senselab pins `integration/senselab-r4` @`bfdcfcdc` (r3 @`d8fdeaa5` plus nipype/pydra#1121, `Verdict.REPLACE`; before r3: `integration/senselab` @`79227e32`); worktree `${SOFTWARE_ROOT}/nipype/pydra-ext`. The original proposal branch `enh/execution-extensions` → draft nipype/pydra#891 is superseded by the integration branches. |

## Where the records are (this directory)

- **Owner's words:** [`owner-requests.md`](owner-requests.md), verbatim, items 1..38. The authority.
- **Owner decisions:** [`decisions-2026-11-01.md`](decisions-2026-11-01.md), D-1..D-7 and the items that
  follow from them without a further choice.
- **Controller rulings:** [`rulings.md`](rulings.md), R1..R42 and H-R1..H-R57 with their status. They are
  not design authority; a ruling that changes a decision is in force only through an ADR amendment
  (ADR-000).
- **Reviews:** [`reviews/full-review-2026-11-01/`](reviews/full-review-2026-11-01/) (five reviews and
  `consolidated.md`), [`reviews/phase1-adversarial.md`](reviews/phase1-adversarial.md) (A-1..A-39),
  [`reviews/phase1-reattack/`](reviews/phase1-reattack/) (X*-n). Register rows R-n are in
  [`review-register.md`](review-register.md).
- **Rules:** `principles.md` (P-1..P-41), `engineering.md` (standards, checklist, roster, P-27..P-35,
  P-39, P-40).
- **What to build:** `design.md`, `adr/` (ADR-001..010), `execution.md`, `testing.md`, `docs.md`,
  `wire-protocol.md`.
- **Plans:** `plans/phase-1.md`, `plans/phase-1-hardening.md`, `plans/phase-2.md`, `plans/phase-3.md`,
  `plans/phase-4.md` (draft, on `2x/phase-4-spec`).
- **Migration:** `migration-ledger.md`, a mark per 1.x area (P-39) and the triage classification.
- The controller's working notes under `.superpowers/` in the code worktree are git-excluded scratch.
  Nothing here cites them; anything a later session needs is in the files above.

## Decisions (2026-11-01)

The owner accepted the full review's recommendations ("accept recommendations and move specs to the docs
PR - clarify the decisions"):

- **D-1** Guards and gates cut back to the design: keep the import-linter contracts, the identifier check,
  the fixture budget (256 KB per file, 2 MB total) and the workflow-expression guard; delete the
  spelling-based bypass lints, `moved_modules_test.py` and tests that only make other tests exist; review and
  compact during development, no model in CI (owner item 39).
- **D-2** Locks are leases by rename and `O_EXCL` (ADR-003); revert the `flock`/heartbeat/takeover protocol
  and the 1.x-only lock modes; keep H9b's path safety.
- **D-3** Canonical text is NFC except text with code points unassigned in Unicode 13.0, for portability
  across interpreters (ADR-006).
- **D-4** ADR-010: an activity's `@id` is the execution; the plan link waits for Phase 3; Phase 2
  implements ADR-010, including the removal of the 1.x token families and export redaction.
- **D-5** The release gate checks version grammar, exact sibling pins and build-and-install from `dist/`
  until the first 2.x release.
- **D-6** `src/` is restored to the freeze commit and then merged with `alpha`; 2.x never edits `src/`.
- **D-7** Design in #617, code in #619; ADRs change only by dated amendments; no spec cites the ledger.

## Status

| Phase | State |
|---|---|
| Design | accepted 2026-10-30; amended 2026-10-31 and 2026-11-01 in #617 |
| 0: freeze marker | done |
| 1: kernel, worker runtime, identity, store, data fetch | T0–T15a done. Hardening done: H1–H8 (H8a–c), the H9 series (H9a–f, H9-compat, H9-collect, H9-cleanup, H9-ci), H10, **H11a** and **H11b** (including fix round 1). 2.x CI first fully green at `97b617c5`; Linux CI green after D-2 fix round 1 (`b76681a9`). Full review done 2026-11-01; its decisions are applied. **Phase 1 done 2026-11-01** at `195406b7`: CI green, exit adversarial round fixed (R-135..R-159), ORCD full packages suite and release gate green, cross-node NFS lock checks (a)-(f) pass. |
| 2: tasks, backends, benchmarks, parity, ADR-010 | **done 2026-11-03** at `79b417a8`, except the pydra gate prerequisite K2, which was not delivered and moves to Phase 3 Task 0 (P3-1) (`2x/phase-2`): CI green; exit adversarial round fixed (R-168..R-195, groups A–E); ORCD verify A–D agree (equivalence classes from runs p2cmd-27735057, p2cmd-27735059); parity at `75a1c65c` 8 passed, 9 skipped (jobs 27748712..27748718), CrisperWhisper ct2 against transformers within 4e-6 on cpu and 4e-4 on H100 float16 |
| 3: plans and executors | **done 2026-11-14** at `f37f1ae4` (`2x/phase-3`; ORCD evidence at `3c3dfced`, which differs by a tests-only diff, see `reviews/phase3-exit-evidence.md`): plan `plans/phase-3.md` (41 tasks); Task 0 gate passed 2026-11-03 at pydra `0c1bbcd9`, Route A (`reviews/phase3-gate/evidence.md`; CI 41606617714, ORCD 27757266); CI green at the head (run 43505114802); full matrix (3.10 worker floor, 3.11-3.14, core-only, lean, pydra, limits, licenses, source digests, pre-commit) 43566375276; exit adversarial round (Task 23, R-273..R-297) fixed by Task 24 (T24-1..T24-12, merge heads `7b56922d`..`3c3dfced`, then the Python 3.11 test fix) with every minor scheduled in `review-register.md`; ORCD exit evidence at the one head Steps 2 (29047611), 3 (29047612), 4 start, resume and provenance (29047613, 29047616, 29055900), 5 CPU, GPU and cross-node (29053174, 29047615, 29047619) and 6 (29049402) all pass at product `3c3dfced` (`reviews/phase3-exit-evidence.md`). The T24-7 I-5 residual (an unresolved unit is not fit-checked) was decided by the controller and confirmed by the owner on 2026-11-14. |
| 4–5 | not started |
| pydra PRs (A0…K2) | Phase 2 prerequisites (D1, G1, K1, A1, F1, F2, E1a, E1b) merged into `enh/execution-extensions` and closed; CI speed #902 open for review; workflow-cache fix #903. #891 carries the branch to `main` as a draft |

## Next actions, in order

Done on 2026-11-01: specs merged into `2x/phase-1` (`d90b5057`); **D-6** `src/` = `alpha` (`ffdf06e6`,
merge `a2be7b27`); **D-1** guard layer cut (`f7026f54`; the CI prose review of `b2db96be` was removed per owner item 39); **D-5** release gate trimmed (`a3ea1894`); **D-2** locks are leases by rename and `O_EXCL` (`5a325c29..12853f8b`; ADR-003 amended to
match what was built), plus **fix round 1** (`b76681a9`): a holder is identified by its uuid token and a judged lease by device, inode and mtime, because ext4 reuses inode numbers at once; Linux CI green; the D-1 fixture budget numbers (256 KB per file, 2 MB total) now live in
`scripts/data/fixture_budget.yaml` with their derivations.

1. **H-R49, done:** **H11a** (`fb1e774d`, `117a8641`, `621ad187`, `d574fe8e`, `7157ba7e`): regressions renamed by
   invariant and folded into component test files, no review ids in tests, default tier `logic`, PRs run
   logic + contract, limits on the `limits` label or nightly, use cases nightly only (H-R54), wall-clock
   checks in `limits`. **H11b** (`80b3aef4..e47860c2`, `05369e68`, `c21d424f`, `7bf9f7e9`, `a0d6b949`) and its
   **fix round 1** (`5db856fa`): internal monkeypatches replaced by seams (`Resolver`, `ResultStore(equivalence=)`,
   `WorkerClient` constructor arguments) and faults injected at the `os` boundary; the only substitutions of
   senselab internals are `to_wire` and `_wait_exit` in a spawned child, and an AST guard
   (`tests/lint/internal_patches_test.py`) enforces it (`testing.md` section 3). Policy checks as
   `scripts/check_*.py` remain for the rest of the forbidden list.
2. **Follows items done 2026-11-01** (commits on `2x/phase-1`, code PR #619):
   - **F1** `7e179167..e363dc87`: portable model identity (`logical-key@4`), `ResultStore.get` applies
     `DEFAULT_REUSE_POLICY`, equivalence classes as data with a derivation, one transient classifier
     (`faults.is_transient`) and `RetryPolicy` from data (`SENSELAB_HF_MAX_RETRIES` gone).
   - **F2** (senselab `ef205267`, pydra-ext `010bdf98`): environment recorded not keyed; K2 added; owners for
     the pydra PRs in design section 6.2.
   - **F3** `56563623..2cd31918`: H-R56 (`logical-key@5`, `execution-context@2.0`, `model_source`); audio
     decoding, stamping and the memo moved to `runtime/audio_io.py` under the `kernel-does-no-io` contract;
     the classifier reads `response.status_code` from any HTTP client.
   - **F4** `409c0789`: every 2.x CI job installs with `uv sync --locked` except `worker-floor`; the
     equivalence table loads in the runtime (`runtime/data/equivalence.yaml`); `importlib` is forbidden in
     the kernel; `huggingface-hub` bounded `>=1.3,<3`.

   **Gates and parked items, done:** the engineering and license gates, including the locked 3.10 floor
   (`73931a6d..ab402590`), F1 to F4, and the parked items (all in `review-register.md`).

   **Follows still open** are rows in `review-register.md`, not text here: `model_source` R-110, lease renewal R-111,
   verify sampling R-112, the nightly workflow on `alpha` R-113, the clock re-binding R-114, the source-digest CI
   check R-115, per-task licences and taint R-116, the P-40 roster and worktree isolation R-117, whole-file
   hashing R-109.
   Parked items: all in review-register.md (R-110..R-134); none live only in the ledger.
3. **Phase 1 exit**, remaining steps in order (`plans/phase-1.md` Task 15, as amended; final review of
   `82a986e1`):
   1. X1 code fixes: done.
   2. CI green at the final head: done, `195406b7` (2026-11-01).
   3. Docs fixes: done.
   4. ORCD at `195406b7`: done. Packages 3023 passed, 4 skipped; release gate 17 passed; cross-node NFS lock
      checks (a)-(f) pass on 3 nodes, NFS 4.2 (jobs 27543616, 27543968, 27545193). (c) forces the lost-reply path by
      injection, (d) passes within a tolerance, (f) plants the unreadable lease as the same user. `src/tests` is not
      run in the 2.x environment: the root is a metadata umbrella and `src/` equals `origin/alpha`, whose CI covers it.
   5. The Task 15 adversarial round with a duplicate-finding pass (P-37): done against `c54e9712`
      (`reviews/exit-adversarial-2026-11-01/`, R-135..R-159); 11 high/medium findings fixed and reviewed
      (`c294151c..195406b7`).
   6. Resolve or schedule every register finding: done; every open row names an owner.
   7. Mark Phase 1 done, merge #617 into `2.x`, and retarget #619: done 2026-11-01 (owner: "do 2").
4. **Phase 2:** ADR-010 (PROV-O JSON-LD store, `senselab:` vocabulary, token-family removal, export
   redaction) and the benchmark harness with its data manifest and smoke suite, alongside the tasks and
   backends of design §6.2. Plan: [`plans/phase-2.md`](plans/phase-2.md) (Tasks 0–34); its planner rulings
   P2-1..P2-32 await owner review.

## How to resume

1. In the spec checkout, `git pull`. Read this file, then `decisions-2026-11-01.md`, then
   `principles.md` and `engineering.md` (roster and checklist).
2. Code work happens on the current code branch above; spec changes happen on the current spec branch.
3. Check 1.x drift: `git fetch origin alpha && git log 19834fdd..origin/alpha --oneline -- src scripts tutorials`.
4. PR state: `gh pr list --base 2.x`; 2.x CI runs on every `2x/**` branch.
5. Brief every delegated task as `engineering.md` requires; file-modifying agents use worktree isolation.

## Log

- **2026-12-19 (Phase 4 Task 17b):** the `sepformer` segment follows a memory budget, on `2x/phase-4-task-17b` (from `ca956aaaa`): backend params `memory_budget_gb` (default 2 GB above the loaded model, a segment of 9.13 s) and `segment_s`, refused together; the segment is the longest whose modelled peak, `a s + b s^2` GB fitted by `fit_envelope` (least relative slack, an upper envelope) from the peaks in `data/sepformer_memory.py` (macOS CPU 1 to 30 s, H100 CUDA and Linux CPU 5 to 60 s, GB = 1e9 bytes), fits, at most SepFormer's own limit of 156 s (its inter-chunk position table, 2500 positions). Backend version 2; derivations and R-362 updated; the ORCD step measures the CUDA peak at 5 to 60 s and the parity at the default and at a splitting budget.

- **2026-12-16 (Phase 4 Task 19b):** voice activity as a pipeline on `2x/phase-4-task-19b` (PR 718, from `5f689e970`): `pipelines/voice_activity.py`, `build(config)`, is `audio.diarize` then `signal.spans` with `op="union"`, an `Audio` in and the `Intervals` of the times any speaker is heard out, every row labelled `voice` (`signal.spans`@2 gained a `label` param for the four operations that keep the first row's label; `min_duration` refuses it). It has no `strategy` parameter and no task of its own: the energy composition is not migrated (owner decision 33). The run config's `pipelines.voice_activity.model` names the diarization model; with none it is the catalogue default, 1.x's `model=None`. `detect_voice_activity` is ported, parity against 1.x at alpha `c4bb902b` on three LibriSpeech recordings (one of two speakers back to back, two of two speakers overlapped by 1 s), cpu: 1.x returned 3, 7 and 7 segments, the pipeline 3, 6 and 6 intervals (the union merged on both overlapped recordings), boundaries 0 ns apart; beside `audio.diarize` on the same recordings the nested diarize job is a cache hit (`finished` three times, `cache_hit` three times). The gaps of the back-to-back recording are LibriSpeech's own edge silence, not pyannote's. The group C-11 stays open for the Phase 5 QC member. R-376 is the owner's. `benchmarks/exit/orcd/step-voice-activity.sh` is written and not submitted (cuda parity).

- **2026-12-16 (Phase 4 Task 19):** Qwen3-ASR and `audio.align` on `2x/phase-4-task-19` (PR 717, from `5f689e970`): `qwen-asr`, a backend of `audio.speech_to_text`, runs Qwen3-ASR-1.7B and `drivendata/pasketti-word` (the child-speech fine-tune, a catalogue model of the same backend) through the `qwen_asr` library in the new locked `qwen-asr` env, loading the pinned Qwen3 forced aligner beside it for `word` and `segment` times on an 80 ms grid (`none` loads no aligner and answers one untimed segment). `audio.align` is a new task (`Audio` and `Transcript` to a `Transcript` of words, `language` an ISO 639-1 code, none is English): `qwen-aligner` (Qwen3-ForcedAligner, 10 languages, up to 180 s), `mms` (MMS-1B-All, one adapter per language pinned by commit, 28 languages, up to 60 s, host env, CC-BY-NC-4.0) and `pasketti-phonetic` (`drivendata/pasketti-phonetic`, IPA words and phones on the 20 ms grid its convolution strides give, float32 only, up to 30 s, English). Span limits come from measured memory under a budget of 4 GB above the weights. Every model loads from a snapshot at its commit with a dated card-field license record (none of the five repositories ships a license file; R-371). Ported members `transcribe_qwen` and `align_words_mms_fa` (on the Hugging Face MMS route: R-373); the speech-to-text and alignment items are R-371 to R-375. Local env and usecase tiers (this Mac, cpu): `qwen-asr` 4, `qwen-aligner` 2, `mms` 3 and `pasketti-phonetic` 3 env and limits tests pass; parity against 1.x at alpha `c4bb902b` on three LibriSpeech utterances of 8, 9 and 17 words: Qwen3-ASR and `pasketti-word` texts equal (word error rate 0.0) with word boundaries 0.0 frames from 1.x, the Qwen3 aligner 0.0 frames, MMS 0.6 frames; `pasketti-phonetic` hears 8, 9 and 17 words for the same utterances, its first word starting at frame 0 each time; the generated batch-invariance cases pass on cpu for all four backends (up to 64 items; `qwen-asr` 2 377 s). cuda evidence is owed to ORCD (`benchmarks/exit/orcd/step-align.sh`, not submitted). Decisions for the owner: R-371 (licenses, the GPL-3.0-only `soynlp` of one isolated env), R-372 (no vLLM engine), R-373 (the MMS route), R-374 (what of 1.x's Qwen route is not carried), R-375 (what `audio.align` reads of its transcript). Review pending. Fix round 1 (review of 2026-12-16): `pasketti-phonetic` decodes a segment among 0.5 s of real context (noise of rms 1e-4 past the recording's ends), discards the margins' frames and leaves a word touching the segment's edge frames without a span (first starts and last ends within 6 frames of MMS with silence added or cut; 79 and 28 before); a segment that cannot be placed keeps its words with no span and the item fails only when none is placed or a spanless segment is too long; `qwen-asr` runs one chunk at a time, finds a cut-off in every row of every call and takes at most 120 s; `align_words_mms_fa` is open again, owner Phase 5. Fix round 2 (re-review of 2026-12-16): one rule in `common.serve` for the three backends (a segment is decoded among 0.5 s of audio, a word reaching into that context or across the segment's edge has no span, one wholly in it is dropped: on spans cut inside the first words of `6930-75918-0000` every cut word has none and the rest are within 1, 6 and 4 frames of MMS for `mms`, `qwen-aligner` and `pasketti-phonetic`; `pasketti-phonetic`'s first and last word of a recording have none); the reason a segment was not placed is an `unplaced` event (`run-event@9.0`, `senselab-vocab@2.3`, `notes` beside a worker's outputs), replacing the private `_diagnostics` output. Fix rounds 3 and 4: notes are a sibling of a result's outputs; a forced aligner keeps the words the audio puts outside its segment with no span; a word of no length and its boundary neighbours have no span, in `audio.align` and `qwen-asr`.

- **2026-12-15 (Phase 4 Task 18):** the NeMo stack on `2x/phase-4-task-18` (PR 715, from `25cb8f90f`): `sortformer`, a backend of `audio.diarize`, restores NVIDIA's Sortformer from its `.nemo` file at the pinned commit and returns overlapping speaker turns on the model's 80 ms frame (up to four speakers; its `supports` leaves `num_speakers`, `min_speakers` and `max_speakers` at none); `canary-qwen`, a backend of `audio.speech_to_text`, loads Canary-Qwen 2.5B with its tokenizer and language-model config fetched at a pinned commit (`Qwen/Qwen3-1.7B`, a catalogue entry with no task) and the hub closed, and returns one untimed segment at every `timestamps` level, at most 40 s, English, failing an item whose answer is cut off at `max_new_tokens`. Both run in the one new `nemo` env (NeMo 3.0.0, torch 2.8; 1.x had two) whose lock holds no quarantined `lightning` release. Licenses: Sortformer CC-BY-NC-4.0, Canary-Qwen `CC-BY-4.0 AND Apache-2.0`, three env-lock packages recorded by hand (R-369, R-370). Ported members `diarize_sortformer` and `transcribe_canary_qwen`; the speaker-turn and transcript wire builders are shared modules. Local env and usecase tiers (this Mac, cpu): 5 and 3 env, limits and real-weights tests pass; parity against 1.x at alpha `c4bb902b` on three LibriSpeech utterances gives a diarization error rate of 0.0 and a word error rate of 0.0; both generated batch-invariance cases pass on cpu. cuda evidence is owed to ORCD (`benchmarks/exit/orcd/step-nemo.sh`, not submitted). Decisions for the owner: R-367 (an item over 40 s is refused, not cut at pauses), R-368 (untimed text at the default `timestamps`), R-369 (licenses), R-370 (policy sets).

- **2026-12-15 (Phase 4 Task 17):** `audio.enhance` and `audio.scene_quality` on `2x/phase-4-task-17` (PR 713, from `100c177be`): `audio.enhance` returns the `enhanced` `Audio` in the input's rate, length and clock; the `sepformer` backend runs SpeechBrain's SepFormer WHAM! 16 kHz enhancement model in the `speechbrain` env (no new lock), cutting an item longer than `segment_s` (60 s) into segments enhanced alone and joined, limiting the output to the input's peak and returning silence for input under `silence_peak` (1.x's behaviour); `audio.scene_quality` returns an `Intervals` row per model frame with `vad`, `snr` and `c50`, from `pyannote/brouhaha` in a new locked env (`brouhaha`: Python 3.11, torch 2.2.2, the `brouhaha-vad` commit `9132cbe62a`). `enhance_audios` is ported on its SepFormer route; `enhance_audios_spectral_mask` is a new open member, owner Phase 5 (R-362); `residual` is not declared. The two speechbrain workers share `pinned_speechbrain.py`. R-361 (Brouhaha's `openrail` license) and R-362 are the owner's. `benchmarks/exit/orcd/step-enhance.sh` carries the ORCD run (env tests, two parity tests on cpu and cuda against 1.x at alpha `c4bb902b`, two batch-invariance cases); ORCD was unreachable, so the env and usecase tiers ran on a 32 GB Mac with the memory watched, and the GPU evidence is owed. Review pending.

- **2026-12-15 (Phase 4 Task 16):** `audio.classify` and `labels.membership` on `2x/phase-4-task-16` (PR 712, from `43d60d0a8`): `audio.classify` scores each window of mono 16 kHz speech as an `Intervals` row per window and a column per label (`win_length_s`, `hop_length_s`; windows are `signal.windows` with `tail="pin"`); the `transformers` backend (host) serves the AST AudioSet model and the SUPERB emotion model, each window scored alone, and refuses a window past the model's input; the `yamnet` backend (new isolated TensorFlow env lock) scores YAMNet's own frames; `labels.membership` (`labels/tasks/membership.py`) keeps the top `top_k` labels, never rerunning the model. `senselab.labels` is a new namespace. C-6 and C-17 stay open for their Phase 5 and deferred members; R-359 (YAMNet weights are a third party's hub copy of the TF Hub archive; member files checked by sha256; provisional) and R-360 (`classify_emotions` split: standard head ported, three routes open for Phase 5; resolved). Fix round 1 (PR 712, merge of `6638ca4c6`): parity reference alpha `c4bb902b`; a model's `max_input` in the catalogue, windows of it by default and a plan-time refusal above it (`TaskSpec.bounded_by_input`); the golden scripts share `benchmarks/golden_1x.py`. `benchmarks/exit/orcd/step-classify.sh` carries the ORCD run (env tests, five parity tests against 1.x at the pool mark, three generated batch-invariance cases); ORCD was unreachable, so nothing was submitted.

- **2026-12-19 (Phase 4 Task 20c):** `audio.speaker_enrollment`, `audio.speaker_similarity`, `audio.embedding_mean` and `audio.embedding_centre` on `2x/phase-4-task-20c` (PR 728, from `1d71801b1`). Enrolment pools a `list[Embedding]` of one space into one unit `Embedding` (`aggregate` `spherical_mean`, `trimmed_mean` or `medoid`, `trim_fraction`, `reject_contamination` off by default), runs `over=` a grouping key and reruns no model; similarity scores two embeddings by cosine as one scored `Annotation` with no params; centring is a mean of a pool and an embedding less a centre, whose output space names the centre (owner, 2026-12-19). C-19 is closed (the open ceiling is 32); C-10 stays open for its deferred triage members. Parity against alpha `c4bb902b` on ORCD (`306db9dba`, job 33843194, 181 passed, 15 skipped): 1.x's window vectors pooled equal its centroids (max abs 0), end to end max abs 1.0e-3, verification max abs 9.7e-8 over 36 pairs, centred cosine through the composition 1.0e-7, contamination rejected 13 windows dropped with max abs 0, and the windowed enrolment pipeline on real weights reads each participant's windows flat and in order. Open: `reject_contamination` merged with size ranking, off by default (controller ruling 2026-12-20; the owner asked for a port, and the exact 1.x `(file_balanced_share, window_share)` ranking needs a kernel feature); the 1.x ranking is deferred to R-381; the `exempt_prefixes` budget edit is reverted after PR 733.
- **2026-12-19 (Phase 4 Task 14b, fix round 2):** the `memory_bytes` backend param is removed (it split the call identity for no change in output under the 180 s cap); the limit is the profile's `default_pass_bytes` and the longest measured length, and the fault says when the measured range binds. The default wav2vec2 one-vector call is now length-bound at 180 s. What is owed is R-378.
- **2026-12-17 (Phase 4 Task 14b):** owner decision, one vector by default with all layers as an option. `audio.embeddings`@2 takes `layers` (`output`, `all`) and `pool` (`mean`, `none`); a non-default choice is a `LayerEmbeddings` (`layer-embeddings@1.0`) on a new port `layer_embeddings`, the unused port `Absent`; `speechbrain` supports the default alone (plan-time `UnsupportedParams`), `transformers` gives all four. `extract_ssl_embeddings` ported (R-358); `all_layers_limit` per model measured under a 4 GiB per-worker budget (wav2vec2-base 90 s, whisper-large-v3 180 s). PR on `2x/phase-4-task-14b` from `ca956aaaa`; Evidence: local CPU run at 44ca718b9 (extract_ssl_embeddings parity: wav2vec2-base max abs difference 0 over all 13 layers, whisper-large-v3 1.4e-4 at layer 32 of 33, float32 against float32); ORCD job 33719612 (H100, at 44ca718b9) failed two tests: Whisper's 210 s limit peaked at 4120 MiB on its CPU, so the limit is 180 s, and the wav2vec2-base all-layers parity on cuda. Job 33723261 (7e81c8c00) then showed that parity failing by layer (max abs difference 1e-3 at layer 0 growing to 0.14 at layer 10 of 12 against the 0.1 bound; the Whisper cuda all-layers parity passes at 5e-2; CPU parity is exact), the cause is TF32: 1.x's speechbrain turns it on for the process, so the golden was a TF32 reference. Round 1: the golden disables the quirk and clears the flags and records them; the worker runs its forward under `exact_float32` (TF32 off, restored after); against that golden 2.x cuda differs by at most 3.7e-4 over every layer (job 33741512) and the bound is unchanged. The length limit is derived from a measured profile (`data/embedding_memory.yaml`, ladder job 33739622) and covers wav2vec2's one-vector path; held at the longest measured length, 180 s. Final run: job 33744538 at b49df608c, result owed.
- **2026-12-15 (Phase 4 Task 14):** `audio.embeddings` gains the `transformers` backend on `2x/phase-4-task-14` (PR 711, from `43d60d0a8`): the mean over frames of the output layer of wav2vec2-style encoders, the encoder only of a model with a decoder (alpha PR 649, head `e785d915`); catalogue `facebook/wav2vec2-base` and `openai/whisper-large-v3`. `windowing.py` is deleted, windows come from `signal.windows` and `signal.crop`; `speaker_embedding_windows` ported. The brief's wider `supports` contradicts the one-vector ruling: the ruling won, `extract_ssl_embeddings` moves to Phase 5 and C-1 stays open (R-358). `benchmarks/exit/orcd/step-ssl.sh` carries the ORCD run (env tests, parity on cpu and cuda against 1.x, the backend's batch-invariance case); not submitted, ORCD was unreachable. Review pending.

- **2026-12-01 (Phase 4 Task 1b, Step 8):** parity ran on ORCD, job 31229543 at `76fddd3a`, 19 of 19 checks: `audio.embeddings` against 1.x at alpha `c4bb902b`, and `signal.resample`@3 over 16000 to 8000, 44100, 22050 and 11025 to 16000, and 16000 to 44100, with noise and chirp items at the derived rates, against 1.x #660's head `87401965`. Getting there: the first run (31045362) found the @2 Kaiser design 3e-3 from torchaudio's kaiser_best on speech; the owner ruled `numpy-sinc` adopts that kernel (2026-12-01) and then float64 as #660 computes it, so `signal.resample` is version 3 (unreleased), float32 out. The rerun at 9581b32a stopped on a 64 MiB canonical bound (outputs of 44.1 kHz inlined), so outputs and references hold arrays as `npy@1:<digest>` files and each label's chain runs on its own. C-1's `speaker_embeddings` and C-20's `resample_audios` are `ported`, C-20 is closed, the open ceiling is 47. Code: `2x/p4-t1b-parity` and `2x/p4-t1b-resample` merged into `2x/phase-4`.
- **2026-11-29 (Phase 4 Task 1b, rename review round):** fix commit on `2x/p4-t1b-rename-2` after a fresh opus review (0 blocking, 7 important): `audio.embeddings` is one vector only, the generated API is namespaced (`sl.audio.*`, `sl.signal.*`, `sl.metrics.*`, `sl.text.*`), `supports` values are typed, retired names report `retired_task`, `describe` shows `supports`, `packages/` members carry the mark `tree`. A scoped re-review follows; Step 8 (ORCD parity) is owed before Task 1b closes.
- **2026-11-28 (Phase 4 Task 1b, Step 5):** the rename on `2x/p4-t1b-rename` (from `f42349d5`), one commit: four shipped tasks to `audio.*`/`text.*`, `audio.embeddings` with its final `Params` and `BackendSpec.supports` refused at plan time, `signal.resample`@2 `like="series"`, metrics to `metrics.*`, bare names refused with `RetiredTask`. Awaiting a fresh opus review before merge.
- **2026-11-28 (Phase 4 Task 1b, Steps 1-4 and 6):** the task consolidation inventory, `consolidation.md`: 48 groups, 210 members at file:line (marks `b9b3aa7c` and `T`), after two verifiers checked every file:line and digest and 50 disputed memberships were adjudicated (36 accepted, 14 rejected). `members.yaml` and the inventory test are on `2x/phase-4`; the ledger classes every audio_analysis module and every triage module at `T`. Rulings: metrics become `metrics.*` in the rename; Brouhaha (`audio.scene_quality`) goes to Task 17; Tasks 21-23 name C-27..C-37. Step 5 (the rename, with C-1 and `signal.resample`@2) waits for Task 3.
- **2026-11-28 (Phase 4 Task 1):** `origin/alpha` (`c4bb902b`) merged into `2x/phase-4` at `b9b3aa7c`, clean; three `src` commits (`d9556367`, `3300d8c9`, `c4bb902b`) recorded in `migration-ledger.md`. `2x/alpha-stack-ref` = `b9b3aa7c` + #642 head `90ddfe50` (`T`), head `365b9e9e`; triage parity names mark `T`.
- **2026-11-28 (Phase 4 Task 0, Steps 3-5):** at #662 (pydra r3 @`d8fdeaa5`) the ORCD packages suite passes every tier on CPU and H100 at `16197c1b` (jobs 30838820, 30838822). Step-batch at `1825d0bc` (job 30846257, Whisper on an H100) is best at size 4, runs out of memory at 32, and shows `MeasuredFit.memory_bound` over-allowing short records (R-329, on #662). The warm-pool step at `990dac73` (job 30849788, shared CPU node) closes R-233, R-235 and R-264. Task 0 Step 4 now names the Whisper run.
- **2026-11-28 (pydra r4 repin):** `integration/senselab-r4` @`bfdcfcdc` (r3 plus nipype/pydra#1121, `Verdict.REPLACE`) is pinned at `431c335f`; an environment-absent entry now answers `REPLACE`. The ORCD packages suite passes every tier on CPU (job 30878248: logic 3894, contract 3206, limits 65, env 59, envs pass). Merged into `2x/phase-4` at `f42349d5` by plain push.
- **2026-11-29 (Phase 4 plan, identity revision 5):** owner decision 17: an identity policy is a set of registered
  per-type hashers; matching is pydra's exact checksum comparison; `close` takes its precisions from
  `comparison.yaml`'s tolerances; the confirm, cross-policy serving, sketches and F12/F13 are removed. The only owner
  touchpoint is Task 4b-3's flag of a type whose cross-hardware difference exceeds its tolerance. 58 tasks.
- **2026-11-28 (Phase 4 plan drafted, revised after the architect pre-flight):** `plans/phase-4.md` on
  `2x/phase-4-spec` (draft #663): 55 tasks counting lettered ones. Task 0 lands the pydra repin #662 (r3 @`d8fdeaa5`),
  Task 0b batched calls, `workers_per_device` and the batch-invariance contract; Task 1b the consolidation inventory,
  the audio_analysis and triage classification and the namespace renames; Task 4b element identity by senselab's
  content rule with pydra's splits, result scalars and one-element reads (R-208, ADR-002 amendment); second revision
  after the architect re-review of `fc8edb86` (`collect` fan-in, `like=` ports, the anchor rule P4-14). Third revision (owner decisions 14-16): every edge keys on content
  identity under named identity policies (`exact`, `tolerant`, user-registered) with registered per-type comparison
  confirming candidates. Fourth revision after the identity check: identity work split into 4b-1 (kernel), 4b-2
  (content keys under `bytes`) and 4b-3 (`close`, the confirm, cross-policy serving); policies renamed `bytes` and
  `close`; 58 tasks. Owner decisions 1-13 of 2026-11-28 are recorded in the plan; the triage
  stack is ported from a pinned top `T` with no wait. Open 1.x work recorded in `migration-ledger.md`.
- **2026-11-23 (route-B S3):** repinned to pydra `integration/senselab` @`79227e32` (W3/W5b, W10, T4, T1/T2, I9, Windows lease and drain, P9/P7). No key changed; every profile passes `LocalSubstrate`'s new stop bound. W10's batched calls are not declared: no N exists to give pydra's per-class `batch` (R-327). R-319 stays open.
- **2026-11-22 (route-B S2):** repinned to pydra `integration/senselab` @`f191eb6c` (RFC 0004 identity group;
  `pydra-identity@2` is pydra's default; R10a/R10b, X6/X6b, P-lease, R11). senselab supplies every pydra checksum, so no
  key changed; the store identity is `senselab-identity@2`, which accepts pydra's absence-suffixed checksums (key record
  plus `absent`); an @1 store header is upgraded in place (read-only roots read as @1), so nothing recomputes (UX-61
  ruling). The store's job leases follow
  the profile (R-324 closed); a claim gone since the last look counts as working (R-326 closed); E2 per-element release
  past a gather source tested. Driver overhead at 10⁴ jobs: 1.75-1.79 ms/job at `b98cb8a0`, 1.78-1.89 at `f191eb6c`
  (laptop under load); `Job.context` memo follow-up R-325. R-319 still open (no public heartbeat reader). execution.md
  amendment "route-B S2"; ADR-001 amendment 2026-11-22.
- **2026-11-22 (route-B S1c):** repinned to pydra `integration/senselab` @`b98cb8a0` (#988: the pool fails fast). A class
  whose workers cannot start is held with the start error (`QueueHeld(resource_class, jobs, reason)`); the no-progress
  check reads only the substrate's `live()` and the documented claim-lease layout (R-307, R-308 closed; R-318 opened for
  `coordinator_live`); the node-local check is pydra's `check_root` (R-311 closed); profile variables expand at load in
  every value and an unset one is refused naming key and variable (`UnsetProfileVariable`); the ORCD harness bounds each
  test (120 s CPU, 300 s GPU), fills one shared uv cache first (`step-prepare.sh`), runs the CPU and GPU tiers as
  `step-tier.sh` and folds the GPU tier's env builds into its verdict (R-312 closed). `execution.md` carries the
  amendment, `testing.md` the harness bounds.
  Fix round 1: a run releases the holds of its plan's classes before it submits; a failed listing at the no-progress
  check counts as working; plans carry the profile's identity as written (`identity_digest`), so another shell's
  env root resumes them; `pool.start_deadline_s`/`start_deadline_failures` are profile keys (`execution-profile@6.2`);
  R-318 closed, R-319 and R-320 opened.
  Fix round 2: the identity digest is taken over the dumped document with written forms, unvalidated, and numbers
  compare as validated; a profile that gives `written` is refused (`WrittenFormsGiven`).
- **2026-11-21 (route-B S1b):** senselab runs on pydra's warm pool. Pinned to pydra `integration/senselab`
  @`3046e31e` (RFC 0005 W12, O4). A run's jobs go to a `WarmPool` through a caller-owned `PoolSession`
  (`runtime/execution/warm.py`); models are pydra providers (`senselab-worker@3` owns a process, `senselab-host@3` loads
  in the pool worker); results go to a fresh `PortableStore` with senselab's identity, reuse rule and provenance hook
  (`runtime/execution/portable.py`); `MeasuredFit` over the pool's calibration places jobs at submit. Deleted: the
  pool, claim loop, queue, run epoch, substrates, online probe, `WorkerSet` checkout, `fit.py`, the bisection engine,
  the `Executor` protocol and `InProcess`, the scale ladder, the batch invariance probe and the queue cross-node probe.
  `execution.md` and ADR-001 carry the amendment. The ORCD runs (CPU tier, GPU and model tier, a `SlurmSubstrate` pool
  run on typed H100 workers, the one-load scale case `benchmarks/scale/one_load.py`) are the owner's to submit.
- **2026-11-14 (Phase 3 done):** Task 24 fixed what the exit adversarial round and the Task 21 reruns found, in twelve tasks, each merged `--no-ff` onto the phase head with CI green and reviewed by a different model:
  - **T24-1** `7b56922d`: every run-state write goes through `StorageDir` (`write_atomically`, `publish`), event appends loop and truncate, readers quarantine a torn line, an AST lint refuses a hand-rolled write (R-290, R-285).
  - **T24-3** `88eeb813`: a fault class survives every wrapper; one `FaultRecord` constructor pair and one server-fault mapper; a load-time fault is the environment's, never split (R-287, R-289, R-292, R-257; `run-event@2.2`).
  - **T24-2** `a4191872`: one run lease combined across epochs by the longest bound, an epoch current only once its attempt record exists, the license policy persisted and never loosened, a resumed coordinator follows the live item that holds a job instead of re-cutting it, `RunStatus.quarantined` (R-273, R-277, R-283, R-280; `run-event@2.3`).
  - **T24-4** `2dbdb536`: one bisection engine for both executors; an item that crashes two fresh workers is charged to the item, a crash another item survives stays infrastructure (R-288; ADR-009 amendment).
  - **T24-5** `fc4d203e`: shutdown is total, every step runs under `ExitStack` and a fault at each step is injected (R-291), with the two CI-hang test fixes (R-274, R-275).
  - **T24-6** `6dec9d5c`: fixed parameters become profile keys with derivations, the caller's profile reaches the store, probe and fetch, and `equivalence.yaml` leaves the package (R-219, R-254, the vLLM timeout, R-300).
  - **T24-7** `bb419411`: a load-time resource fault records an unfit-for-this-class fact; placement skips an unfit or too-small class and stops the plan as `Unplaceable` when none is left; `senselab unfit [--clear]`.
  - **T24-8** `527f6925`: `WorkerClient.close()` is safe in a signal handler and every wait it reaches is lock-free (R-276, R-295).
  - **T24-9** `a065218b`: the epoch is the one exclusion for every executor; the coordinator lease file and the pydra save lock are gone, each attempt has its own pydra root, `InProcess` has an epoch fence and a `superseded` status. A resume on another host no longer waits forever (R-302 closed).
  - **T24-10** `33ceb341`: a worker's provenance for a claim is durable before its outcome is committed, one provenance document per claim (ADR-010 amendment).
  - **T24-11** `1fc88492`: cluster-only defects caught locally: abrupt stops at every boundary of the commit path, a host-shape fixture, a lint refusing a host-bound lock, and the provenance completeness check as a product function (`senselab status --check-provenance`).
  - **T24-12** `3c3dfced`: the ORCD step drivers live in `benchmarks/exit` under mypy-strict with a CI smoke test, one stall watchdog, and diagnostics that check their own joins.
  Format tags bumped: `execution-profile@5.0`, `run-lease@2`, `server-settings@2.0`; new: `measure-unfit@1.0`; event tags `run-event@2.2` and `2.3`. Each older tag is refused naming both, and the group site profiles were re-tagged before the reruns.
  Owner rulings recorded in `progress.md`: profile node exclusions are a floor (R-282; ADR-004 sentence now, code with Phase 4's merged loader); an item that crashes two fresh workers is charged to the item, the count a profile key (R-288); `equivalence.yaml` moves out of the package and no measured classes ship (N-8); a load-time resource fault records an unfit class and placement reroutes it ("New task now", T24-7); a run's license policy can be tightened and never loosened; Step 2 compares arrays under the run-config `samples` threshold (atol 1e-6), not identities; T24-11 and T24-12 added to Task 24 (2026-11-13); the pydra #902 replies approved.
  Confirmed by the owner on 2026-11-14: T24-7's I-5 residual. A unit whose digest cannot be resolved has no key for an unfit record, so it is not fit-checked; its load OOM still holds the environment (T24-3) and is visible. The controller accepted it per run-without-stalls.
  Deferred, with owners in `review-register.md`: 7a'-2 and T20R-11 after the exit (R-303, R-304), R-264 and R-281 to Phase 4, R-297 to Phase 5, within-item dedup of identical inputs (R-305), a per-commit delta provenance document at 10x scale (R-306); the nits the reviews deferred are in the register's Phase 3 exit register section. Phase 4 starts from `2x/phase-3` at the head above.
- **2026-11-03 (Phase 3 gate):** K2 delivered as nipype/pydra#905 (Task 40); the gate passed at `0c1bbcd9` on all four criteria, so Task 9b builds `PydraRunner` (Route A). Fixes found on the way: #903 workflow-construction cache keyed by class, #904 cf workers never forked.
- **2026-11-03 (Phase 2 done):** parity compared against 1.x for the first time (34i/34j) and found three differences: the 1.x embedding reference was one zero-padded batch, the 1.x ASR reference decoded with word timestamps, and the CrisperWhisper ct2 engine reported no confidence. Task 34k (`3ef57813..75a1c65c`) fixed all three; confidence is computed once per window on its final ids, by teacher forcing, on both engines. The 1.x producer takes its params from the items file, and `run` refuses an items file of another benchmark, backend or items. Rows R-196..R-201.
- **2026-11-01 (final review, docs fixes):** the pydra environment fold corrected to ADR-002; as-built detail
  removed from ADR-003 and ADR-009; register rows R-132..R-134 added (prose review inert, config-guard tests,
  size budgets); stale plan text fixed.
- **2026-11-01 (F1, F3, F4 done):** model key is the weights digest and the source is context (`logical-key@5`,
  `execution-context@2.0`; H-R56); decoding and stamping out of the kernel; one transient classifier and a data
  retry policy; equivalence classes as data; CI locked except `worker-floor` (H-R57). ADR-002, 003, 005, 006 and
  009, `design.md`, `testing.md`, the plans and rulings updated.
- **2026-11-01 (D-2, H11a, H11b done):** locks are leases (D-2) with fix round 1 (`b76681a9`, Linux CI green);
  H11a renamed and re-tiered the tests; H11b replaced internal patches with seams and guarded the rest
  (fix round 1 `5db856fa`). Docs pass: ADR-003 identity wording, `testing.md` fault model and cadence,
  register citations checked against `origin/2x/phase-1`, H-R53 wording. ORCD full runs await owner sign-in.
- **2026-11-01 (decisions applied to specs):** owner decisions D-1..D-7 recorded. Specs moved from
  `2x/phase-1` into #617. ADR-003, ADR-006, ADR-009, design.md and docs.md restored to decisions, with
  dated amendments and amendment logs; ADR-007 and ADR-010 amended; ADR-000 gains the amendment rule;
  P-27, P-31 and P-35 amended in `engineering.md`; rulings' statuses set; `2.x` merged into
  `senselab-2x-api`.
- **2026-11-01 (full review):** five reviews and a consolidation at `3a468aff`
  (`reviews/full-review-2026-11-01/`). Implementation had rewritten the design under unchanged headers;
  the guard layer had grown to about 76% of package source.
- **2026-11-01 (H10, H-R48, H-R50..H-R52):** `src/` stays on the 2.x line as the 1.x source pool, imported
  by nothing in `packages/`. The root `senselab` distribution is the 2.x umbrella. Core provenance has only
  the generic `artifact` type, `run_id` is required, and run manifests live under `$SENSELAB_CACHE/2x/`.
- **2026-11-01 (2.x workflows):** #620 and #621 merged; the `2.x` branch runs its own workflows.
- **2026-10-31 (H9 series):** path safety under storage roots (H9b), values and source stamps (H9c),
  portable canonical text (H9d), typed digests (H9e), release gate round (H9f).
- **2026-10-30 (Phase 1 adversarial round):** A-1..A-39 against `94e81479`, recorded as R-59..R-98;
  hardening plan H1–H8.
- **2026-10-30 (Phase 1 start):** P-39 scan found no drift (`origin/alpha` = `19834fdd`).
- **2026-10-30:** design completed through five reviews and an architect review; ADR-001..009; Phase 0
  freeze branch; Phase 1 delivered T0–T14.
