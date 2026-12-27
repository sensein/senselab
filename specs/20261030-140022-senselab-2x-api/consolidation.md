# Task consolidation inventory (P-37, P-32)

One task per behaviour. Two members are one group when they compute the same output type from the same input type
and differ only by model, backend, parameters, window, units or a constant. Each group has one replacement; a
replacement never calls another task (a composition is a pipeline), and a parameter that only reshapes a model's
output is a separate task. Design §6.1 keeps the infrastructure rows; the task rows are here. Phase 5's exit requires
every group closed.

**Marks.** `M` is `b9b3aa7c` (the Phase 4 Task 1 merged head): `src/senselab/audio/tasks/`,
`audio/workflows/audio_analysis/`, `explore_conversation.py`, `health_measurements/` and the 2.x registry. `T` is
`90ddfe50` (provisional triage mark, branch `2x/alpha-stack-ref`): `audio/workflows/triage/`. Every line number below
is the `def` or `class` line at that mark; paths drop the leading `src/senselab/` for 1.x and keep it whole for
`packages/`. The full scan, every public function of every scanned module with its group, is
[`consolidation-scan.md`](consolidation-scan.md).

**Machine-readable form.** `packages/senselab/tests/consolidation/members.yaml` (`consolidation@1`, loaded by
`senselab_core.testing.consolidation`): per member the configuration of the replacement that reproduces it (`task`,
`params`, `backend`, `model`), the call it replaces, its mark, the sha256 of its source file at that mark and, for a
`T` member, the sha256 of that file in this branch's `src/` (`pool_sha256`). The inventory test
(`packages/senselab-core/tests/lint/consolidation_inventory_test.py`) checks that every open group names an owner,
that a closed group's former task names are gone from the registry, that open groups never exceed the recorded
ceiling and ids stay dense, and that every member's source is the one recorded: a changed source reopens its group
(its owner reruns parity, then updates the mark and digest). When the triage stack merges, Task 1 Step 4 moves the `T`
members to the merged head.

**Exception for a change that cannot alter an output** (2026-12-26). A member whose source is in this tree
(`mark: tree`) keeps its parity without a rerun when only docstrings, comments or declarations that enter no key changed,
and the call digests of the member's configurations are shown equal to the base. Its digest is then recorded anew, and
the PR names the change and how equality was shown. `declarations.py` holds many members, so without this a corrected
sentence of one task would ask for the parity run of all of them.

**Identity.** Every replacement is a new task name or a new version, so every key of every member changes and no old
entry is served (P-14). The four shipped tasks re-key once, in the rename commit (Task 1b Step 5, with C-1 and
`signal.resample`@2).

**Parity.** Each member's owner adds `test_member_<name>_parity` (the member's `name` in the tables below) at the
member's configuration and mark, compared under run-config thresholds, and `test_defaults_declared_per_member`
(`members.yaml` against the replacement's `Params` defaults). A member's owner may differ from its group's: a group
stays open until every member is ported.

**Former defaults and constants.** Each table lists a member's argument defaults and the module constants its body
reads, at its mark. Where each now lives: a default with the same meaning as a replacement parameter becomes that
`Params` default or is passed explicitly in the member's parity configuration when it differs (Review Focus 6); a
model id becomes a catalogue entry pinned by commit; every other constant, threshold or band becomes a `data/` value
with its derivation in `config-derivations.md` (P-17), owned by the group's owner. `device`, `self` and I/O arguments
are not listed.

**Future backends (owner decision 6).** Time-series foundation-model embeddings will be backends of
`signal.embeddings`, the generic sibling of `audio.embeddings` (Phase 5), not backends of `audio.embeddings`, so C-1
is not re-keyed for them.

**The rename (Task 1b Step 5).** One commit re-keys every shipped task: `speech_to_text`, `diarize`,
`speaker_embeddings` and `pii_spans` become `audio.speech_to_text`, `audio.diarize`, `audio.embeddings` and
`text.pii_spans`; the five metrics become `metrics.*`; `signal.resample` becomes version 2. The generated API is
namespaced (`sl.audio.embeddings`, `sl.signal.resample`, `sl.metrics.wer`), so two namespaces never collide, and the
signal and metrics task modules live under `signal/tasks/` and `metrics/tasks/`, so no module shares a task's name.
A backend may declare `supports` (values typed as the param, the default included), checked at plan time. The C-1,
C-7, C-14, C-22, C-39 and C-40 members in `packages/` carry the mark `tree`: their line and digest are of the file as
committed with `members.yaml`, so a change to it reopens the member. Their `registered` names stay the bare names
they held, which the registry now refuses naming the replacement. The `text.pii_spans` profile slice keeps the name
`pii_spans` (`profiles/pii_spans.yaml`, `server_settings/pii_spans_vllm.yaml`): a slice names configuration, not a
task, and renaming it would re-key its readers for no behaviour.

**C-1's scope (controller ruling, 2026-11-29; widened by the owner, 2026-12-17).** The owner decided: one vector by
default, with the option of every layer from a model that allows it. `audio.embeddings`@2 takes `layers` (`output`,
`all`) and `pool` (`mean`, `none`); the default is one `Embedding`, any other choice one `LayerEmbeddings`, and a
backend that does not give a choice refuses it at plan time (`supports`). Windowed vectors stay later tasks. The
ruling as first made: `audio.embeddings` keeps only what one `Embedding` vector represents:
`layers="output"`, `pool="mean"`, no window. Unpooled frames, other layers and windowed vectors are other output
types: each is a later task of its own, or a signal-level pooling task composed after a frame-level one. C-1's members
at those configurations (`extract_ssl_embeddings`, `extract_ssl_embeddings_s3prl`, `hear_embeddings`,
`speaker_embedding_windows`, `adaptive_embed_windows`) move to those tasks when Task 14 or Phase 5 declares them.

**Parity evidence.** Task 1b Step 8, ORCD job 31229543 at `76fddd3a` (19 of 19 checks): C-1's `speaker_embeddings`
(`audio.embeddings` at its defaults, backend `speechbrain`) over 10 held-out items against 1.x at alpha `c4bb902b`, and
C-20's `resample_audios` (`signal.resample`@3, `numpy-sinc`) over five rate pairs, with seeded noise and chirp items at
the derived source rates, against 1.x at #660's head `87401965` (a provisional mark, `members.yaml`), all within the
packaged thresholds. Both members are `ported`; C-1 stays open for its other members, C-20 is closed and the open
ceiling is 47. `test_member_speaker_embeddings_parity` and `test_member_resample_audios_parity` hold their
configurations.

**Not migrated and deferred (owner decision 33, 2026-12-12).** audio_analysis is not migrated and triage is rebuilt
later off the updated triage stack, so neither is ported in Phase 4 and the provisional mark `T` is retired. An
audio_analysis member is `not migrated` when its behaviour duplicates a 2.x task or is the workflow's glue (fold,
votes, adaptive loop, uncertainty plumbing); the groups C-28..C-30, C-32..C-37 and C-47 hold only such members and are
`not migrated` as a whole. The workflow's general computations become Phase 5 tasks: `audio.loudness` (C-27),
`audio.noise_floor` (C-9), `audio.speaker_change` (C-31), the AudioSet source categories of `labels.ontology` (C-18),
and, outside any group, `audio.normalize_loudness`, `text.phonemize` and `audio.enhancement_leakage`
(`plans/phase-4.md` § Deferred). Every `T` member is `deferred (triage)`. Phase 5 general tasks also take C-8's
`fuse_word_streams` and C-25's `squim`. Task references below to Tasks 20a, 20b, 21-28 and 29b-29h name work that is
deferred or not migrated. `members.yaml` and the inventory test follow in the code branch: a `not migrated` group
counts as neither open nor closed.

## Groups

| Id | Replacement | `Params` and backends | Owner | Members | Status | Note |
|---|---|---|---|---|---|---|
| C-1 | `audio.embeddings`@2 | `layers` (`output`, `all`) and `pool` (`mean`, `none`), default one vector; backends `speechbrain` (output, mean), `transformers` (14, 14b); windowed outputs are later tasks | Phase 5 | 7 | open | Task 14 (PR 711 on the code line): the `transformers` backend (wav2vec2-style encoders; a model with a decoder runs its encoder only, alpha PR 649) is ported; `windowing.py` is deleted, and the windows are `signal.windows` cut by `signal.crop`. Task 14b (owner decision 2026-12-17): `extract_ssl_embeddings` (every layer, unpooled) is ported as `layers="all"`, `pool="none"`, output `LayerEmbeddings` (`layer-embeddings@1.0`). `speaker_embedding_windows` (windowed vectors) moves to Phase 5 with `extract_ssl_embeddings_s3prl` and `hear_embeddings`, so the group stays open (R-358) |
| C-2 | `signal.envelope`@1 | `method` (`hilbert`, `rms`), `smooth_s`, `units` (`linear`, `dbfs`); output `envelope`, `like=series`; backend `numpy` | 11b | 5 | closed | the four 1.x members ported (Task 11b), parity against 1.x at the pool mark on synthetic input (`tests/signal/data/envelope_1x.json`); `rms_dbfs_track` is not migrated; the open ceiling is 35. Gap: triage's Butterworth and percentile dB smoothing (`preprocess.py`) has no 2.x composition, as decibels exist only inside this task; its owner is the deferred triage rebuild or a `signal.level` task, not a smoother flag on this one |
| C-3 | `signal.spectrum`@1 | `representation` (`welch`, `ltas`, `gammatone`), `measures` (`band_power`, `rolloff_hz`, `spectral_entropy`, `dominant_hz`, `continuity`), `bands`, `frame_s`, `hop_s`; settings and bands per channel type in `signal/data/spectrum.yaml`; output one `Intervals` with the measures as value columns; backend `numpy` | 11c | 8 | closed | the six migrated members ported (Task 11c), parity against 1.x at the pool mark on synthetic input (`tests/signal/data/spectrum_1x.json`); `spectral_flatness` (audio_analysis) and `review_band_powers` (triage review page) are not migrated; the open ceiling is 34. `signal.windows` split to C-14. `intervals@3` adds the value columns (design §4.15, ADR-006) |
| C-4 | `signal.qc`@1 | `measures` (one formula each, bounds in `signal/data/qc.yaml` per channel type), `window_s` (`None` = the whole recording); clip, gap and flatline `Intervals`; no verdict; backend `numpy` | 12a | 24 | open | activity and span algebra split to C-15, C-16; the three Task 12a members (`detect_clip_events`, `detect_disruptions`, `disruption_extents`) ported, parity against 1.x at the pool mark on synthetic input (`tests/signal/data/signal_qc_1x.json`); the group stays open for the Phase 5 `qc_*` members; `level_clipped_fraction` is not migrated. Outputs: `clipping`, `gaps`, `flatline`, `discontinuities` and `measures` (design §4.15) |
| C-5 | `audio.voice_features`@1 | `features`, `output`, `f0_range_hz`, `win_length_s`, `hop_length_s`; backends `praat`, `opensmile` (13), `torchaudio` (Phase 5) | 13 | 20 | open | 15 members ported (Task 13, PR 710) against the 1.x goldens of a synthetic voiced signal and live 1.x on LibriSpeech (ORCD); `praat_speech_rate`, `praat_cpp_descriptors` and `phonation_period_marks` stay open; the task takes `audio` only (spans of a recording are `signal.crop` first) |
| C-6 | `audio.classify`@1 | `win_length_s`, `hop_length_s`; output one `Intervals` row per window, a column per label; backends `transformers` (AST and a SUPERB emotion model, host), `yamnet` (isolated TensorFlow env, no window params), `emotion2vec`, `hear` (Phase 5) | Phase 5 | 5 | open | label tasks split to C-17, C-18. Task 16 (PR 712 on the code line): `classify_audios`, `classify_audios_yamnet` and `classify_emotions` ported, parity against 1.x at the pool mark on LibriSpeech owed to ORCD (`step-classify.sh`). `classify_emotions` is the standard `AutoModelForAudioClassification` head route only; the SpeechBrain, custom-head and regression routes are three open members, owner Phase 5 (R-360). The YAMNet weights are a third party's hub copy of the TF Hub archive with its member files checked by sha256 (R-359). Models declare their maximum input in the catalogue (`max_input`; AST 164 080 samples at 16 kHz), a `win_length_s` above it is refused at plan time and none gives windows of it. The group stays open for the Phase 5 `emotion2vec`, `hear_events` and the three emotion routes |
| C-7 | `audio.speech_to_text`@1 | `language`, `timestamps`; backends `transformers`, `crisperwhisper` (Phase 3), `canary-qwen` (18), `qwen-asr` (19), `granite`, `nemo` (Phase 5) | 1b, 18, 19 | 6 | open | diarization and alignment split to C-22, C-23. Task 18 (PR 715 on the code line): `transcribe_canary_qwen` ported on backend `canary-qwen` (isolated in the `nemo` env, one untimed segment at every `timestamps` level, at most 40 s: R-367, R-368); parity against 1.x at alpha `c4bb902b` run locally on cpu, owed on cuda (`step-nemo.sh`). Task 19 (PR 717 on the code line): `transcribe_qwen` ported on backend `qwen-asr` (isolated in the new `qwen-asr` env; Qwen3-ASR-1.7B and `drivendata/pasketti-word`; word times from the Qwen3 aligner it loads beside it, on an 80 ms grid; R-371 to R-375); parity against 1.x at alpha `c4bb902b` run locally on cpu, owed on cuda (`step-align.sh`) |
| C-8 | `audio.word_consensus`@1 | `grouping`, `similarity`, `timing`, `calibrator`; backend `numpy` | Phase 5 | 6 | open | `fuse_word_streams` is a Phase 5 general task (owner decision 33); the audio_analysis members are not migrated, the triage members deferred |
| C-9 | `audio.noise_floor`@1 | per-band (third-octave) bias-corrected floor and stationary tonal sources; backend `numpy` | Phase 5 | 6 | open | owner decision 33: the general members become `audio.noise_floor` in Phase 5; `scope="residual"`, hum and impulses were triage's and are deferred with it; a floor computed over `signal.envelope(dbfs)` must exclude floor-valued samples (`FLOOR_DBFS`, unmeasured) and takes triage's smoothed dB envelope from the gap recorded at C-2 |
| C-10 | `audio.speaker_enrollment`@1 | `aggregate` (`spherical_mean`, `trimmed_mean`, `medoid`), `trim_fraction`, `reject_contamination` (off); `list[Embedding]` to `Embedding`, runs `over=` the participant key; backend `numpy` | deferred (triage) | 3 | open | `estimate_speaker_embedding` ported (Task 20c, PR 728); similarity split to C-19; `min_speech_s` belongs to the deferred members and is no param (owner decision 33); `reject_contamination` is an option, off by default as in 1.x (owner, 2026-12-19); the group stays open for `enroll_session` and `enroll_participant` |
| C-11 | `pipelines/voice_activity.py` | a composition, no task and no parameter: `audio.diarize` then `signal.spans` with `op="union"`, `label="voice"` (`signal.spans`@2); the run config's `pipelines.voice_activity.model` names the diarization model | 19b | 4 | open | Task 19b (PR 718 on the code line): `detect_voice_activity` ported, parity against 1.x at alpha `c4bb902b` run locally on cpu (segments 3, 7, 7 from 1.x, intervals 3, 6, 6 from the pipeline, the union merging on the two overlapped recordings, boundaries 0 ns apart), owed on cuda (`step-voice-activity.sh`); `loudness_confidence_track` and `adaptive_speech_posteriors` are not migrated (owner decision 33); `qc_voice_activity_detection` stays open, owner Phase 5; R-376 |
| C-12 | `audio.redact`@2 | `pad_s`, `fill`, `bleep_hz`; backend `numpy`; `speech_pii` is a pipeline (29c) | 29a | 1 | closed | `plan_redactions` (listed under C-16: `signal.spans` has no padding operation) and `apply_redactions` ported (Task 29a, PR 727 on the code line): `Audio` + `TextSpans` + `Transcript` in, masked `Audio` and the masked `Intervals` out; the words a span touches are masked, grown by the transcript's `time_step_ns` and by `pad_s`; a span that cannot be placed fails its item (R-379); @2 masks at the transcript's resolution, a segment's own span where its words do not time it (owner decision, 2026-12-20, R-379 (5)); parity against 1.x at alpha `c4bb902b` on LibriSpeech, cpu (`test_member_plan_redactions_parity`, `test_member_apply_redactions_parity`); `speech_pii` (Task 29c, PR 741): `multimodal.demux`, `signal.channels`, `signal.resample`, `audio.speech_to_text` (segment level), `audio.align`, `text.pii_spans`, `audio.redact` of the demuxed audio, with `pad_s` and `fill` required of the run config; `text.pii_spans` is served by the vllm stack by the backends' declared order and device memory (R-268); the row stays closed for `audio.redact` and the pipeline's usecase on a public clip is the evidence owed (R-268) |
| C-13 | `signal.channels`@1 | `op`, `channels`; output `channels`, `like=series`; backend `numpy` | 11a | 2 | closed | `signal.resample` split to C-20; both members ported (Task 11a), parity against 1.x at the pool mark on synthetic input (`tests/signal/data/preprocessing_1x.json`); the open ceiling is 36 |
| C-14 | `signal.windows`@2 | `length_s`, `hop_s`, `tail` (`pin`, `fold`, `drop`), `min_tail_s`, `align` (`time`, `frames`); backends `numpy`, `pyav` (a `Video`) | 11c | 5 | open | split from C-3; `window_starts` and `squim_plan_windows` ported (Task 11c), parity against 1.x on synthetic input; the group stays open for `align="events"` (`hear_centred_windows`, needs an optional `Events` port), `hear_scan_windows` (Phase 5) and the triage `task_squim_windows`; a `Video` is windowed by `pyav` (Task 29e) |
| C-15 | `signal.activity`@1 | `on_level`, `off_level`, `relative`, `min_duration_s`, `min_gap_s`; backend `numpy` | 12a | 2 | closed | split from C-4; `propose_spans` ported (Task 12a), parity against 1.x on a synthetic track; the audio_analysis `propose_regions` is not migrated; the open ceiling is 33 |
| C-16 | `signal.spans`@1 | `op`, `gap_s`, `duration_s`; backend `numpy` | 12a | 4 | open | split from C-4; `group_extents_into_runs` ported (Task 12a), parity against 1.x on synthetic extents; the triage `merge_intervals` and `subtract_intervals` are not migrated; stays open for `plan_redactions` (Task 29a) |
| C-17 | `labels.membership`@1 | `top_k` (default 1; the triage member's `floor` is not a parameter); host, backend `numpy`, module `labels/tasks/membership.py` | deferred (triage) | 4 | open | split from C-6. Task 16 (PR 712): `top_label` and `level_probe_top_k_labels` ported; `label_membership` is deferred with triage and `classification_window_top1` is not migrated, so the group stays open |
| C-18 | `labels.ontology`@1 | `map` (a file in `labels/data/ontologies/`); host | Phase 5 | 7 | open | split from C-6; owner decision 33: off Task 16; the AudioSet source-category members are a Phase 5 task, `target_labels_for` is not migrated, the triage members deferred |
| C-19 | `audio.speaker_similarity`@1 | no params; `Embedding` x `Embedding` to one scored `Annotation` labelled `cosine`; a score only, the 1.x threshold verdict is decision layer; backend `numpy` | 20c | 2 | closed | split from C-10; `centred_cosine_similarity` is the tasks `audio.embedding_mean` (a pool to its mean) and `audio.embedding_centre` (an embedding less a centre) upstream of the cosine (owner, 2026-12-19); both members ported (Task 20c, PR 728), parity against 1.x at the pool mark on LibriSpeech; the open ceiling is 32 |
| C-20 | `signal.resample`@3 | `target_rate`; output `like="series"`, float32 samples; backend `numpy-sinc`@3 | 1b | 1 | closed | split from C-13; v2 declared with the rename (1b Step 5), v3 the kaiser_best kernel summed in float64; parity against 1.x #660's head `87401965` (ORCD job 31229543); the open ceiling is 47 |
| C-21 | `signal.crop`@3 | `pad_s`; output `clips`, `list[like=series]`; backends `numpy`, `pyav` (a `Video`, re-encoded) | 11a | 4 | open | new; `chunk_audios` and `extract_segments` ported (Task 11a); the group stays open for the triage member `task_audio_cut`; a `Video` is cut by `pyav` (Task 29e) |
| C-22 | `audio.diarize`@1 | `num_speakers`, `min_speakers`, `max_speakers`; backends `pyannote` (Phase 3), `sortformer` (18), `diarizen`, `moss`, `vibevoice`, `child-adult` (Phase 5) | 1b, 18 | 6 | open | split from C-7. Task 18 (PR 715 on the code line): `diarize_sortformer` ported on backend `sortformer` (isolated in the `nemo` env, up to four speakers, overlapping turns on an 80 ms frame, no speaker hints: its `supports` leaves all three at none; CC-BY-NC-4.0, R-369); parity against 1.x at alpha `c4bb902b` run locally on cpu, owed on cuda (`step-nemo.sh`) |
| C-23 | `audio.align`@1 | `language`; backends `mms`, `qwen-aligner`, `pasketti-phonetic` (19), `wav2vec2` (Phase 5) | 19 | 3 | open | split from C-7. Task 19 (PR 717 on the code line): `audio.align` declared; `mms` (Hugging Face `facebook/mms-1b-all`, one adapter per language pinned by commit, host env, CC-BY-NC-4.0) is the model route, and `align_words_mms_fa`, which ran torchaudio's `MMS_FA` bundle (not run here), stays open, owner Phase 5, until R-373 is ruled; `qwen-aligner` (isolated, the `qwen-asr` env) and `pasketti-phonetic` (host, float32 only, IPA phones and words from a WavLM CTC model) are new backends; parity against 1.x at alpha `c4bb902b` run locally on cpu, owed on cuda (`step-align.sh`) |
| C-24 | `audio.enhance`@1 | output `enhanced` (`residual` is not declared, owner decision 33); backends `sepformer` (17, isolated in the `speechbrain` env; params `segment_s`, `memory_budget_gb`, `silence_peak`), `spectral-mask`, `clearvoice`, `driftse` (Phase 5) | 17 | 4 | open | new. Task 17 (PR 713 on the code line): `enhance_audios` ported on its SepFormer route, parity against 1.x at alpha `c4bb902b` owed to ORCD (`step-enhance.sh`). 1.x's second SpeechBrain route, `SpectralMaskEnhancement` (MetricGAN+, MTL-mimic), is the open member `enhance_audios_spectral_mask`, owner Phase 5 (R-362) |
| C-25 | `audio.speech_quality`@1 | optional `reference: Audio`; windows from `signal.windows`; each backend declares its output columns and `supports` (`squim` objective and subjective heads, 27d; `speechscore` metric list, Phase 5) | Phase 5 | 3 | open | new; the plan's `audio.squim` is this task with backend `squim`; owner decision 33: `squim` with the other backends in Phase 5 |
| C-26 | `signal.detect_peaks`@1 | `profile` (peak profiles in `signal/data/peak_profiles/`; a profile states its threshold rule, prominence or mean + k·std with a floor, and its minimum separation); backend `numpy` | 12b | 2 | open | new; Task 12b declares it with the profiles `accel_step` and `ecg_rpeak`; `speech_syllable`, `cough_onset` and `breath` are not shipped (owner decision 33); no member is ported, so the group stays open |
| C-27 | `audio.loudness`@1 | `measures` (`short_term_lufs`, `integrated_lufs`, `loudness_range_lu`, `true_peak_dbtp`), `hop_s`; backend `numpy` | Phase 5 | 4 | open | new; owner decision 33: a Phase 5 general task |
| C-28 | `audio.uncertainty.speaker_count`@1 | count posterior from diarizer spans; grid from the run config | — | 3 | not migrated | new; owner decision 33: audio_analysis glue, not migrated |
| C-29 | `audio.speaker_harmonize`@1 | `method` (`overlap`, `centroid`, `cluster`, `spans`); host | — | 4 | not migrated | new; owner decision 33: audio_analysis glue, not migrated |
| C-30 | `audio.speaker_clusters`@1 | window clustering of embeddings; host | — | 2 | not migrated | new; owner decision 33: audio_analysis glue, not migrated |
| C-31 | `audio.speaker_change`@1 | embedding distance between windows `lag_s` apart; host | Phase 5 | 2 | open | new; owner decision 33: speaker change detection, a Phase 5 general task |
| C-32 | `audio.speaker_presence`@1 | per fused speaker presence on the grid; host | — | 3 | not migrated | new; owner decision 33: audio_analysis glue, not migrated |
| C-33 | `audio.uncertainty.fold`@1 | `aggregator` from the run config | — | 3 | not migrated | new; owner decision 33: audio_analysis glue, not migrated |
| C-34 | `audio.uncertainty.converged`@1 | the policy's fixed-point rule; host | — | 3 | not migrated | new; owner decision 33: audio_analysis glue, not migrated |
| C-35 | `audio.uncertainty.support`@1 | corroboration of speech claims by independent evidence; host | — | 4 | not migrated | new; owner decision 33: audio_analysis glue, not migrated |
| C-36 | `audio.uncertainty.scene_degradation`@1 | `measures` (`snr`, `reverb`, `bandwidth`, `clip`); anchors from the calibration profile | — | 6 | not migrated | new; owner decision 33: audio_analysis glue, not migrated |
| C-37 | `audio.uncertainty.background_mask`@1 | the Task 21 vote task | — | 1 | not migrated | new; owner decision 33: audio_analysis glue, not migrated |
| C-38 | `audio.phone_events`@1 | `method` (`argmax`, `interpolated`); host | Phase 5 | 2 | open | new |
| C-39 | `metrics.wer`@1 | `measure` (`wer`, `mer`, `wil`, `wip`, `cer`) | Phase 5 | 6 | open | new; `wer` renamed in 1b Step 5 |
| C-40 | `metrics.der`@1 | as registered | Phase 5 | 2 | open | new; `der` renamed in 1b Step 5 |
| C-41 | `audio.augment`@1 | backends `audiomentations`, `torch-audiomentations` | Phase 5 | 3 | open | new |
| C-42 | `audio.separate`@1 | `n_sources`; backends `clearvoice`, `unasdiff` | Phase 5 | 3 | open | new |
| C-43 | `audio.super_resolve`@1 | backend `clearvoice` | Phase 5 | 2 | open | new |
| C-44 | `audio.synthesize`@1 | backends `transformers`, `coqui`, `qwen-tts` | Phase 5 | 2 | open | new |
| C-45 | `signal.spectrogram`@1 | `scale` (`linear`, `mel`, `mfcc`, `db`), `ref` (`one`, `max`), `floor_db`, `n_fft`, `hop_length`, `n_mels`; backend `torchaudio` | Phase 5 | 5 | open | new |
| C-46 | `signal.segment`@1 | `method` (`rank_cut`, `pause_aware`), `max_segment_s`; backend `numpy` | Phase 5 | 2 | open | new (adjudication) |
| C-47 | `audio.uncertainty.evidence_pool`@1 | the independent presence voters of a run; host | — | 2 | not migrated | new (adjudication); owner decision 33: audio_analysis glue, not migrated |
| C-48 | `audio.session_floor`@1 | per-recording C-9 outputs `over=` the session key; backend `numpy` | deferred (triage) | 3 | open | new (adjudication): the session scope the plan gave C-9; owner decision 33: the session floor is triage's; `cross_recording_baseline` is not migrated (a `signal.summarize` composition) |
| C-49 | `video.standardize`@1 | `profile`, targets; backends `libx264`, `nvenc` | 29d | 1 | closed | 1.x `standardize_video_encoding` (#625) at the provisional mark `4e2a823766190d43a848b0b79f74aea76cc9efc4` (branch `feat/video-standardize-encoding`; Task 1 reconciles on merge); `profile` has no default, so `nvenc` can refuse `archival` through `supports`; 1.x `cache_dir` and `max_seconds` are the store's and `signal.crop`'s |
| C-50 | `video.embeddings`@1 | `fps`, `frames_per_clip`, `layers`, `pool`; backend `transformers` (V-JEPA 2) | 29f | 1 | closed | 1.x `extract_ssl_embeddings_from_video` (#646) at the provisional mark `5807154f8cb21f676d2a61e23038b3128a61e492` (branch `feat/video-ssl-embeddings`; Task 1 reconciles on merge); the item is one clip, so the 1.x `(n_clips, hidden)` tensor is `signal.windows`, `signal.crop` and `map(video.embeddings)`; `fps` and `frames_per_clip` default to the video's rate and the model's own config, since no processor config states either |
| C-51 | `metrics.interval_detection`@1 | `measure` (`precision`, `recall`, `f1`, `ap`), `tiou`, `label`; backend `numpy` | 29g, Phase 5 | 6 | open | 1.x `event_localization` `seg_prf` and `tiou` (#636) at the provisional mark `7dbff3ae70cbec217cc8ddc3d6b433add48bba8f` (branch `feat/video-temporal-localization`; Task 1 reconciles on merge) are ported (Task 29g). `map_tal` and `binary_map` (dataset-level mAP: the detections of all recordings ranked together) are a Phase 5 task over gathered recordings (owner, 2026-12-22); per-label presence with balanced accuracy and MCC, repeat-count error and variant confusion (`presence`, `variant_confusion`; owner decision) also move to Phase 5, so the group stays open; the shuffled and whole-recording floors are compositions over these metrics, `rasterize` is 1.x only. Distinct from `metrics.der` (labels matched by one-to-one assignment over time, not overlap per interval) and from `metrics.span_f1` (text offsets, exact match); the two tasks share a signature, which the registry no longer refuses (R-390). `label` scores one label; `label=None` pools labels (1.x `by_label=False`; its default `by_label=True` is the sum of the per-label parts). `ap` is the average precision of one recording, not a ratio of sums, so it does not pool; it ranks by a `score` value column of the hypothesis (`intervals@3`) and is a `ContentFault` without one (a graph carries no value-column knowledge at plan time; ruling P4-17). On one recording `label=None` equals `binary_map` and a label equals one class of `map_tal`; over several, 1.x ranks all detections together (two recordings with AP 1.0 and 0.0 are a `binary_map` of 0.25), which is the Phase 5 task. A measure with a zero denominator is 1.0 and adds nothing to a pooled ratio, where 1.x returns 0.0 |
| C-52 | `metrics.event_detection`@1 | `measure` (`precision`, `recall`, `f1`), `tolerance_frames`, `label`; backend `numpy` | 29g | 2 | closed | 1.x `event_localization` `event_prf` and its pairing `event_pairs` (#636) at the same provisional mark; `tol_s` is `tolerance_frames` of the reference's `time_step_ns` (default 1, `comparison.yaml`'s frames rule); a 1.x event is a segment centre, a 2.x event is `Events.time_ns`; `label=None` pools labels as 1.x's default does |
| C-53 | `video.localize_events`@1 | `instruction`, `labels` (label to definition, in prompt order), `point_labels`, `strict`, `fps`, `prompt`, `reply_resolution_s`, `min_window_s`, `max_new_tokens`; backend `vllm` (Qwen3-Omni) | 29h | 6 | closed | 1.x `event_localization` `localize_events`, `build_prompt`, `segment_list_schema`, `parse_reply`, `split_window` and `plan_windows` (#636) at the provisional mark `7dbff3ae70cbec217cc8ddc3d6b433add48bba8f` (branch `feat/video-temporal-localization`; Task 1 reconciles on merge). The item is one clip and its audio (the crop of the source's demuxed audio); the caller's `ask(window)` loop is the composition windows, crop, `map(video.localize_events)`, `signal.merge_windows`, which the kernel does not run yet (R-391); `plan_windows` is `signal.windows` with `tail="pin"`, except that 1.x's one-window slack (`min_tail_s` 5 s) is not ported; a refused window is halved inside the element; `WindowReply`, `LocalizationResult`, 1.x's `aliases` and `extra` keys are 1.x only; the parse counts are the item's `validation` note |
| C-54 | `signal.merge_windows`@1 | `gap_s`, `min_duration_s`; backend `numpy` | 29h | 2 | closed | 1.x `event_localization` `merge_windows` and `shift_segments` (#636) at the same provisional mark; the rebase is `signal.place`'s and the chaining `signal.spans`' run merge, per label; the window-vote score is not ported (ruling P4-17); an `Absent` window adds nothing; elements on two time steps are refused |
| C-55 | `video.sample_frames`@1 | `interval_s`, `scene_threshold`, `max_frames`, `analysis_fps`, `min_scene_gap_s`, `comparison` (`size`, `bins`); backend `pyav` | PR 828 | 3 | closed | 1.x `scene_description` `sample_frames` and `iter_sampled_frames` (#591, landed through #606) at the mark `156acfc2`; the frames are `Intervals` rows (from a frame's time to the next kept frame's) that `signal.crop` cuts, labelled `interval` or `scene_cut`, with the `histogram_distance` column; regular frames alone were `signal.windows` of the interval's length, so `scene_threshold=None` is not ported; `long_side` and `keyframes_only` are not parameters, and `SampledFrame` (the image) is 1.x only |
| C-56 | `video.frame_metrics`@1 | `fps`, `long_side_px`, `tiles`, `near_black`, `bars`, `camera_off`; backend `pyav` | PR 828 | 6 | closed | 1.x `scene_description` `frame_metrics` and its helpers (#591, landed through #606) at the mark `156acfc2`; the measures are `Intervals` rows per frame taken (`measures`) and per frame and tile (`tiles`); thresholds are the packaged `video/data/frame_metrics.yaml` with derivations in `config-derivations.md`; `count_faces` (OpenCV's Haar cascade) is not ported, and `FrameMetrics` is 1.x only |
| C-57 | `video.describe_scene`@1 | `notes`, `long_side_px`, `max_new_tokens`, `max_tiles`, `max_notes_chars`, `prompt`; backends `transformers`, `vllm` (Qwen3-VL) | PR 828 | 6 | closed | 1.x `scene_description` `describe_frames`, `parse_scene_json`, `repair_prompt`, the schema and the prompt (#591, landed through #606) at the mark `156acfc2`; the item is one clip and the first frame of it is described, so the 1.x frame loop is the composition `signal.crop`, `map(video.describe_scene)`, `gather`, `signal.place` (1.x `describe_video_scene`, `describe_video_scenes` and `VideoSceneReport` are that pipeline); a frame with no valid reply is `Absent` (`invalid-reply`) where 1.x kept `parse_ok=False`; `notes=False` leaves the remark out; batching is #830 and the MLX backend (1.x `MLXVLMBackend`) is #831, so 1.x `batch_size` is not a parameter |
| C-58 | `signal.changes`@1 | `columns`; backend `numpy` | PR 828 | 1 | closed | 1.x `scene_description` `change_points` (#591, landed through #606) at the mark `156acfc2`; any `Intervals` with value columns, from the last row with the old value to the first with the new, so 1.x's `CHANGE_FIELDS` is the `columns` the pipeline names; the rest of 1.x `aggregation` (`summarise_categorical`, `summarise_numeric`, `aggregate`) is `signal.summarize`@2 with `min` and `max`, and `signal.place`@3 with its `absent` output; no group, so no further member |

## Members

### C-1: `audio.embeddings`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `speaker_embeddings` | `packages/senselab/src/senselab/_api/declarations.py:69` | M | 1b | none | none |
| `speaker_embedding_windows` | `packages/senselab/src/senselab/signal/tasks/windows.py:84` | tree | Phase 5 | `window_s=1.0`, `hop_s=0.5` | none |
| `extract_speaker_embeddings` | `audio/tasks/speaker_embeddings/api.py:32` | M | 1b | `model=None` | none |
| `extract_ssl_embeddings` | `audio/tasks/ssl_embeddings/api.py:24` | M | 14b | `cache_dir=None` | none |
| `extract_ssl_embeddings_s3prl` | `audio/tasks/ssl_embeddings/s3prl.py:1` | M | Phase 5 | none | none |
| `adaptive_embed_windows` | `audio/workflows/audio_analysis/adaptive/backends.py:152` | M | not migrated | none | none |
| `hear_embeddings` | `audio/tasks/health_acoustics/api.py:101` | M | Phase 5 | `model='hear'`, `hop_length=DEFAULT_EMBEDDING_HOP_SECONDS`, `batch_size=8` | `DEFAULT_EMBEDDING_HOP_SECONDS=1.0` |

### C-2: `signal.envelope`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `analytic_magnitude` | `audio/tasks/envelope/api.py:95` | M | 11b | `axis=-1` | none |
| `analytic_envelope` | `audio/tasks/envelope/api.py:124` | M | 11b | none | none |
| `envelope_dbfs` | `audio/tasks/envelope/api.py:145` | M | 11b | none | none |
| `hilbert_envelope_dbfs` | `audio/tasks/envelope/api.py:167` | M | 11b | none | none |
| `rms_dbfs_track` | `audio/workflows/audio_analysis/l1_plot.py:44` | M | not migrated | `hop_s=0.02` | `DBFS_FLOOR=-100.0` |

### C-3: `signal.spectrum`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `bin_power` | `audio/tasks/band_profile/api.py:54` | M | 11c | none | none |
| `rolloff_hz` | `audio/tasks/band_profile/api.py:82` | M | 11c | none | none |
| `long_term_average_spectrum` | `audio/tasks/band_profile/api.py:120` | M | 11c | none | none |
| `band_profile` | `audio/tasks/band_profile/api.py:161` | M | 11c | none | none |
| `gammatone_filterbank` | `audio/tasks/gammatone/api.py:28` | M | 11c | none | none |
| `spectral_continuity` | `audio/tasks/spectral_continuity/api.py:10` | M | 11c | none | none |
| `spectral_flatness` | `audio/workflows/audio_analysis/sources.py:134` | M | not migrated | none | none |
| `review_band_powers` | `audio/workflows/triage/review_page/spectrogram.py:35` | T | deferred (triage) | none | none |

### C-4: `signal.qc`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `detect_clip_events` | `audio/tasks/clipping/api.py:78` | M | 12a | none | none |
| `detect_disruptions` | `audio/tasks/disruptions/api.py:101` | M | 12a | none | none |
| `disruption_extents` | `audio/tasks/disruptions/api.py:162` | M | 12a | none | none |
| `level_clipped_fraction` | `audio/workflows/audio_analysis/level.py:209` | M | not migrated | `threshold=0.9999` | none |
| `qc_proportion_silent` | `audio/tasks/quality_control/metrics.py:20` | M | Phase 5 | `silence_threshold=0.01` | none |
| `qc_proportion_silence_at_beginning` | `audio/tasks/quality_control/metrics.py:38` | M | Phase 5 | `silence_threshold=0.01` | none |
| `qc_proportion_silence_at_end` | `audio/tasks/quality_control/metrics.py:61` | M | Phase 5 | `silence_threshold=0.01` | none |
| `qc_amplitude_headroom` | `audio/tasks/quality_control/metrics.py:85` | M | Phase 5 | none | none |
| `qc_spectral_gating_snr` | `audio/tasks/quality_control/metrics.py:118` | M | Phase 5 | `frame_length=2048`, `hop_length=512`, `percentile=10` | none |
| `qc_proportion_clipped` | `audio/tasks/quality_control/metrics.py:147` | M | Phase 5 | `clip_threshold=1.0` | none |
| `qc_amplitude_modulation_depth` | `audio/tasks/quality_control/metrics.py:222` | M | Phase 5 | none | none |
| `qc_root_mean_square_energy` | `audio/tasks/quality_control/metrics.py:252` | M | Phase 5 | none | none |
| `qc_zero_crossing_rate` | `audio/tasks/quality_control/metrics.py:268` | M | Phase 5 | none | none |
| `qc_signal_variance` | `audio/tasks/quality_control/metrics.py:291` | M | Phase 5 | none | none |
| `qc_dynamic_range` | `audio/tasks/quality_control/metrics.py:305` | M | Phase 5 | none | none |
| `qc_mean_absolute_amplitude` | `audio/tasks/quality_control/metrics.py:328` | M | Phase 5 | none | none |
| `qc_mean_absolute_deviation` | `audio/tasks/quality_control/metrics.py:345` | M | Phase 5 | none | none |
| `qc_shannon_entropy_amplitude` | `audio/tasks/quality_control/metrics.py:362` | M | Phase 5 | `num_bins=256` | none |
| `qc_crest_factor` | `audio/tasks/quality_control/metrics.py:388` | M | Phase 5 | none | none |
| `qc_peak_snr_from_spectral` | `audio/tasks/quality_control/metrics.py:413` | M | Phase 5 | `frame_length=2048`, `hop_length=512`, `percentile=10` | none |
| `qc_amplitude_skew` | `audio/tasks/quality_control/metrics.py:450` | M | Phase 5 | none | none |
| `qc_amplitude_kurtosis` | `audio/tasks/quality_control/metrics.py:464` | M | Phase 5 | none | none |
| `qc_amplitude_interquartile_range` | `audio/tasks/quality_control/metrics.py:478` | M | Phase 5 | none | none |
| `qc_phase_correlation` | `audio/tasks/quality_control/metrics.py:492` | M | Phase 5 | `frame_length=2048`, `hop_length=512` | none |

### C-5: `audio.voice_features`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `praat_speech_rate` | `audio/tasks/features_extraction/praat_parselmouth.py:162` | M | 13 | none | none |
| `praat_pitch_values` | `audio/tasks/features_extraction/praat_parselmouth.py:440` | M | 13 | `search_floor_hz=50.0`, `search_ceiling_hz=600.0`, `pitch_floor_divisor=DEFAULT_PITCH_FLOOR_DIVISOR`, `pitch_ceiling_quartile_multiplier=…`, `pitch_pinned_percentile=DEFAULT_PITCH_PINNED_PERCENTILE`, `pitch_excursion_multiplier=DEFAULT_PITCH_EXCURSION_MULTIPLIER`, `pitch_pinned_octave_ratio=DEFAULT_PITCH_PINNED_OCTAVE_RATIO` | `PITCH_FLOOR_PERCENTILE=5.0`, `PITCH_CEILING_QUARTILE=75.0`, `DEFAULT_PITCH_FLOOR_DIVISOR=1.5`, `DEFAULT_PITCH_CEILING_QUARTILE_MULTIPLIER=2.5`, `DEFAULT_PITCH_PINNED_PERCENTILE=95.0`, `DEFAULT_PITCH_EXCURSION_MULTIPLIER=1.5`, `DEFAULT_PITCH_PINNED_OCTAVE_RATIO=2.0` |
| `praat_pitch_descriptors` | `audio/tasks/features_extraction/praat_parselmouth.py:566` | M | 13 | `frame_shift=0.005`, `unit='Hertz'` | none |
| `praat_intensity_descriptors` | `audio/tasks/features_extraction/praat_parselmouth.py:633` | M | 13 | none | none |
| `praat_harmonicity_descriptors` | `audio/tasks/features_extraction/praat_parselmouth.py:698` | M | 13 | none | none |
| `praat_slope_tilt` | `audio/tasks/features_extraction/praat_parselmouth.py:756` | M | 13 | none | none |
| `praat_cpp_descriptors` | `audio/tasks/features_extraction/praat_parselmouth.py:938` | M | 13 | `settings=DEFAULT_CPPS_SETTINGS` | `DEFAULT_CPPS_SETTINGS=CppsSettings()` |
| `praat_f1f2_formants_bandwidths` | `audio/tasks/features_extraction/praat_parselmouth.py:1052` | M | 13 | `max_formants=5`, `maximum_formant_hz=5000.0`, `window_length=0.025`, `pre_emphasis_from_hz=50.0` | none |
| `praat_spectral_moments` | `audio/tasks/features_extraction/praat_parselmouth.py:1173` | M | 13 | none | none |
| `praat_audio_duration` | `audio/tasks/features_extraction/praat_parselmouth.py:1293` | M | 13 | none | none |
| `praat_jitter` | `audio/tasks/features_extraction/praat_parselmouth.py:1340` | M | 13 | none | none |
| `praat_shimmer` | `audio/tasks/features_extraction/praat_parselmouth.py:1396` | M | 13 | none | none |
| `praat_praat_parselmouth_features_from_audios` | `audio/tasks/features_extraction/praat_parselmouth.py:1455` | M | 13 | `time_step=0.005`, `window_length=0.025`, `pitch_unit='Hertz'`, `search_floor_hz=50.0`, `search_ceiling_hz=600.0`, `pitch_floor_divisor=DEFAULT_PITCH_FLOOR_DIVISOR`, `pitch_ceiling_quartile_multiplier=…`, `pitch_pinned_percentile=DEFAULT_PITCH_PINNED_PERCENTILE`, `pitch_excursion_multiplier=DEFAULT_PITCH_EXCURSION_MULTIPLIER`, `pitch_pinned_octave_ratio=DEFAULT_PITCH_PINNED_OCTAVE_RATIO`, `cpps=DEFAULT_CPPS_SETTINGS`, `speech_rate=True`, `intensity_descriptors=True`, `harmonicity_descriptors=True`, `formants=True`, `spectral_moments=True`, `pitch=True`, `slope_tilt=True`, `cpp_descriptors=True`, `duration=True`, `jitter=True`, `shimmer=True`, `n_jobs=1`, `backend='sequential'`, `verbose=0`, `cache_dir=None` | `DEFAULT_PITCH_FLOOR_DIVISOR=1.5`, `DEFAULT_PITCH_CEILING_QUARTILE_MULTIPLIER=2.5`, `DEFAULT_PITCH_PINNED_PERCENTILE=95.0`, `DEFAULT_PITCH_EXCURSION_MULTIPLIER=1.5`, `DEFAULT_PITCH_PINNED_OCTAVE_RATIO=2.0`, `DEFAULT_CPPS_SETTINGS=CppsSettings()` |
| `opensmile_features` | `audio/tasks/features_extraction/opensmile.py:74` | M | 13 | `feature_set='eGeMAPSv02'`, `feature_level='Functionals'` | none |
| `phonation_hnr_track` | `audio/tasks/phonation/api.py:108` | M | 13 | none | none |
| `phonation_period_marks` | `audio/tasks/phonation/api.py:146` | M | 13 | none | none |
| `phonation_f0_track` | `audio/tasks/phonation/api.py:192` | M | 13 | none | none |
| `phonation_formant_track` | `audio/tasks/phonation/api.py:241` | M | 13 | none | none |
| `torchaudio_pitch` | `audio/tasks/features_extraction/torchaudio.py:230` | M | Phase 5 | `freq_low=80`, `freq_high=500` | `TORCHAUDIO_AVAILABLE=torchaudio_available()` |
| `voice_phonation_pitch` | `audio/workflows/triage/voice_phonation.py:97` | T | deferred (triage) | none | none |

### C-6: `audio.classify`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `classify_audios` | `audio/tasks/classification/api.py:40` | M | 16 | `win_length=None`, `hop_length=None`, `top_k=None` | none |
| `classify_audios_yamnet` | `audio/tasks/classification/yamnet.py:1` | M | 16 | none | none |
| `classify_emotions` | `audio/tasks/classification/speech_emotion_recognition/api.py:605` | M | 16 | none | none |
| `classify_emotions_emotion2vec` | `audio/tasks/classification/speech_emotion_recognition/emotion2vec.py:145` | M | Phase 5 | `threads=3` | `SAMPLE_RATE=16000`, `_WORKER='\nimport json\nimport sys\nimport …` |
| `hear_events` | `audio/tasks/health_acoustics/api.py:228` | M | Phase 5 | `model='hear-event-detector'`, `hop_length=DEFAULT_DETECTION_HOP_SECONDS`, `top_k=None` | `DEFAULT_DETECTION_HOP_SECONDS=0.25` |

### C-7: `audio.speech_to_text`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `speech_to_text` | `packages/senselab/src/senselab/_api/declarations.py:38` | M | 1b | none | none |
| `transcribe_audios` | `audio/tasks/speech_to_text/api.py:59` | M | Phase 3 | `language=None` | `_NEMO_PREFIXES=('nvidia/stt_', 'nvidia/conformer')`, `_CANARY_PREFIXES=('nvidia/canary-',)`, `_QWEN_ASR_PREFIXES=('Qwen/Qwen3-ASR', 'drivendata/…`, `_CRISPER_PREFIXES=('nyralabs/CrisperWhisper2.0',)`, `_GRANITE_PREFIXES=('ibm-granite/granite-speech-',)`, `_TIMESTAMP_LESS_HF_MODELS=()` |
| `transcribe_canary_qwen` | `audio/tasks/speech_to_text/canary_qwen.py:1` | M | 18 | none | none |
| `transcribe_qwen` | `audio/tasks/speech_to_text/qwen.py:1` | M | 19 | none | none |
| `transcribe_granite` | `audio/tasks/speech_to_text/granite.py:1` | M | Phase 5 | none | none |
| `transcribe_nemo` | `audio/tasks/speech_to_text/nemo.py:1` | M | Phase 5 | none | none |

### C-8: `audio.word_consensus`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `fuse_word_streams` | `audio/tasks/speech_to_text_ensemble/api.py:210` | M | Phase 5 | `weights=None`, `slot_overlap=0.3`, `slot_mid_tol_s=0.15`, `winner_margin=0.66`, `alternate_min_share=0.15`, `min_corroboration=MIN_CORROBORATION`, `speaker_at=None`, `calibrator=None`, `text_similarity=None`, `columns=None` | `MIN_CORROBORATION=MIN_EVIDENCE_WEIGHT` |
| `fuse_consensus_words` | `audio/workflows/audio_analysis/asr.py:194` | M | not migrated | `policy=None` | none |
| `adaptive_fuse_words` | `audio/workflows/audio_analysis/adaptive/fusion.py:58` | M | not migrated | `speaker_at=None`, `calibrator=None` | none |
| `consensus_align_sources` | `audio/workflows/triage/consensus.py:443` | T | deferred (triage) | `duration_s=None` | `ALGORITHM='star_sequence_alignment'`, `SOURCE_ORDER='lexicographic_by_source_name'`, `TIME_FIT='…`, `CONSENSUS_VERSION=2`, `NORMALISATION='casefold; keep alphanumerics and …`, `ROUTINE='senselab.audio.workflows.triage.…` |
| `consensus_arbitrate_time` | `audio/workflows/triage/consensus.py:720` | T | deferred (triage) | `off_limits=()`, `duration_s=None` | none |
| `word_arbitration` | `audio/workflows/triage/word_arbitration.py:201` | T | deferred (triage) | `off_limits=()`, `duration_s=None` | none |

### C-9: `audio.background_floor`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `global_floor_dbfs` | `audio/tasks/envelope/api.py:187` | M | Phase 5 | none | none |
| `estimate_noise_floor` | `audio/workflows/audio_analysis/noise_floor.py:257` | M | Phase 5 | `target_active=None`, `profile=None`, `recorder_floor_db=None` | none |
| `estimate_band_floor_db` | `audio/workflows/audio_analysis/noise_floor.py:134` | M | Phase 5 | `quantile=0.1`, `max_iterations=3`, `event_exclusion_db=6.0`, `apply_bias_correction=True` | none |
| `own_floor` | `audio/workflows/triage/background_model.py:638` | T | deferred (triage) | `p=None` | none |
| `background_hum` | `audio/workflows/triage/background_model.py:429` | T | deferred (triage) | none | none |
| `background_impulses` | `audio/workflows/triage/background_model.py:283` | T | deferred (triage) | none | none |

### C-10: `audio.speaker_enrollment`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `estimate_speaker_embedding` | `audio/tasks/speaker_embeddings/api.py:142` | M | 20c | `model=None`, `window_s=PROFILE_WINDOW_S`, `hop_s=PROFILE_HOP_S`, `aggregator='spherical_mean'`, `reject_contamination=False`, `created_at=None`, `file_ids=None` | `PROFILE_WINDOW_S=2.0`, `PROFILE_HOP_S=1.0` |
| `enroll_session` | `audio/workflows/triage/cohort_stage.py:1153` | T | deferred (triage) | `parameters=None` | `SCOPE_SESSION='session'` |
| `enroll_participant` | `audio/workflows/triage/cohort_stage.py:1266` | T | deferred (triage) | `parameters=None` | `SCOPE_SESSION='session'`, `SCOPE_PARTICIPANT='participant'` |

### C-11: `pipelines/voice_activity.py`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `detect_voice_activity` | `audio/tasks/voice_activity_detection/api.py:27` | M | 19b | `model=None` | none |
| `loudness_confidence_track` | `audio/workflows/audio_analysis/acoustic.py:105` | M | not migrated | `hop_s=0.1` | none |
| `adaptive_speech_posteriors` | `audio/workflows/audio_analysis/adaptive/backends.py:195` | M | not migrated | none | none |
| `qc_voice_activity_detection` | `audio/tasks/quality_control/metrics.py:596` | M | Phase 5 | none | none |

### C-12: `audio.redact`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `plan_redactions` | `audio/tasks/redaction/api.py:29` | M | 29a | none | none |
| `apply_redactions` | `audio/tasks/redaction/api.py:71` | M | 29a | `bleep_hz=None` | none |

### C-13: `signal.channels`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `downmix_audios_to_mono` | `audio/tasks/preprocessing/preprocessing.py:100` | M | 11a | none | none |
| `select_channel_from_audios` | `audio/tasks/preprocessing/preprocessing.py:135` | M | 11a | none | none |

### C-14: `signal.windows`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `window_starts` | `packages/senselab/src/senselab/audio/tasks/speaker_embeddings/windowing.py:22` | M | 11c | none | none |
| `squim_plan_windows` | `audio/tasks/features_extraction/torchaudio_squim.py:53` | M | 11c | `short_tail='fold'` | `_EPS=1e-09` |
| `task_squim_windows` | `audio/workflows/triage/task_squim.py:121` | T | deferred (triage) | none | none |
| `hear_scan_windows` | `audio/tasks/health_acoustics/hear.py:619` | M | Phase 5 | none | `HEAR_WINDOW_SAMPLES=32000` |
| `hear_centred_windows` | `audio/tasks/health_acoustics/hear.py:648` | M | Phase 5 | none | `HEAR_SAMPLING_RATE=16000`, `HEAR_WINDOW_SAMPLES=32000` |

### C-15: `signal.activity`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `propose_spans` | `audio/tasks/spans/api.py:42` | M | 12a | none | none |
| `adaptive_propose_regions` | `audio/workflows/audio_analysis/adaptive/regions.py:11` | M | not migrated | none | none |

### C-16: `signal.spans`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `group_extents_into_runs` | `audio/tasks/spans/api.py:223` | M | 12a | none | none |
| `speaker_share_merge` | `audio/workflows/triage/speaker_share.py:16` | T | deferred (triage) | none | none |
| `speaker_share_subtract` | `audio/workflows/triage/speaker_share.py:34` | T | deferred (triage) | none | none |

### C-17: `labels.membership`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `label_membership` | `audio/workflows/triage/label_membership.py:35` | T | deferred (triage) | none | none |
| `top_label` | `audio/tasks/classification/label_scores.py:50` | M | 16 | none | none |
| `level_probe_top_k_labels` | `audio/tasks/classification/level_probe.py:71` | M | 16 | none | none |
| `classification_window_top1` | `audio/workflows/audio_analysis/harvesters.py:366` | M | not migrated | none | none |

### C-18: `labels.ontology`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `load_classifier_ontology` | `audio/workflows/triage/classifier_ontology.py:112` | T | deferred (triage) | `path=None` | none |
| `corroboration_sets` | `audio/workflows/triage/classifier_ontology.py:146` | T | deferred (triage) | `path=None` | none |
| `source_category_map` | `audio/workflows/audio_analysis/sound_sources.py:59` | M | Phase 5 | none | `_MAP_RESOURCE='audioset_source_map.json'` |
| `harvest_source_categories` | `audio/workflows/audio_analysis/sound_sources.py:175` | M | Phase 5 | none | `SOURCE_CATEGORIES=('speech', 'people', 'machine', '…` |
| `window_label_mass` | `audio/workflows/audio_analysis/sound_sources.py:94` | M | Phase 5 | none | none |
| `scene_composition` | `audio/workflows/audio_analysis/l1_plot.py:107` | M | Phase 5 | `hop_s=0.1`, `categories=None` | none |
| `target_labels_for` | `audio/workflows/audio_analysis/background_mask.py:214` | M | not migrated | none | `TARGET_EVENT_LABELS={'breath': ('Breathing', 'Wheeze', '…` |

### C-19: `audio.speaker_similarity`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `verify_speaker` | `audio/tasks/speaker_verification/speaker_verification.py:19` | M | 20c | `model=None`, `threshold=0.25` | `TRAINING_SAMPLE_RATE=16000` |
| `centred_cosine_similarity` | `audio/tasks/health_acoustics/api.py:310` | M | 20c | `reference=None`, `mean=None` | none |

### C-20: `signal.resample`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `resample_audios` | `audio/tasks/preprocessing/preprocessing.py:36` | `87401965` (#660) | 1b | `lowcut=None`, `order=4` | `RESAMPLE_KAISER_PARAMS={'lowpass_filter_width': 64, 'rolloff':…` |

### C-21: `signal.crop`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `chunk_audios` | `audio/tasks/preprocessing/preprocessing.py:171` | M | 11a | none | none |
| `extract_segments` | `audio/tasks/preprocessing/preprocessing.py:229` | M | 11a | none | none |
| `adaptive_crop` | `audio/workflows/audio_analysis/adaptive/audio_io.py:104` | M | not migrated | none | `TARGET_SR=16000` |
| `task_audio_cut` | `audio/workflows/triage/task_audio.py:202` | T | deferred (triage) | none | none |

### C-22: `audio.diarize`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `diarize` | `packages/senselab/src/senselab/_api/declarations.py:60` | M | 1b | none | none |
| `diarize_audios` | `audio/tasks/speaker_diarization/api.py:65` | M | Phase 3 | `model=None`, `num_speakers=None`, `min_speakers=None`, `max_speakers=None`, `exclusive=True`, `max_new_tokens=None` | `_SORTFORMER_PREFIXES=('nvidia/diar',)`, `_VIBEVOICE_PREFIXES=('microsoft/VibeVoice-ASR',)`, `_CHILD_ADULT_PREFIXES=('AlexXu811/whisper-child-adult',)`, `_MOSS_PREFIXES=('OpenMOSS-Team/MOSS-Transcribe-…`, `_DIARIZEN_PREFIXES=('BUT-FIT/diarizen',)` |
| `diarize_sortformer` | `audio/tasks/speaker_diarization/nvidia.py:118` | M | 18 | `model=None` | `_NEMO_VENV='nemo-diarization'`, `_NEMO_REQUIREMENTS=['nemo_toolkit[asr]', 'torch>=2.8,<2.9'…`, `_NEMO_PYTHON='3.12'`, `_WORKER_SCRIPT='\nimport json\nimport sys\nfrom …` |
| `diarize_diarizen` | `audio/tasks/speaker_diarization/diarizen.py:178` | M | Phase 5 | `model=None` | `_DIARIZEN_EMBEDDING_MODEL='pyannote/wespeaker-voxceleb-resnet34-…`, `_DIARIZEN_VENV='diarizen'`, `_DIARIZEN_REQUIREMENTS=['diarizen @ git+https://github.com/…`, `_DIARIZEN_PYTHON='3.12'`, `_DIARIZEN_DEFAULT_MODEL='BUT-FIT/diarizen-wavlm-large-s80-md'`, `_WORKER_SCRIPT='\nimport json\nimport sys\n\ntry:\n   …` |
| `diarize_moss` | `audio/tasks/speaker_diarization/moss.py:132` | M | Phase 5 | `model=None`, `max_new_tokens=4096` | `_MOSS_VENV='moss-transcribe-diarize'`, `_MOSS_REQUIREMENTS=['moss-transcribe-diarize @ git+https:/…`, `_MOSS_PYTHON='3.12'`, `_WORKER_SCRIPT='\nimport json\nimport sys\n\ntry:\n   …` |
| `diarize_vibevoice` | `audio/tasks/speaker_diarization/vibevoice.py:140` | M | Phase 5 | `model=None`, `max_new_tokens=4096` | none |

### C-23: `audio.align`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `align_words_mms_fa` | `audio/tasks/forced_alignment/mms_fa.py:24` | M | 19 | `timeout_s=600.0` | `TARGET_SR=16000` |
| `adaptive_consensus_align` | `audio/workflows/audio_analysis/adaptive/backends.py:285` | M | not migrated | `timeout_s=600.0`, `backend='qwen'`, `aligner_model='Qwen/Qwen3-ForcedAligner-0.6B'` | none |
| `align_transcriptions` | `audio/tasks/forced_alignment/forced_alignment.py:691` | M | Phase 5 | `levels_to_keep={'asr': False, 'word': False, 'char': …`, `aligner_model=None` | `_ALIGNER_CACHE={}` |

### C-24: `audio.enhance`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `enhance_audios` | `audio/tasks/speech_enhancement/api.py:25` | M | 17 | `model=None`, `parameters=None` | `_DRIFTSE_MODEL_PREFIX='LIANGXU123/DriftSE'` |
| `enhance_clearvoice` | `audio/tasks/speech_enhancement/clearvoice.py:21` | M | Phase 5 | `timeout_s=None` | `CLEARVOICE_ENHANCEMENT_TASK='speech_enhancement'` |
| `enhance_driftse` | `audio/tasks/speech_enhancement/driftse.py:331` | M | Phase 5 | `seed=0`, `sigma=_DRIFTSE_DEFAULT_SIGMA`, `variant=_DRIFTSE_DEFAULT_VARIANT`, `chunk_s=20.0`, `overlap_s=2.0`, `timeout_s=None` | `_DRIFTSE_VENV='driftse'`, `_DRIFTSE_PYTHON='3.11'`, `_DRIFTSE_REQUIREMENTS=['torch>=2.3', 'torchaudio>=2.3', '…`, `_DRIFTSE_REPO_URL='https://github.com/LiangXu123/DriftSE.…`, `_DRIFTSE_COMMIT='…`, `_DRIFTSE_CHECKPOINT_ENV='SENSELAB_DRIFTSE_CHECKPOINT'`, `_DRIFTSE_VARIANTS={'distillhubert_three_layers_with_z': (…`, `_DRIFTSE_DEFAULT_VARIANT='distillhubert_three_layers_with_z'`, `_DRIFTSE_DEFAULT_SIGMA=0.01`, `_WORKER_SCRIPT='\nimport json\nimport subprocess as …` |

### C-25: `audio.speech_quality`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `squim_objective` | `audio/tasks/features_extraction/torchaudio_squim.py:137` | M | Phase 5 | `window_s=DEFAULT_WINDOW_S`, `min_window_s=DEFAULT_MIN_WINDOW_S`, `start_s=None`, `end_s=None`, `floor_s=DEFAULT_FLOOR_S` | `TORCHAUDIO_AVAILABLE=torchaudio_available()`, `DEFAULT_WINDOW_S=10.0`, `DEFAULT_MIN_WINDOW_S=3.0`, `DEFAULT_FLOOR_S=0.0`, `OBJECTIVE_HEADS=('stoi', 'pesq', 'si_sdr')` |
| `squim_subjective` | `audio/tasks/features_extraction/torchaudio_squim.py:229` | M | Phase 5 | none | `TORCHAUDIO_AVAILABLE=torchaudio_available()` |
| `speechscore` | `audio/tasks/features_extraction/clearvoice_speechscore.py:257` | M | Phase 5 | `reference_audios=None`, `metrics=None`, `score_rate=16000`, `timeout_s=None` | `_WORKER_SCRIPT='\nimport json\nimport os\nimport sys\…` |

### C-26: `signal.detect_peaks`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `detect_change_points` | `audio/workflows/audio_analysis/adaptive/identity_repair.py:81` | M | not migrated | none | none |
| `turn_taking_find_peaks` | `audio/tasks/turn_taking_projection/measures.py:186` | M | Phase 5 | none | none |

### C-27: `audio.loudness`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `lufs_track` | `audio/workflows/audio_analysis/acoustic.py:50` | M | Phase 5 | `hop_s=0.1` | `LUFS_FLOOR=-90.0` |
| `integrated_lufs` | `audio/workflows/audio_analysis/level.py:138` | M | Phase 5 | none | none |
| `loudness_range_lu` | `audio/workflows/audio_analysis/level.py:159` | M | Phase 5 | none | `_LRA_ABS_GATE_LUFS=-70.0`, `_LRA_REL_GATE_LU=-20.0` |
| `true_peak_dbtp` | `audio/workflows/audio_analysis/level.py:191` | M | Phase 5 | none | `_TRUE_PEAK_OVERSAMPLE=4` |

### C-28: `audio.uncertainty.speaker_count`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `occupancy_count_posterior` | `audio/workflows/audio_analysis/occupancy.py:185` | M | not migrated | none | none |
| `occupancy_count_posterior_in_window` | `audio/workflows/audio_analysis/occupancy.py:255` | M | not migrated | `step=0.01` | none |
| `speaker_count_posterior` | `audio/workflows/audio_analysis/speaker_identity.py:117` | M | not migrated | `gates=None`, `multimodal_threshold=0.15` | none |

### C-29: `audio.speaker_harmonize`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `harmonize_speaker_labels` | `audio/workflows/audio_analysis/harmonize.py:214` | M | not migrated | `centroids=None`, `min_similarity=MIN_CENTROID_SIMILARITY` | `MIN_CENTROID_SIMILARITY=0.5` |
| `harmonize_from_diarization` | `audio/workflows/audio_analysis/harmonize.py:309` | M | not migrated | `per_window_embeddings=None`, `min_similarity=MIN_CENTROID_SIMILARITY` | `MIN_CENTROID_SIMILARITY=0.5` |
| `assign_unified_clusters` | `audio/workflows/audio_analysis/clustering.py:86` | M | not migrated | `cosine_threshold=0.5`, `cross_group_threshold=0.75` | `K=TypeVar('K')` |
| `bind_labels` | `audio/workflows/audio_analysis/identity_binding.py:34` | M | not migrated | none | none |

### C-30: `audio.speaker_clusters`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `cluster_pass_speakers` | `audio/workflows/audio_analysis/embeddings.py:97` | M | not migrated | `n_clusters_max=6`, `min_windows_for_clustering=4`, `coherent_silhouette_threshold=0.1`, `failures=None`, `failure_key='embedding_clustering'`, `is_speech_per_window=None`, `algorithm='spectral'` | none |
| `derive_window_clusters` | `audio/workflows/audio_analysis/speech_presence_link.py:377` | M | not migrated | none | none |

### C-31: `audio.speaker_change`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `speaker_change_series` | `audio/workflows/audio_analysis/joint.py:45` | M | Phase 5 | none | none |
| `change_point_trajectory` | `audio/workflows/audio_analysis/adaptive/identity_repair.py:53` | M | Phase 5 | none | none |

### C-32: `audio.speaker_presence`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `per_speaker_presence` | `audio/workflows/audio_analysis/identity_binding.py:98` | M | not migrated | none | none |
| `per_speaker_tracks` | `audio/workflows/audio_analysis/speaker.py:646` | M | not migrated | `speaker_ids=None`, `silent_cluster_id=SILENT_CLUSTER_ID` | `SILENT_CLUSTER_ID='SIL'` |
| `build_speech_presence_tracks` | `audio/workflows/audio_analysis/speaker_identity.py:616` | M | not migrated | `round_index=0`, `resolution_kind='unresolved'` | none |

### C-33: `audio.uncertainty.fold`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `fuse_axis` | `audio/workflows/audio_analysis/fuse.py:317` | M | not migrated | `aggregator='mean'`, `weight_basis=None`, `round_index=0` | none |
| `fuse_rounds` | `audio/workflows/audio_analysis/fuse.py:1185` | M | not migrated | `aggregator='mean'`, `weight_basis=None`, `mask_regions=()`, `speaker_claims=None`, `max_rounds=1`, `tolerance=0.001`, `speaker_assignment=None`, `untried_actions=None` | none |
| `apply_aggregator` | `audio/workflows/audio_analysis/aggregators.py:25` | M | not migrated | `weights=None` | `AGGREGATORS=('min', 'mean', 'harmonic_mean', '…` |

### C-34: `audio.uncertainty.converged`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `round_converged` | `audio/workflows/audio_analysis/rounds.py:101` | M | not migrated | `tolerance=0.001`, `field='uncertainty'` | none |
| `detect_non_convergence` | `audio/workflows/audio_analysis/rounds.py:160` | M | not migrated | none | none |
| `assess_convergence` | `audio/workflows/audio_analysis/rounds.py:250` | M | not migrated | `tolerance=EPISTEMIC_TOLERANCE`, `max_rounds=DEFAULT_MAX_ROUNDS`, `cycle_window=DEFAULT_CYCLE_WINDOW` | `DEFAULT_MAX_ROUNDS=10`, `EPISTEMIC_TOLERANCE=0.001`, `DEFAULT_CYCLE_WINDOW=4` |

### C-35: `audio.uncertainty.support`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `bucket_corroboration` | `audio/workflows/audio_analysis/support.py:120` | M | not migrated | none | none |
| `signal_support` | `audio/workflows/audio_analysis/support.py:179` | M | not migrated | `floor=SUPPORT_FLOOR` | `SUPPORT_FLOOR=MIN_EVIDENCE_WEIGHT` |
| `corroboration_in_bucket` | `audio/workflows/audio_analysis/adaptive/corroboration.py:65` | M | not migrated | none | none |
| `corroboration_over_span` | `audio/workflows/audio_analysis/adaptive/corroboration.py:76` | M | not migrated | none | none |

### C-36: `audio.uncertainty.scene_degradation`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `snr_degradation` | `audio/workflows/audio_analysis/degradation.py:66` | M | not migrated | `clean_db=DEFAULT_ANCHORS['snr_clean_db']`, `floor_db=DEFAULT_ANCHORS['snr_floor_db']` | `DEFAULT_ANCHORS={'snr_clean_db': 25.0, 'snr_floor_db': …` |
| `reverb_degradation` | `audio/workflows/audio_analysis/degradation.py:76` | M | not migrated | `clean_db=DEFAULT_ANCHORS['c50_clean_db']`, `floor_db=DEFAULT_ANCHORS['c50_floor_db']` | `DEFAULT_ANCHORS={'snr_clean_db': 25.0, 'snr_floor_db': …` |
| `bandwidth_degradation` | `audio/workflows/audio_analysis/degradation.py:86` | M | not migrated | none | none |
| `clip_degradation` | `audio/workflows/audio_analysis/degradation.py:110` | M | not migrated | none | none |
| `scene_degradation` | `audio/workflows/audio_analysis/degradation.py:129` | M | not migrated | `calibration=None` | `DEFAULT_ANCHORS={'snr_clean_db': 25.0, 'snr_floor_db': …`, `SNR_PREFERENCE=('snr_brouhaha_db', '…` |
| `linear_db_to_unit` | `audio/workflows/audio_analysis/calibration.py:62` | M | not migrated | none | none |

### C-37: `audio.uncertainty.background_mask`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `build_mask` | `audio/workflows/audio_analysis/background_mask.py:267` | M | not migrated | `long_window_s=10.24` | none |

### C-38: `audio.phone_events`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `extract_ppg_segments` | `audio/tasks/features_extraction/ppg.py:481` | M | Phase 5 | none | none |
| `ppg_phone_events` | `audio/tasks/features_extraction/ppg_events.py:170` | M | Phase 5 | `frame_rate=None`, `phones=PHONEME_LABELS`, `level=0.8` | none |

### C-39: `metrics.wer`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `wer` | `packages/senselab/src/senselab/metrics/wer.py:30` | M | Phase 5 | none | none |
| `calculate_wer` | `audio/tasks/speech_to_text_evaluation/utils.py:74` | M | Phase 5 | none | none |
| `calculate_mer` | `audio/tasks/speech_to_text_evaluation/utils.py:96` | M | Phase 5 | none | none |
| `calculate_wil` | `audio/tasks/speech_to_text_evaluation/utils.py:117` | M | Phase 5 | none | none |
| `calculate_wip` | `audio/tasks/speech_to_text_evaluation/utils.py:138` | M | Phase 5 | none | none |
| `calculate_cer` | `audio/tasks/speech_to_text_evaluation/utils.py:159` | M | Phase 5 | none | none |

### C-40: `metrics.der`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `der` | `packages/senselab/src/senselab/metrics/der.py:39` | M | Phase 5 | none | none |
| `calculate_diarization_error_rate` | `audio/tasks/speaker_diarization_evaluation/utils.py:16` | M | Phase 5 | `greedy=False`, `return_speaker_mapping=False`, `detailed=False` | none |

### C-41: `audio.augment`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `augment_audios` | `audio/tasks/data_augmentation/api.py:27` | M | Phase 5 | none | none |
| `augment_audiomentations` | `audio/tasks/data_augmentation/audiomentations.py:17` | M | Phase 5 | none | none |
| `augment_torch_audiomentations` | `audio/tasks/data_augmentation/torch_audiomentations.py:18` | M | Phase 5 | none | none |

### C-42: `audio.separate`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `separate_audios` | `audio/tasks/source_separation/api.py:41` | M | Phase 5 | `model=None`, `n_sources=2`, `mode=_MODE_SPEECH_SOUND`, `source_classes=None`, `parameters=None`, `seed=17`, `diffusion_steps=_DIFFUSION_STEPS`, `timeout_s=None` | `_UNASDIFF_MODEL_PREFIX='sensein/unasdiff'`, `_MODE_SPEECH_SOUND='speech_sound'`, `_MODE_SPEECH_SPEECH='speech_speech'`, `_VALID_MODES=(_MODE_SPEECH_SOUND, _MODE_SOUND_SOUND,…` |
| `separate_clearvoice` | `audio/tasks/source_separation/clearvoice.py:24` | M | Phase 5 | `timeout_s=None` | `CLEARVOICE_SEPARATION_TASK='speech_separation'` |
| `separate_unasdiff` | `audio/tasks/source_separation/unasdiff.py:748` | M | Phase 5 | `mode=_MODE_SPEECH_SOUND`, `checkpoint_dir=None`, `seed=17`, `diffusion_steps=_DIFFUSION_STEPS`, `timeout_s=None`, `source_classes=None` | `_UNASDIFF_VENV='unasdiff'`, `_UNASDIFF_PYTHON='3.10'`, `_UNASDIFF_MAX_CUDA_VERSION=(12, 4)`, `_UNASDIFF_REQUIREMENTS=['torch==2.6.0', 'torchaudio==2.6.0', '…`, `_UNASDIFF_REPO_URL='https://github.com/RunwuShi/unasdiff.…`, `_UNASDIFF_COMMIT='…`, `_MODE_SPEECH_SOUND='speech_sound'`, `_MAX_SOURCES=3`, `_TARGET_SR=16000`, `_WINDOW_S=4.0`, `_OVERLAP_S=2.0`, `_DIFFUSION_STEPS=200`, `_COMPATIBLE_DEVICES=(DeviceType.CUDA, DeviceType.CPU, …`, `_WORKER_SCRIPT='\nimport json\nimport subprocess as …` |

### C-43: `audio.super_resolve`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `super_resolve_audios` | `audio/tasks/speech_super_resolution/api.py:21` | M | Phase 5 | `model=None`, `parameters=None` | `DEFAULT_SUPER_RESOLUTION_MODEL=clearvoice_models_for_task(…` |
| `super_resolve_clearvoice` | `audio/tasks/speech_super_resolution/clearvoice.py:20` | M | Phase 5 | `timeout_s=None` | `CLEARVOICE_SUPER_RESOLUTION_TASK='speech_super_resolution'` |

### C-44: `audio.synthesize`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `synthesize_texts` | `audio/tasks/text_to_speech/api.py:19` | M | Phase 5 | `model=None`, `language=None`, `targets=None` | `_QWEN_TTS_PREFIXES=('Qwen/Qwen3-TTS',)` |
| `synthesize_qwen` | `audio/tasks/text_to_speech/qwen_tts.py:228` | M | Phase 5 | `model=None`, `language='Auto'`, `speaker=None`, `instruct=None` | `_QWEN_TTS_VENV='qwen-tts'`, `_QWEN_TTS_PYTHON='3.12'`, `_QWEN_TTS_REQUIREMENTS=['qwen-tts==0.1.1', 'torch>=2.6', '…`, `_QWEN_TTS_DEFAULT_MODEL='Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice'`, `_WORKER_SCRIPT='\nimport json\nimport sys\n\ntry:\n   …` |

### C-45: `signal.spectrogram`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `torchaudio_spectrogram` | `audio/tasks/features_extraction/torchaudio.py:20` | M | Phase 5 | `n_fft=1024`, `win_length=None`, `hop_length=None` | `TORCHAUDIO_AVAILABLE=torchaudio_available()` |
| `torchaudio_mel_spectrogram` | `audio/tasks/features_extraction/torchaudio.py:60` | M | Phase 5 | `n_fft=1024`, `win_length=None`, `hop_length=None`, `n_mels=128` | `TORCHAUDIO_AVAILABLE=torchaudio_available()` |
| `torchaudio_mfcc` | `audio/tasks/features_extraction/torchaudio.py:107` | M | Phase 5 | `n_mfcc=40`, `n_ftt=400`, `win_length=None`, `hop_length=None`, `n_mels=128` | `TORCHAUDIO_AVAILABLE=torchaudio_available()` |
| `torchaudio_mel_filter_bank` | `audio/tasks/features_extraction/torchaudio.py:154` | M | Phase 5 | `n_mels=128`, `n_fft=1024`, `win_length=None`, `hop_length=None` | `TORCHAUDIO_AVAILABLE=torchaudio_available()` |
| `spectrogram_db` | `audio/workflows/audio_analysis/l1_plot.py:72` | M | Phase 5 | `n_fft=1024`, `hop_s=0.01`, `floor_db=-80.0` | none |

### C-46: `signal.segment`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `segments_between_change_points` | `audio/tasks/spans/api.py:185` | M | Phase 5 | none | none |
| `pause_aware_boundaries` | `audio/tasks/preprocessing/silence_segmentation.py:186` | M | Phase 5 | `strategy='dp'`, `min_pause_s=DEFAULT_MIN_PAUSE_S`, `silence_percentile=DEFAULT_SILENCE_PERCENTILE`, `cut_penalty=DEFAULT_CUT_PENALTY`, `energy_frame_s=DEFAULT_ENERGY_FRAME_S` | `DEFAULT_MIN_PAUSE_S=0.2`, `DEFAULT_SILENCE_PERCENTILE=15.0`, `DEFAULT_CUT_PENALTY=0.2`, `DEFAULT_ENERGY_FRAME_S=0.02` |

### C-47: `audio.uncertainty.evidence_pool`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `evidence_signal_names` | `audio/workflows/audio_analysis/support.py:238` | M | not migrated | none | `_FRAME_VOTER_PREFIX='frame_'`, `_ACOUSTIC_VOTER_PREFIX='acoustic_'` |
| `independent_presence_pool` | `audio/workflows/audio_analysis/adaptive/corroboration.py:43` | M | not migrated | none | none |

### C-48: `audio.session_floor`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `session_floor_db` | `audio/workflows/triage/background_model.py:668` | T | deferred (triage) | `p=None` | none |
| `session_background` | `audio/workflows/triage/session_background.py:197` | T | deferred (triage) | `p=None` | `NO_FOREGROUND='not applicable: no foreground'`, `NO_SPEECH_TASK='no qualifying speech task'`, `SPEECH_RESIDUAL_SOURCE='speech_residual'`, `FRAME_SETS=('whole', 'speech', 'non_speech')` |
| `cross_recording_baseline` | `audio/workflows/audio_analysis/noise_floor.py:598` | M | not migrated | none | none |

### C-49: `video.standardize`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `standardize_video_encoding` | `video/tasks/standardize_encoding/api.py:504` | `4e2a8237` | 29d | `profile='archival'`, `resolution_mode='fit'`, `resolution_multiple=2`, `fps=None`, `audio_rate=None`, `audio_channels=None`, `crf=23`, `threads=4`, `backend='libx264'`, `allow_copy=True`, `verify=True`, `model=None`, `cache_dir=None`, `max_seconds=None` | `PROFILES` (`slow`, `veryfast` and NVENC `p7`, `p4`), `DEFAULT_CRF=23`, `DEFAULT_THREADS=4`, `DEFAULT_AUDIO_KBPS=192`, `MAX_KEYINT=300`, `PTS_TOLERANCE_MS=1.0`, `AUDIO_TOLERANCE_S=0.05`, `_TIMEOUT_S=43200` |

### C-50: `video.embeddings`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `extract_ssl_embeddings_from_video` | `video/tasks/ssl_embeddings/api.py:72` | `5807154f` | 29f | `device=None` | `POOLINGS=("mean",)`, `_HEX40` (the core's `ResolvedModel` checks a commit) |

### C-51: `metrics.interval_detection`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `seg_prf` | `video/tasks/event_localization/metrics.py:124` | `7dbff3ae` | 29g | `by_label=True` | `TIOUS` |
| `map_tal` | `video/tasks/event_localization/metrics.py:80` | `7dbff3ae` | Phase 5 | `thresholds=TIOUS`, `classes=None` | `TIOUS=(0.3, 0.4, 0.5, 0.6, 0.7)` |
| `binary_map` | `video/tasks/event_localization/metrics.py:110` | `7dbff3ae` | Phase 5 | `thresholds=TIOUS` | |
| `tiou` | `video/tasks/event_localization/metrics.py:19` | `7dbff3ae` | 29g | | |
| `presence` | `video/tasks/event_localization/metrics.py:196` | `7dbff3ae` | Phase 5 | | |
| `variant_confusion` | `video/tasks/event_localization/metrics.py:242` | `7dbff3ae` | Phase 5 | `iou=0.3` | |

### C-52: `metrics.event_detection`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `event_prf` | `video/tasks/event_localization/metrics.py:180` | `7dbff3ae` | 29g | `by_label=False` | |
| `event_pairs` | `video/tasks/event_localization/metrics.py:151` | `7dbff3ae` | 29g | `by_label=False` | |

### C-53: `video.localize_events`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `localize_events` | `video/tasks/event_localization/api.py:41` | `7dbff3ae` | 29h | `win_s=30.0`, `stride_s=20.0`, `gap_s=1.0`, `point_labels=()`, `min_win_s=4.0`, `strict=False` | |
| `build_prompt` | `video/tasks/event_localization/parsing.py:41` | `7dbff3ae` | 29h | | `PROMPT_HEAD`, `PROMPT_RULES` |
| `segment_list_schema` | `video/tasks/event_localization/parsing.py:63` | `7dbff3ae` | 29h | `extra=None`, `max_items=None` | |
| `parse_reply` | `video/tasks/event_localization/parsing.py:147` | `7dbff3ae` | 29h | `aliases=None`, `point_labels=()`, `strict=False` | `START_KEYS`, `END_KEYS`, `LABEL_KEYS`, `COUNT_KEYS` |
| `split_window` | `video/tasks/event_localization/windows.py:54` | `7dbff3ae` | 29h | `parts=2` | |
| `plan_windows` | `video/tasks/event_localization/windows.py:11` | `7dbff3ae` | 29h | `win_s=30.0`, `stride_s=20.0`, `min_tail_s=5.0` | |

### C-54: `signal.merge_windows`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `merge_windows` | `video/tasks/event_localization/merge.py:17` | `7dbff3ae` | 29h | `gap_s=1.0`, `min_len_s=0.0` | |
| `shift_segments` | `video/tasks/event_localization/windows.py:61` | `7dbff3ae` | 29h | | |

### C-55: `video.sample_frames`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `sample_frames` | `video/tasks/scene_description/sampling.py:197` | `156acfc2` | PR 828 | `interval_s=60.0`, `scene_threshold=0.3`, `max_frames=None`, `long_side=896`, `analysis_fps=2.0`, `min_scene_gap_s=2.0`, `keyframes_only=False` | |
| `iter_sampled_frames` | `video/tasks/scene_description/sampling.py:129` | `156acfc2` | PR 828 | the same | |
| `histogram_distance` | `video/tasks/scene_description/sampling.py:46` | `156acfc2` | PR 828 | `bins=16` | `_THUMB_SIZE=(64, 36)`, `_HIST_BINS=16` |

### C-56: `video.frame_metrics`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `frame_metrics` | `video/tasks/scene_description/cv_metrics.py:193` | `156acfc2` | PR 828 | `detect_faces=True`, `tiles=None` | the thresholds of `data/cv_metrics.yaml` |
| `colourfulness` | `video/tasks/scene_description/cv_metrics.py:63` | `156acfc2` | PR 828 | | |
| `near_black_fraction` | `video/tasks/scene_description/cv_metrics.py:80` | `156acfc2` | PR 828 | | the `near_black` thresholds |
| `find_bars` | `video/tasks/scene_description/cv_metrics.py:113` | `156acfc2` | PR 828 | | the `bars` thresholds |
| `camera_off_tiles` | `video/tasks/scene_description/cv_metrics.py:148` | `156acfc2` | PR 828 | | the `camera_off` threshold |
| `count_faces` | `video/tasks/scene_description/cv_metrics.py:178` | `156acfc2` | PR 828 | `min_face_fraction=0.04` | capability covered by `video.facial_affect` (#834, `n_faces`); a count-only task is #866 |

### C-57: `video.describe_scene`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `describe_frames` | `video/tasks/scene_description/describe.py:47` | `156acfc2` | PR 828 | `prompt=DESCRIBE_PROMPT`, `batch_size=8` | |
| `parse_scene_json` | `video/tasks/scene_description/schema.py:181` | `156acfc2` | PR 828 | | |
| `repair_prompt` | `video/tasks/scene_description/schema.py:157` | `156acfc2` | PR 828 | `max_chars=4000` | `REPAIR_PROMPT_TEMPLATE` |
| `TransformersVLMBackend` | `video/tasks/scene_description/backends.py:249` | `156acfc2` | PR 828 | | `DEFAULT_TRANSFORMERS_MODEL="Qwen/Qwen3-VL-4B-Instruct"` |
| `MLXVLMBackend` | `video/tasks/scene_description/backends.py:155` | `156acfc2` | #831 | | `DEFAULT_MLX_MODEL`, `_MLX_REQUIREMENTS`, `_MLX_PYTHON`, `_MLX_LOAD_TIMEOUT_S`, `_MLX_REQUEST_TIMEOUT_S` |
| `describe_video_scene` | `video/tasks/scene_description/api.py:71` | `156acfc2` | PR 828 | | |
| `describe_video_scenes` | `video/tasks/scene_description/api.py:160` | `156acfc2` | PR 828 | | |
| `default_backend` | `video/tasks/scene_description/backends.py:349` | `156acfc2` | #831 | | the MLX/transformers choice, with #831 (MLX backend) |

### C-58: `signal.changes`

| Member | At | Mark | Owner | Former defaults | Constants |
|---|---|---|---|---|---|
| `change_points` | `video/tasks/scene_description/aggregation.py:182` | `156acfc2` | PR 828 | `names=CHANGE_FIELDS` | `CHANGE_FIELDS=("layout", "n_tiles", "any_other_people_present")` |
| `summarise_categorical` | `video/tasks/scene_description/aggregation.py:138` | `156acfc2` | PR 828 | | |
| `summarise_numeric` | `video/tasks/scene_description/aggregation.py:159` | `156acfc2` | PR 828 | | |
| `aggregate` | `video/tasks/scene_description/aggregation.py:212` | `156acfc2` | PR 828 | | |

## Candidates found distinct or not a task

Each was a candidate (the plan's initial table, a name match, a shared input, or a verifier dispute) and is kept apart
for the reason given. A single-member task is ported by its owner as its own task and needs no merge.

| Candidate | At | Mark | Verdict |
|---|---|---|---|
| `audio_analysis/floors.py` (plan C-9) | `audio/workflows/audio_analysis/floors.py:13` | M | `MIN_EVIDENCE_WEIGHT`, the fold's weight floor, not a background level: a `data/` value of C-33 and C-35 (its literal breaches P-17 in 1.x: R-330) |
| `speaker_identity` (plan C-10) | `audio/workflows/audio_analysis/speaker_identity.py:495` | M | not an enrollment vector: `build_speaker_identity` is a composition over C-28 and C-29, `speaker_count_posterior` is C-28, `build_speech_presence_tracks` is C-32 |
| `harmonize_transcripts` | `audio/workflows/audio_analysis/harmonize.py:523` | M | a pairwise alignment of transcripts with its uncertainty, not a consensus `Transcript`: an asr-axis measure (Task 21) |
| `aligned_columns` | `audio/workflows/audio_analysis/asr.py:41` | M | not a task: a step inside `fuse_consensus_words`, C-8's library function |
| `intensity_mask` | `audio/workflows/audio_analysis/votes.py:151` | M | not a task: averages an existing mask over overlapping buckets, the grid library of Task 21 |
| `harvest_speech_presence_evidence` | `audio/workflows/audio_analysis/speech_presence.py:148` | M | reads per-tool outputs from a pass into per-bucket evidence: the `audio.uncertainty.speech_presence` vote (Task 21), not voice activity from audio |
| `apply_convergence_marks` | `audio/workflows/audio_analysis/adaptive/convergence.py:20` | M | per-bucket status transitions under policy and budget, not the convergence test: part of `audio.uncertainty.interventions` (Task 23) |
| `calibrate_cosine_uncertainty` | `audio/workflows/audio_analysis/embeddings.py:611` | M | reshapes a similarity into an uncertainty: its own task (Task 21) |
| `collapse_to_speech_prob` | `audio/tasks/voice_activity_detection/frame_posteriors.py:58` | M | reshapes a model's frame output: its own task (Task 21) |
| `estimate_recorder_floor_db` | `audio/workflows/audio_analysis/noise_floor.py:439` | M | the quietest of C-9's band floors: an output of `audio.noise_floor` (Phase 5, owner decision 33) |
| `detect_stationary_sources` | `audio/workflows/audio_analysis/noise_floor.py:456` | M | detection over C-9's band-floor records: an output of `audio.noise_floor` (Phase 5, owner decision 33) |
| `hum_of` (phonation) | `audio/workflows/triage/voice_phonation.py:223` | T | mains hum with the voice's f0 harmonics excluded: needs an f0 track input, so not C-9's hum (Task 27a) |
| `find_bursts` | `audio/workflows/triage/breath_pattern.py:934` | T | coherent broadband rises split by voicing with flatness tests, not peak picking: `audio.breath_bursts` (Task 25b) |
| `diarize_audios_with_child_adult` | `audio/tasks/speaker_diarization/child_adult.py:190` | M | child, adult and overlap role labels, not speaker identities: `audio.speaker_roles` (Phase 5) |
| `extract_brouhaha_frames` | `audio/tasks/scene_quality/brouhaha.py:219` | M | VAD, SNR and C50 tracks from one model; nothing else measures C50: `audio.scene_quality` (Task 17, PR 713: backend `brouhaha` in its own env, `Intervals` of a row per model frame; no group, so no member; `test_brouhaha_frames_parity` against 1.x is owed to ORCD) |
| `extract_ppgs_from_audios` | `audio/tasks/features_extraction/ppg.py:309` | M | the only posteriorgram model: `audio.posteriorgram` (Phase 5) |
| `sparsify_ppg` | `audio/tasks/features_extraction/sparse_ppg.py:175` | M | reshapes a posteriorgram: its own task (Phase 5) |
| `extract_mean_phoneme_durations` | `audio/tasks/features_extraction/ppg.py:561` | M | statistics over C-38's output: `signal.summarize` (Phase 5) |
| `ppg_boundary_probability`, `phone_rate_by_speaker`, `phone_class_duration_stats`, `turn_transition_timing`, `filler_support` | `audio/tasks/features_extraction/ppg_events.py:297, 356, 400, 475, 557` | M | distinct measures over a posteriorgram or phone events (Phase 5) |
| `extract_mel_filter_bank_from_spectrograms` | `audio/tasks/features_extraction/torchaudio.py:198` | M | input is a spectrogram, not audio: its own task over C-45's output (Phase 5) |
| `separate_dyad` | `audio/tasks/turn_taking_projection/api.py:36` | M | needs a diarization input and returns one channel per named speaker; C-42 separates without one (Phase 5) |
| `project_voice_activity`, `summarize_projection` | `audio/tasks/turn_taking_projection/api.py:115, 180` | M | the only voice-activity projection model and its read-out (Phase 5) |
| `describe_audios` | `audio/tasks/audio_understanding/api.py:16` | M | the only audio-language task: `audio.describe` (Phase 5) |
| `clone_voices` | `audio/tasks/voice_cloning/api.py:13` | M | the only voice conversion task (Phase 5) |
| `dynamic_range_normalize` | `audio/tasks/envelope/api.py:215` | M | a gain transform, not an envelope (Phase 5) |
| `pad_audios`, `concatenate_audios` | `audio/tasks/preprocessing/preprocessing.py:286, 406` | M | distinct series operations (Phase 5) |
| `estimate_transcript_accuracy` | `audio/tasks/speech_to_text_evaluation/accuracy_estimate.py:206` | M | the measures of agreement between two recognisers, without a reference: `metrics.asr_agreement` (Phase 4, #799, PR 822); the predicted error rate is withheld until #850, #849 and #832; no group, so no member |
| `compare_alignments` | `audio/tasks/forced_alignment/evaluation.py:6` | M | a tolerance check between alignments: test tooling |
| `quality_control/checks.py` (39 checks) | `audio/tasks/quality_control/checks.py` | M | thresholds over C-4 measures: verdicts, which `signal.qc` does not emit (decision layer) |
| `level_probe` (except `top_k_labels`) | `audio/tasks/classification/level_probe.py:94, 125, 142, 172, 264` | M | an amplitude-invariance probe of a classifier: benchmark tooling |
| `statistics.py` estimators | `audio/workflows/audio_analysis/statistics.py:51, 81, 112, 132` | M | four formulas (confidence, variability, entropy, epistemic split): library functions of Tasks 21, 22a |
| `Enrollment` | `audio/workflows/triage/enrollment.py:16` | T | a data model (C-10's input), no function |
| 2.x `pii_spans` | `packages/senselab/src/senselab/_api/declarations.py:99` | M | the only text PII task: renamed `text.pii_spans` (Task 1b Step 5) |
| 2.x `eer`, `span_f1`, `resample_error` | `packages/senselab/src/senselab/metrics/eer.py:23`, `span_f1.py:27`, `resample_error.py:29` | M | different inputs and algorithms from each other and from C-39 and C-40; renamed `metrics.*` in Task 1b Step 5 |

## Compositions (pipelines, no task)

Each runs other tasks in sequence; its replacement is a pipeline or a pipeline node chain, never a task.

| Composition | At | Mark | Becomes |
|---|---|---|---|
| `explore_conversation` | `audio/workflows/explore_conversation.py:21` | M | `pipelines/explore_conversation.py` (Task 15) |
| `extract_health_measurements` | `audio/workflows/health_measurements/extract_health_measurements.py:15` | M | `pipelines/health_measurements.py` (Task 15) |
| `extract_features_from_audios` | `audio/tasks/features_extraction/api.py:39` | M | C-5, C-25, C-45 nodes side by side |
| `extract_temporal_features` | `audio/tasks/features_extraction/temporal.py:64` | M | C-14 then C-5 per window |
| `extract_torchaudio_features_from_audios` | `audio/tasks/features_extraction/torchaudio.py:271` | M | C-45 and C-5 (`torchaudio`) nodes |
| `extract_hear_embeddings_at_times` | `audio/tasks/health_acoustics/api.py:174` | M | C-14 (`align="events"`) then C-1 (`hear`) (Phase 5) |
| `evenly_segment_audios` | `audio/tasks/preprocessing/preprocessing.py:331` | M | C-14 then C-21 |
| `segment_audios_at_pauses` | `audio/tasks/preprocessing/silence_segmentation.py:230` | M | C-46 then C-21 (Phase 5) |
| `detect_pii_in_audios` | `audio/tasks/pii_detection/api.py:28` | M | `speech_pii` pipeline (Task 29c) |
| `detect_pii_in_pass` | `audio/workflows/audio_analysis/pii.py:77` | M | `text.pii_spans` per recognizer in the analysis pipeline (Tasks 22b, 29c) |
| `transcribe_crop` | `audio/workflows/audio_analysis/adaptive/backends.py:43` | M | C-21, then C-7, then `signal.place` (Task 23) |
| `overlap_track_from_spans` | `audio/workflows/audio_analysis/adaptive/backends.py:237` | M | C-16 (`intersect`) read on the grid (Task 23) |
| `level_above_floor_track`, `dsp_snr_series` | `audio/workflows/audio_analysis/acoustic.py:127`, `adaptive/triage.py:118` | M | C-2 then C-9 |
| `foreground_background_ratio_db` | `audio/workflows/audio_analysis/noise_floor.py:522` | M | C-9 over C-24's two ports |
| `suppress_foreground` | `audio/workflows/audio_analysis/foreground.py:141` | M | C-24's `residual` port, falling back to the input (Task 22b) |
| `compute_residual` | `audio/tasks/speech_enhancement/residual.py:176` | M | C-24's residual-port computation (lag, gain, subtraction), then C-3 band fractions over the residual (Task 17) |
| `build_speaker_identity` | `audio/workflows/audio_analysis/speaker_identity.py:495` | M | C-28 and C-29 with speaker hypotheses (Task 21) |
| `repair_identity` | `audio/workflows/audio_analysis/adaptive/identity_repair.py:152` | M | C-31, C-26 and C-30 under the loop policy (Task 23) |
| `fuse_axes` | `audio/workflows/audio_analysis/fuse.py:816` | M | a `p.loop` over C-33 with C-37 re-derivation each round (Tasks 22a, 23) |
| `derive_mask_from_axes` | `audio/workflows/audio_analysis/fuse.py:555` | M | the round step inside that loop: C-37 over the previous round's axes (Task 22a) |
| `fold_run_axes` | `audio/workflows/audio_analysis/fuse.py:1411` | M | C-33 then the C-36 scene coupling (Task 22a) |
| `primary_speaker_ratio_metric`, `voice_signal_to_noise_power_ratio_metric` | `audio/tasks/quality_control/metrics.py:525, 683` | M | C-22 or C-11, then `signal.summarize` (Phase 5) |
| `check_quality`, `evaluate_dataset` | `audio/tasks/quality_control/quality_control.py:44`, `evaluate.py:251` | M | C-4 over a dataset (Phase 5) |
| `admit` | `audio/workflows/triage/nodes/admit.py:45` | T | C-4 measures (`signal.qc` profiles), then a threshold that is decision layer (Task 25a) |
| `clip_amplitudes` | `audio/workflows/triage/nodes/preprocess.py:446` | T | C-21 over the clip extents, then `signal.summarize` (peak level) (Task 25a) |
| `measure_background` | `audio/workflows/triage/background_model.py:574` | T | C-9, C-15 and C-4 into one reading (Tasks 20b, 25a) |
| `measure_breath_pattern`, `measure_breath_train` | `audio/workflows/triage/breath_pattern.py:673, 1232` | T | `signal.filter`, C-2, `audio.breath_bursts`, C-16 (Task 25b) |
| `measure_cough_pattern` | `audio/workflows/triage/cough_pattern.py:397` | T | `signal.filter`, C-2, C-26 (Task 25b) |
| `syllable_runs` | `audio/workflows/triage/ddk_task.py:156` | T | a nucleus score, C-26 (prominence and spacing), trough-to-trough spans, C-16 (`min_duration`) (Task 27b) |
| `measure_phonation` | `audio/workflows/triage/voice_phonation.py:765` | T | C-5 over the input and C-24's ports, then `signal.activity` (Task 27a) |
| `embed_subject` | `audio/workflows/triage/speaker_vectors.py:592` | T | C-1 then C-10 `over=` participant (Task 20c) |
| `measure_task_squim` | `audio/workflows/triage/task_squim.py:336` | T | C-14 then C-25 over the extent; its branch gating is decision layer (Task 27d) |
| `redact` | `audio/workflows/triage/nodes/redact.py:899` | T | C-16 padding, C-12 masking, then verification (Task 29a) |
| `compute_uncertainty_axes`, `run_pass` | `audio/workflows/audio_analysis/compute.py:524`, `stages.py:589` | M | `pipelines/audio_analysis.py` (Task 22b) |
| `run_adaptive_loop` | `audio/workflows/audio_analysis/adaptive/loop.py:61` | M | `pipelines/adaptive.py` (Task 23) |
| `probe_diarization_invariance` | `audio/workflows/audio_analysis/invariance.py:128` | M | C-22 under perturbations (Phase 5) |

## Verifier adjudication (2026-11-28)

Two verifiers checked disjoint halves (A: C-1..C-22; B: C-23..C-45 and the plan's two candidates). Every file:line and
`T` digest they checked was right. Each disputed membership was decided against the member's full body: **36
accepted, 14 rejected** of 50.

| Dispute | Decision | Reason |
|---|---|---|
| C-1 `hear_embeddings_at_times` | accepted | event-centred windows: a composition (C-14 then C-1) |
| C-3 `gammatone_filterbank` | rejected | its channel energy per hop is `signal.spectrum` (`representation="gammatone"`, `band_power`) per window |
| C-3 `spectral_continuity` | rejected | its magnitude input is the STFT `signal.spectrum` computes; `continuity` is a declared measure |
| C-4 `detect_clip_events`, `detect_disruptions`, `disruption_extents` | rejected (3) | `signal.qc` emits clip, gap and flatline `Intervals` as well as measures (Task 12a) |
| C-4 per-window vs recording-level | accepted | `window_s=None` is the whole recording; `measures` selects one formula each |
| C-4 `clip_amplitudes` | accepted | levels inside given extents: a composition (C-21, `signal.summarize`) |
| C-4 `admit_checks` | accepted | `admit` returns a verdict: a composition of C-4 measures and a decision-layer threshold |
| C-5 `voice_phonation` | accepted | a composition (Task 27a's own interface) |
| C-9 `estimate_recorder_floor_db`, `detect_stationary_sources` | accepted (2) | read C-9's band floors: their own tasks over its output |
| C-9 `cross_recording_baseline`, `session_floor_db`, `session_background` | accepted (3) | session reductions over per-recording floors: new group C-48 |
| C-9 `measure_background` | accepted | a composite reading: a composition |
| C-9 `background_hum`, `background_impulses` | rejected (2) | the plan declares hum and impulses as `audio.background_floor` outputs from the same input |
| C-9 `phonation_hum` | accepted | needs an f0 input: its own task |
| C-10 `speaker_vectors_embed_subject` | accepted | C-1 then C-10 with store I/O: a composition |
| C-11 `speech_presence_evidence` | accepted | reads a pass's tool outputs: Task 21's speech-presence vote |
| C-12 `triage_redact` | accepted | a workflow node: a composition over C-16 and C-12 |
| C-15 `segments_between_change_points` | accepted | change-point segmentation: new group C-46 with `pause_aware_boundaries` |
| C-16 `adaptive_overlap_track` | accepted | a per-frame track: a composition |
| C-19 `verify_speaker` | rejected | its score is C-19; the threshold verdict is noted as decision layer |
| C-22 `diarize_child_adult` | accepted | role labels: `audio.speaker_roles` (Phase 5) |
| distinct `transcribe_audios`, `diarize_audios` | accepted | dispatch entries of C-7 and C-22: members, ported in Phase 3 |
| distinct `aligned_columns` | accepted | not a task: C-8's library function |
| C-24 `suppress_foreground`, `compute_residual` | accepted (2) | no model of their own: compositions over C-24's ports |
| C-25 `task_squim` | accepted | a triage node: a composition (C-14, C-25) |
| C-25 per-backend schemas | accepted | each backend declares its output columns and `supports`; optional `reference` input |
| C-26 `breath_find_bursts` | accepted | a burst detector, not peak picking: `audio.breath_bursts` (Task 25b) |
| C-26 `ddk_syllable_runs` | accepted | peaks, trough spans and a duration filter: a composition |
| C-26 `detect_change_points` rule | rejected | stays; a peak profile states its threshold rule and minimum separation |
| C-28 `build_speaker_identity` | accepted | a composition (C-28, C-29) |
| C-30 `repair_identity` | accepted | a composition (C-31, C-26, C-30) |
| C-31 `speaker_change_series` | rejected | stays with `lag_s` (one window for it, one hop for `change_point_trajectory`) |
| C-33 `fuse_axes`, `fold_run_axes` | accepted (2) | a loop and a coupling over the fold: compositions |
| C-34 `apply_convergence_marks` | accepted | a status transition: part of `audio.uncertainty.interventions` |
| C-35 `evidence_signal_names`, `independent_presence_pool` | accepted (2) | voter-set derivation, duplicated: new group C-47 |
| C-36 `scene_degradation` | rejected | the configuration with all four `measures` |
| C-37 `derive_mask_from_axes` | accepted | a round step: a composition |
| C-37 `intensity_mask` | accepted | a query over an existing mask: grid library |
| C-38 `ppg_phone_events` | rejected | stays; the method literal is `interpolated` |
| C-45 `spectrogram_db` | rejected | `scale="db"` with `ref="max"` and `floor_db` |
| C-45 `torchaudio_mel_filter_bank` | rejected | already `scale="mel"`, as the verifier found |
| `floors.py` literal | accepted | registered (R-330); Task 22a moves it to `data/` |

## Plan amendments made by this inventory

- Groups the plan named with two or more replacements are split so each has one: C-3 (`signal.windows` → C-14), C-4
  (`signal.activity` → C-15, `signal.spans` → C-16), C-6 (`labels.membership` → C-17, `labels.ontology` → C-18), C-7
  (`audio.diarize` → C-22, `audio.align` → C-23), C-10 (`audio.speaker_similarity` → C-19), C-13 (`signal.resample` →
  C-20), C-9 (session scope → C-48). New groups C-21, C-24..C-47 come from the full scan and the adjudication.
- Task 27d's `audio.squim` is `audio.speech_quality` with backend `squim` (C-25), so SpeechScore and SQUIM's
  subjective head join it as backends.
- Owners: Task 12b C-26; Task 17 C-24 and `audio.scene_quality`; Task 20b C-48; Task 21 C-27..C-31, C-37; Task 22a
  C-33, C-35, C-36, C-47; Task 22b C-32; Task 23 C-34; Task 11c's `measures` gains `flatness` (C-3). Tasks 21-23
  name these replacements in their Interfaces.
- Task 13's triage member is `pitch_of` only; `measure_phonation` is Task 27a's composition. Task 19b's C-11 loses the
  audio_analysis evidence (Task 21's vote). Task 25b's breath bursts are `audio.breath_bursts`, not a peak profile.
- Task 1b Step 5 also renames the metrics `metrics.wer`, `metrics.der`, `metrics.eer`, `metrics.span_f1`,
  `metrics.resample_error`.
- Members owned by Phase 5 keep their group open after its Phase 4 owner ports the rest: C-1 (`s3prl`, `hear`), C-4
  (QC metrics), C-5 (`torchaudio`), C-6 (`emotion2vec`, `hear`), C-7, C-22, C-23 (remaining backends), C-11 (QC VAD
  metric), C-14 (HeAR windows), C-24 (`clearvoice`, `driftse`), C-25 (`speechscore`, subjective).
- 2026-12-12 (owner decision 33): Tasks 20a, 20b, 21, 22a, 22b, 23, 24 Step 1, 25a-28 and 29b-29h leave Phase 4.
  Owners above are rewritten: `not migrated`, `deferred (triage)` or `Phase 5`; Task 16 keeps C-6 and C-17 only,
  Task 17 drops the `residual` port, Task 19b keeps the diarization composition only.

## Runtime copies of pydra (Phase 4 Task 4d-10)

The runtime's own copies of a pydra behaviour are one group, whose single replacement is pydra's API. Deleted in Task
4d-10, each caller moved to pydra: the plan's servable prediction (`portable.admits` → `PortableStore.verdict`, D-1),
the item fault carried in an error message (`FAULT_MARK`, `item_failure` → `Result.fault`, F-18), and the deleted
queue's remnants (`migration-ledger.md`, Phase 3 Task 13 row). Open until pydra gives the replacement:

| Copy | Follow-up |
|---|---|
| `PoolSession.working`, `claim_leases`, `NoProgress` | F-16 |
| `warm.coordinator_live` | F-17 |
| `SenselabStore`, `_EpochLease` | A-19 |
