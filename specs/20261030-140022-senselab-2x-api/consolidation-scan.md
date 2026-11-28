# Consolidation scan

Every public function of every module the inventory scanned, with its group when it is a member
([`consolidation.md`](consolidation.md)). `M` is `b9b3aa7c`, `T` is `90ddfe50`. A function with no group is a
single-member task, helper, backend internal, I/O, plot or decision: for audio_analysis and triage its module's
class is in [`migration-ledger.md`](migration-ledger.md); for `audio/tasks/` it is a helper or backend internal
of its module's task unless `consolidation.md` lists it as distinct or as a composition.

### `audio/tasks/` at M

| Module | Public functions (line, group) |
|---|---|
| `__init__.py` | - |
| `audio_understanding/__init__.py` | - |
| `audio_understanding/api.py` | describe_audios:16 |
| `audio_understanding/audio_flamingo.py` | - |
| `band_profile/__init__.py` | - |
| `band_profile/api.py` | bin_power:54 C-3, rolloff_hz:82 C-3, long_term_average_spectrum:120 C-3, band_profile:161 C-3 |
| `classification/__init__.py` | - |
| `classification/api.py` | classify_audios:40 C-6, scene_results_to_segments:240 |
| `classification/huggingface.py` | - |
| `classification/label_scores.py` | label_scores:21, top_label:50 C-17 |
| `classification/level_probe.py` | top_k_labels:71 C-17, label_stability:94, max_score_delta:125, detect_floor_signature:142, validate_gain_range:172, verdict_from_sweep:264 |
| `classification/speech_emotion_recognition/__init__.py` | - |
| `classification/speech_emotion_recognition/__main__.py` | main:97 |
| `classification/speech_emotion_recognition/api.py` | classify_emotions_from_speech:605 C-6 |
| `classification/speech_emotion_recognition/emotion2vec.py` | is_emotion2vec:102, ensure_emotion2vec_venv:114, emotion2vec_checkpoint:127, classify_emotions_with_emotion2vec:145 C-6 |
| `classification/yamnet.py` | write_worker_wav:32, shutdown_yamnet_worker:364, span_yamnet_input:491 |
| `clearvoice.py` | prepare_audios_for_clearvoice:28, run_clearvoice_over_audios:46, single_source_per_input:163, clearvoice_provenance:193 |
| `clipping/__init__.py` | - |
| `clipping/api.py` | detect_clip_events:78 C-4 |
| `data_augmentation/__init__.py` | - |
| `data_augmentation/api.py` | augment_audios:27 C-41 |
| `data_augmentation/audiomentations.py` | augment_audios_with_audiomentations:17 C-41 |
| `data_augmentation/torch_audiomentations.py` | augment_audios_with_torch_audiomentations:18 C-41 |
| `disruptions/__init__.py` | - |
| `disruptions/api.py` | detect_disruptions:101 C-4, disruption_extents:162 C-4 |
| `envelope/__init__.py` | - |
| `envelope/api.py` | analytic_magnitude:95 C-2, analytic_envelope:124 C-2, envelope_dbfs:145 C-2, hilbert_envelope_dbfs:167 C-2, global_floor_dbfs:187 C-9, dynamic_range_normalize:215 |
| `features_extraction/__init__.py` | - |
| `features_extraction/api.py` | extract_features_from_audios:39 |
| `features_extraction/clearvoice_speechscore.py` | default_speechscore_timeout_s:197, resolve_speechscore_metrics:210, extract_speechscore_metrics_from_audios:257 C-25 |
| `features_extraction/opensmile.py` | extract_opensmile_features_from_audios:74 C-5 |
| `features_extraction/ppg.py` | ensure_ppgs_venv:216, ppgs_venv_is_provisioned:228, require_posteriorgram:238, ppgs_checkpoint:255, ppgs_model_revision:276, extract_ppgs_from_audios:309, to_frame_major_posteriorgram:419, load_ppg_posteriorgram:459, extract_ppg_segments:481 C-38, extract_mean_phoneme_durations:561, plot_ppg_phoneme_timeline:642 |
| `features_extraction/ppg_events.py` | logistic_sigma_from_width:44, ppg_phone_events:170 C-38, ppg_boundary_probability:297, phone_rate_by_speaker:356, phone_class_duration_stats:400, turn_transition_timing:475, filler_support:557 |
| `features_extraction/praat_parselmouth.py` | get_sound:120, extract_speech_rate:162 C-5, extract_pitch_values:440 C-5, extract_pitch_descriptors:566 C-5, extract_intensity_descriptors:633 C-5, extract_harmonicity_descriptors:698 C-5, extract_slope_tilt:756 C-5, extract_cpp_descriptors:938 C-5, measure_f1f2_formants_bandwidths:1052 C-5, extract_spectral_moments:1173 C-5, extract_audio_duration:1293 C-5, extract_jitter:1340 C-5, extract_shimmer:1396 C-5, extract_praat_parselmouth_features_from_audios:1455 C-5 |
| `features_extraction/sparc.py` | - |
| `features_extraction/sparse_ppg.py` | as_frame_major_array:156, sparsify_ppg:175, sparse_ppg_fidelity:231 |
| `features_extraction/temporal.py` | extract_temporal_features:64 |
| `features_extraction/torchaudio.py` | extract_spectrogram_from_audios:20 C-45, extract_mel_spectrogram_from_audios:60 C-45, extract_mfcc_from_audios:107 C-45, extract_mel_filter_bank_from_audios:154 C-45, extract_mel_filter_bank_from_spectrograms:198, extract_pitch_from_audios:230 C-5, extract_torchaudio_features_from_audios:271 |
| `features_extraction/torchaudio_squim.py` | plan_windows:53 C-14, window_sample_bounds:104, extract_objective_quality_features_from_audios:137 C-25, extract_subjective_quality_features_from_audios:229 C-25 |
| `forced_alignment/__init__.py` | - |
| `forced_alignment/constants.py` | - |
| `forced_alignment/data_structures.py` | - |
| `forced_alignment/evaluation.py` | compare_alignments:6 |
| `forced_alignment/forced_alignment.py` | remove_chunks_by_level:509, flatten_script_lines:557, filter_aligned_script_lines:579, align_transcriptions:691 C-23 |
| `forced_alignment/mms_fa.py` | align_words_mms_fa:24 C-23 |
| `gammatone/__init__.py` | - |
| `gammatone/api.py` | erb_space:12, gammatone_filterbank:28 C-3 |
| `health_acoustics/__init__.py` | - |
| `health_acoustics/api.py` | extract_hear_embeddings_from_audios:101 C-1, extract_hear_embeddings_at_times:174 C-1, detect_health_acoustic_events:228 C-6, centred_cosine_similarity:310 C-19 |
| `health_acoustics/hear.py` | shutdown_hear_worker:492, resolve_event_detector:538, is_hear_encoder_spec:559, is_hear_event_detector_spec:564, seconds_to_hop_samples:569, plan_scan_windows:619 C-14, plan_centred_windows:648 C-14, span_to_hear_buffer:681, span_hear_input:720, hear_window_extent:743, stage_hear_snapshot:765, prepare_audio_for_hear:776, write_hear_wav:783, build_worker_payload:802, run_hear:831 |
| `input_output/__init__.py` | - |
| `input_output/utils.py` | read_audios:16, save_audios:43, get_valid_audio_paths:80, get_audio_files_from_directory:116 |
| `phonation/__init__.py` | - |
| `phonation/api.py` | derive_f0_range:49, hnr_track:108 C-5, period_marks:146 C-5, f0_track:192 C-5, formant_track:241 C-5 |
| `pii_detection/__init__.py` | - |
| `pii_detection/api.py` | detect_pii_in_audios:28 |
| `plotting/__init__.py` | - |
| `plotting/plotting.py` | plot_waveform:703, plot_specgram:774, plot_waveform_and_specgram:896, plot_aligned_panels:1051, plot_range_with_ppg:1724, play_audio:1810 |
| `preprocessing/__init__.py` | - |
| `preprocessing/preprocessing.py` | resample_audios:32 C-20, downmix_audios_to_mono:100 C-13, select_channel_from_audios:135 C-13, chunk_audios:171 C-21, extract_segments:229 C-21, pad_audios:286, evenly_segment_audios:331, concatenate_audios:406 |
| `preprocessing/silence_segmentation.py` | pause_aware_boundaries:186, segment_audios_at_pauses:230 |
| `quality_control/__init__.py` | - |
| `quality_control/checks.py` | audio_length_zero_check:45, audio_intensity_zero_check:57, very_high_headroom_check:76, very_high_amplitude_interquartile_range_check:97, very_low_amplitude_kurtosis_check:118, very_high_amplitude_kurtosis_check:139, very_low_amplitude_modulation_depth_check:160, low_amplitude_modulation_depth_check:181, high_proportion_clipped_check:205, clipping_present_check:226, completely_silent_check:245, mostly_silent_check:267, high_amplitude_skew_magnitude_check:289, high_crest_factor_check:310, low_crest_factor_check:331, very_low_dynamic_range_check:352, very_low_mean_absolute_deviation_check:373, very_high_mean_absolute_deviation_check:394, very_low_peak_snr_from_spectral_check:415, low_peak_snr_from_spectral_check:436, very_high_peak_snr_from_spectral_check:460, low_phase_correlation_check:481, high_proportion_silence_at_beginning_check:502, high_proportion_silence_at_end_check:523, very_low_root_mean_square_energy_check:544, very_high_root_mean_square_energy_check:565, low_shannon_entropy_amplitude_check:586, high_shannon_entropy_amplitude_check:607, low_signal_variance_check:628, high_signal_variance_check:649, low_spectral_gating_snr_check:670, high_spectral_gating_snr_check:691, low_zero_crossing_rate_check:712, high_zero_crossing_rate_check:733, very_high_zero_crossing_rate_check:757, audio_intensity_positive_check:778, primary_speaker_ratio_check:797, voice_activity_detection_check:821, voice_signal_to_noise_power_ratio_check:842 |
| `quality_control/evaluate.py` | get_evaluation:22, get_windowed_evaluation:83, evaluate_audio:127, evaluate_batch:205, evaluate_dataset:251 |
| `quality_control/format.py` | flatten_non_windowed_results_to_dataframe:12, flatten_windowed_results_to_dataframe:36, save_formatted_results:78 |
| `quality_control/metrics.py` | proportion_silent_metric:20 C-4, proportion_silence_at_beginning_metric:38 C-4, proportion_silence_at_end_metric:61 C-4, amplitude_headroom_metric:85 C-4, spectral_gating_snr_metric:118 C-4, proportion_clipped_metric:147 C-4, amplitude_modulation_depth_metric:222 C-4, root_mean_square_energy_metric:252 C-4, zero_crossing_rate_metric:268 C-4, signal_variance_metric:291 C-4, dynamic_range_metric:305 C-4, mean_absolute_amplitude_metric:328 C-4, mean_absolute_deviation_metric:345 C-4, shannon_entropy_amplitude_metric:362 C-4, crest_factor_metric:388 C-4, peak_snr_from_spectral_metric:413 C-4, amplitude_skew_metric:450 C-4, amplitude_kurtosis_metric:464 C-4, amplitude_interquartile_range_metric:478 C-4, phase_correlation_metric:492 C-4, primary_speaker_ratio_metric:525, voice_activity_detection_metric:596 C-11, voice_signal_to_noise_power_ratio_metric:683 |
| `quality_control/quality_control.py` | activity_to_evaluations:18, check_quality:44 |
| `quality_control/review.py` | get_taxonomy_check_names:51, check_to_labeling_function:78, include_no_failed_checks_label_function:107, prune_check_columns:140, calculate_label_function_reliability:187, review_files:225 |
| `quality_control/taxonomies/__init__.py` | - |
| `quality_control/taxonomies/bioacoustic.py` | build_bioacoustic_activity_taxonomy:20 |
| `quality_control/taxonomies/bridge2ai_voice.py` | build_bridge2ai_voice_taxonomy:9 |
| `quality_control/taxonomy.py` | - |
| `redaction/__init__.py` | - |
| `redaction/api.py` | plan_redactions:29 C-16, apply_redactions:71 C-12 |
| `scene_quality/__init__.py` | - |
| `scene_quality/brouhaha.py` | extract_brouhaha_frames:219 |
| `source_separation/__init__.py` | - |
| `source_separation/api.py` | separate_audios:41 C-42, resolve_source_classes:202 |
| `source_separation/clearvoice.py` | separate_audios_with_clearvoice:24 C-42 |
| `source_separation/unasdiff.py` | load_fsd_class_map_document:280, align_permutations:619, separate_with_unasdiff:748 C-42 |
| `spans/__init__.py` | - |
| `spans/api.py` | propose_spans:42 C-15, rank_cut_level:165, segments_between_change_points:185 C-15, group_extents_into_runs:223 C-16 |
| `speaker_diarization/__init__.py` | - |
| `speaker_diarization/api.py` | diarize_audios:65, capabilities_for:240 |
| `speaker_diarization/capabilities.py` | - |
| `speaker_diarization/child_adult.py` | diarize_audios_with_child_adult:190 C-22 |
| `speaker_diarization/diarizen.py` | diarize_audios_with_diarizen:178 C-22 |
| `speaker_diarization/moss.py` | diarize_audios_with_moss:132 C-22 |
| `speaker_diarization/nvidia.py` | diarize_audios_with_nvidia_sortformer:118 C-22 |
| `speaker_diarization/vibevoice.py` | diarize_audios_with_vibevoice:140 C-22 |
| `speaker_diarization_evaluation/__init__.py` | - |
| `speaker_diarization_evaluation/utils.py` | calculate_diarization_error_rate:16 C-40 |
| `speaker_embeddings/__init__.py` | - |
| `speaker_embeddings/api.py` | extract_speaker_embeddings_from_audios:32 C-1, estimate_speaker_embedding_from_audios:142 C-10 |
| `speaker_verification/__init__.py` | - |
| `speaker_verification/speaker_verification.py` | verify_speaker:19 C-19 |
| `spectral_continuity/__init__.py` | - |
| `spectral_continuity/api.py` | spectral_continuity:10 C-3 |
| `speech_enhancement/__init__.py` | - |
| `speech_enhancement/api.py` | enhance_audios:25 C-24 |
| `speech_enhancement/clearvoice.py` | enhance_audios_with_clearvoice:21 C-24 |
| `speech_enhancement/driftse.py` | enhance_audios_with_driftse:331 C-24 |
| `speech_enhancement/residual.py` | find_lag:20, align:44, fit_gain:63, band_energy_fractions:79, correlation:105, compute_residual:176 C-24 |
| `speech_enhancement/speechbrain.py` | - |
| `speech_super_resolution/__init__.py` | - |
| `speech_super_resolution/api.py` | super_resolve_audios:21 C-43 |
| `speech_super_resolution/clearvoice.py` | super_resolve_audios_with_clearvoice:20 C-43 |
| `speech_to_text/__init__.py` | - |
| `speech_to_text/api.py` | transcribe_audios:59 |
| `speech_to_text/canary_qwen.py` | - |
| `speech_to_text/granite.py` | - |
| `speech_to_text/nemo.py` | - |
| `speech_to_text/qwen.py` | - |
| `speech_to_text_ensemble/__init__.py` | - |
| `speech_to_text_ensemble/api.py` | iter_word_leaves:132, load_calibrator:171, fuse_word_streams:210 C-8 |
| `speech_to_text_evaluation/__init__.py` | - |
| `speech_to_text_evaluation/accuracy_estimate.py` | load_calibration:85, predict_wer:166, estimate_transcript_accuracy:206 |
| `speech_to_text_evaluation/utils.py` | strip_nonlexical_tokens:25, normalize_transcript_for_wer:50, calculate_wer:74 C-39, calculate_mer:96 C-39, calculate_wil:117 C-39, calculate_wip:138 C-39, calculate_cer:159 C-39 |
| `ssl_embeddings/__init__.py` | - |
| `ssl_embeddings/api.py` | extract_ssl_embeddings_from_audios:24 C-1 |
| `ssl_embeddings/s3prl.py` | - |
| `ssl_embeddings/self_supervised_features.py` | - |
| `text_to_speech/__init__.py` | - |
| `text_to_speech/api.py` | synthesize_texts:19 C-44 |
| `text_to_speech/coqui.py` | - |
| `text_to_speech/huggingface.py` | - |
| `text_to_speech/qwen_tts.py` | synthesize_texts_with_qwen:228 C-44, supported_speakers:354 |
| `turn_taking_projection/__init__.py` | - |
| `turn_taking_projection/api.py` | separate_dyad:36, project_voice_activity:115, summarize_projection:180 |
| `turn_taking_projection/maai.py` | plan_jobs:218, stage_checkpoint:245, stage_cpc:252, run_maai:287 |
| `turn_taking_projection/measures.py` | derive_backchannels:52, shift_events:77, pause_events:129, find_peaks:186 C-26, backchannel_events:200, summarize_events:284 |
| `turn_taking_projection/result.py` | - |
| `turn_taking_projection/separation.py` | parameters:41, choose_speakers:50, speaker_activity:86, smooth_mask:101, mask_dyad:133, assign_sources:168, stitch_windows:236, separate_windows:276, separate_mix:358 |
| `voice_activity_detection/__init__.py` | - |
| `voice_activity_detection/api.py` | detect_human_voice_activity_in_audios:27 C-11 |
| `voice_activity_detection/frame_posteriors.py` | channel_format_for:32, collapse_to_speech_prob:58, stitch_frames:214, chunked_frame_inference:277 |
| `voice_cloning/__init__.py` | - |
| `voice_cloning/api.py` | clone_voices:13 |
| `voice_cloning/coqui.py` | list_coqui_models:111 |
| `voice_cloning/sparc.py` | - |

### `audio/workflows/audio_analysis/` at M

| Module | Public functions (line, group) |
|---|---|
| `__init__.py` | - |
| `acoustic.py` | lufs_track:50 C-27, loudness_confidence:79, loudness_confidence_track:105 C-11, level_above_floor_track:127 |
| `adaptive/__init__.py` | - |
| `adaptive/audio_io.py` | load_wav_16k_mono:19, crop:104 C-21, get_stream_wav:111 |
| `adaptive/backends.py` | transcribe_crop:43, embed_windows:152 C-1, speech_posteriors:195 C-11, overlap_track_from_spans:237 C-16, consensus_align:285 C-23, senselab_transcribe_available:366 |
| `adaptive/belief.py` | bucket_key:147, snr_gate_from_run:202 |
| `adaptive/convergence.py` | apply_convergence_marks:20 C-34, round_summary:94, build_convergence_report:138, unresolved_quantities:243 |
| `adaptive/corroboration.py` | independent_presence_pool:43 C-35, corroboration_in_bucket:65 C-35, corroboration_over_span:76 C-35, make_corroboration_lookup:104, apply_corroboration:113 |
| `adaptive/evaluate.py` | evaluate_against_ground_truth:65 |
| `adaptive/fusion.py` | collect_word_streams:29, fuse_words:58 C-8, rollup_segments:100, make_speaker_lookup:149, make_p_voice_lookup:177, attenuation_columns:196, build_final_outputs:226, extract_final_estimates:375, write_speaker_outputs:418 |
| `adaptive/identity_repair.py` | change_point_trajectory:53 C-31, detect_change_points:81 C-26, repair_identity:152 C-30, cluster_at:247 |
| `adaptive/interventions.py` | load_outcomes_dir:47, load_alignments_matched:84, build_cache_index:104 |
| `adaptive/loop.py` | run_adaptive_loop:61 |
| `adaptive/ls_final.py` | build_final_ls_bundle:60 |
| `adaptive/plot.py` | build_adaptive_timeline:51 |
| `adaptive/policy.py` | load_policy:17, model_family:123, family_weights:132, plan_round:165 |
| `adaptive/provenance.py` | classify_resolution:99, revision_log_entry:134 |
| `adaptive/regions.py` | propose_regions:11 C-15, region_buckets:104 |
| `adaptive/triage.py` | triage_decision:21, dsp_snr_series:118 |
| `adaptive/types.py` | - |
| `aggregate.py` | per_source_voice:56, speech_presence_p_voice:137 |
| `aggregators.py` | apply_aggregator:25 C-33 |
| `asr.py` | aligned_columns:41, phoneme_similarity:100, fuse_consensus_words:194 C-8, resample_member_doubt:296, resample_word_doubt:366, harvest_asr_votes:429 |
| `attribution.py` | speaker_assignment_doubt:57, word_coverage:113, target_activity_doubt:177 |
| `axes.py` | axis:405, passes_for_axis:430 |
| `background_mask.py` | target_event_types_for:191, target_labels_for:214 C-18, requires_label_detection:222, build_mask:267 C-37, target_confidence_by_bucket:575, combine_target_evidence:631, margin_uncertainty:664, nontarget_confidence_by_bucket:691, target_spans_from_evidence:732, apply_span_evidence:804 |
| `calibration.py` | linear_db_to_unit:62 C-36, load_calibration_profile:73, validate_profile:89, profile_to_runtime:114, quantile_bias_correction_db:300, validate_detection_margin_profile:354, load_detection_margin_profile:423 |
| `clustering.py` | assign_unified_clusters_with_seed_phase:86 C-29 |
| `compute.py` | harvest_pass:91, compute_uncertainty_axes:524 |
| `contracts.py` | matches:114, overlap:130, unrolled_contracts:991, dag_edges:1005, topological_order:1019, pipeline_sources:1506, stage_for:1518, check_source:1536, static_violations:1570, declared_artifacts:1589, folding_stages:1594, structural_vocabulary:1608, artifact_violations:1876, enumerated_members:1958, unproduced_declarations:1978, unwaived:2019, dead_static_deviations:2025, unwaived_artifacts:2036, unwaived_unproduced:2042, dead_artifact_deviations:2053 |
| `degradation.py` | snr_degradation:66 C-36, reverb_degradation:76 C-36, bandwidth_degradation:86 C-36, clip_degradation:110 C-36, scene_degradation:129 C-36 |
| `disagreements.py` | build_disagreements_index:62 |
| `embeddings.py` | window_embedding_at:59, window_index_at:75, cluster_pass_speakers:97 C-30, calibrate_cosine_uncertainty:611 |
| `estimates.py` | control_doubt:51, estimate_frame:158 |
| `floors.py` | - |
| `foreground.py` | project_onto:43, suppression_depth_db:71, leakage_margin_db:91, suppress_foreground:141 C-24 |
| `fuse.py` | is_direction_only_claim:80, per_signal_uncertainty:121, per_signal_sources:175, fuse_axis:317 C-33, derive_mask_from_axes:555 C-37, project_axis_onto:620, cross_axis_inputs:666, measure_axis_overlap:736, fuse_axes:816 C-33, fuse_rounds:1185 C-33, mask_axis_votes:1300, mask_regions_from_rows:1343, speaker_claims_from_votes:1378, fold_run_axes:1411 C-33, write_final_uncertainty:1470 |
| `global_summary.py` | compute_run_global_summary:226 |
| `grid.py` | - |
| `harmonize.py` | overlap_assignment:160, centroid_assignment:188, harmonize_speaker_labels:214 C-29, harmonize_from_diarization:309 C-29, normalise_token:370, align_pair:446, harmonize_transcripts:523 |
| `harvesters.py` | seg_attr:21, diar_covered_fraction:56, diar_speaker_label_in_window:92, asr_has_timestamps:128, resolve_asr_result:153, asr_bucket_chunk_evidence:173, asr_text_in_window:275, whisper_chunk_confidence:336, classification_windows:354, classification_window_top1:366 C-17, classification_top1_in_window:389, g2p_phonemes:400, normalize_arpabet:440 |
| `identity_binding.py` | bind_labels:34 C-29, per_speaker_presence:98 C-32 |
| `influence.py` | effective_weight:83, resolve_influence:121, ordered_signals:173 |
| `invariance.py` | perturb:65, invariance_score:93, probe_diarization_invariance:128 |
| `io.py` | merge_json:41, write_signal_parquet:75, write_linked_votes:144, write_signal_stability:202, write_background_mask:241, write_noise_floor:285, write_background_sources:312, write_suppression_json:353 |
| `joint.py` | speaker_change_series:45 C-31, speaker_spans_from_votes:141 |
| `keys.py` | slug:66 |
| `l1_plot.py` | rms_dbfs_track:44 C-2, spectrogram_db:72 C-45, scene_composition:107 C-18, classify_signal:212, build_l1_signal_plot:232 |
| `l2_plot.py` | build_round_timeline:32 |
| `labelstudio.py` | load_ls_ground_truth:41, uncertainty_to_label_bin:99, attach_uncertainty_tracks_to_ls:166, build_labelstudio_task:478, build_labelstudio_config:567, attach_scene_context_tracks_to_ls:652 |
| `layout.py` | evidence_dir:87, perturbation_dir:92, signals_dir:106, belief_dir:116, round_dir:127, estimates_dir:132, derivatives_dir:137, rounds_present:147, last_round:158, final_dir:164 |
| `level.py` | apply_gain_db:129, integrated_lufs:138 C-27, loudness_range_lu:159 C-27, true_peak_dbtp:191 C-27, clipped_fraction:209 C-4, normalization_gain_db:221, peak_limited_gain_db:238, measure_variant:292, write_level_json:347 |
| `mask_harvest.py` | harvest_background_mask_evidence:62 |
| `measurements.py` | suffix_for:57, write_measurement:66, read_measurement:118 |
| `noise_floor.py` | third_octave_bands:69, estimate_band_floor_db:134 C-9, resolvable_bands:231, estimate_noise_floor:257 C-9, band_excess_db:347, binding_floor:358, prominence_ratio_db:413, estimate_recorder_floor_db:439 C-9, detect_stationary_sources:456 C-9, foreground_background_ratio_db:522, cross_recording_baseline:598 C-9 |
| `occupancy.py` | capacity_for:68, spans_from_diarization:87, occupancy:133, count_at:172, count_posterior:185 C-28, count_posterior_in_window:255 C-28 |
| `perturbations.py` | identity:169, speech_enhancement:174, register_payload:183, write_register:203, read_register:223, read_measurements:238, apply:274 |
| `pii.py` | detect_pii_in_pass:77, report_to_dict:261 |
| `plot.py` | build_aligned_timeline_plot:338 |
| `quality.py` | harvest_quality_measurements:232, quality_series:315 |
| `reliability.py` | signal_stability:94, stability_rows:146, reliability_from_stability:177, signal_names:195, measured_weights:213 |
| `resolution.py` | declared_resolution_s:55, resample_series:84 |
| `rounds.py` | regional_weights:60, round_converged:101 C-34, detect_non_convergence:160 C-34, assess_convergence:250 C-34 |
| `run_config.py` | deep_merge:254, load_run_config:269 |
| `sampler.py` | - |
| `shapes.py` | - |
| `signal.py` | resolved_commit_sha:96, measurement:115 |
| `sound_sources.py` | load_source_category_map:59 C-18, window_label_mass:94 C-18, harvest_source_categories:175 C-18 |
| `sources.py` | assign_tier:113, spectral_flatness:134 C-3, is_noise_like:150, passes_pregain_gate:160, matches_floor_signature:170, is_quarantined:189, screen_candidate:194, plan_excision:275, route_classifier:324, recovery_delta:339, discount_for_mask_uncertainty:371, assert_comparable_levels:401, resolve_extent:421, modulation_depth:471 |
| `speaker.py` | harvest_speaker_votes:143, per_speaker_tracks:646 C-32, cluster_active_time:704, label_correspondence_rows:722 |
| `speaker_identity.py` | speaker_count_posterior:117 C-28, source_kind_for:292, perturbation_uncertainty:371, claims_from_perturbations:401, evidence_from_passes:469, build_speaker_identity:495 C-28, build_speech_presence_tracks:616 C-32 |
| `speech_presence.py` | harvest_speech_presence_evidence:148 C-11 |
| `speech_presence_link.py` | policy_from_params:113, directed_presence_vote:189, derive_window_clusters:377 C-30, link_speech_presence:497, votes_for_harvest:558 |
| `stage_context.py` | stage_code_version:97 |
| `stage_io.py` | - |
| `stages.py` | stage_diarization:136, stage_scene:170, stage_features:270, stage_asr:323, stage_alignment:363, stage_background_mask:493, run_pass:589, stage_background_sources:689 |
| `statistics.py` | confidence:51, variability:81, entropy_uncertainty:112, epistemic_uncertainty:132 |
| `summary.py` | build_run_summary:53, render_run_summary:93 |
| `support.py` | presence_probability:95, bucket_corroboration:120 C-35, evidence_weight_from_corroboration:151, signal_support:179 C-35, evidence_signal_names:238 C-35, informative_evidence:301 |
| `types.py` | - |
| `votes.py` | buckets_for_axis:95, mask_from_pvoice:146, intensity_mask:151 C-37, scene_quality_coupling:185, apply_scene_coupling:261, link_pass:409 |

### `audio/workflows/explore_conversation.py` at M

| Module | Public functions (line, group) |
|---|---|
| `explore_conversation.py` | explore_conversation:21 |

### `audio/workflows/health_measurements/` at M

| Module | Public functions (line, group) |
|---|---|
| `__init__.py` | - |
| `extract_health_measurements.py` | extract_health_measurements:15 |

### `audio/workflows/triage/` at T

| Module | Public functions (line, group) |
|---|---|
| `__init__.py` | - |
| `background_model.py` | background_model_parameters:34, runs_of:43, bridge:50, floor_db:61, shutoff_runs:84, band_frames:136, active_mask:168, floor_of:199, impulses_of:283 C-9, regions_of:374, hum_of:429 C-9, background_reading_of:540, measure_background:574 C-9, own_floor_of:638 C-9, session_floor_db:668 C-9, write_view_arrays:698, read_view_arrays:735 |
| `background_speech.py` | background_speech_parameters:98, residual_floor_db:225, residual_harmonicity:261, measure_background_speech:310, background_speech_of:365 |
| `breath_pattern.py` | modulation_parameters:131, breath_pattern_parameters:156, train_parameters:303, review_parameters:343, in_review_band:435, veto_parameters:510, breath_in_review:638, measure_breath_pattern:673, measure_modulation:799, voice_segments:877, find_bursts:934 C-26, placed_word:1099, speech_runs:1116, breath_train:1140, measure_breath_train:1232, train_extent:1288, breath_extent_fallback:1310, task_extent_bounds:1364, speech_words:1393, breath_veto_of:1417, breath_evidence:1472, breath_stops:1545, breath_pattern_of:1568 |
| `classifier_ontology.py` | resolved_profile_path:96, load_classifier_ontology:112 C-18, hear_labels:134, corroboration_sets:146 C-18, canonical_names:159, hear_labels_in_group:181, audioset_labels_for_group:195, unemittable_by_yamnet:209, audioset_labels_under_roots:283, hear_labels_under_roots:304, airway_audioset_labels:327, airway_hear_labels:342 |
| `cohort_fold.py` | other_speaker_block:112, pool_block:124, non_target_voice_block:143, self_talk:155, hot_or_clipped:199, condition_shift:216, shared_nonmatch:249, participant_matched:283, check_blocks:300, nonmatch_spans:312, non_task_speech_spans:328, cohort_grounds:343, cohort_annotations:382, cohort_evidence:436 |
| `cohort_stage.py` | cohort_parameters:134, diarization_measurement:290, speech_regions:312, target_rule:342, lexical_task:367, speech_outside_task:379, task_text_words:412, target_words:432, non_task_words:453, spells_task_syllables:472, facts_of:502, keyed_members:566, activity_of:608, envelope_snr_db:641, condition_readings:661, exclusive_pieces:694, target_spans:712, non_task_spans:726, enrollment_spans:763, lexical_runs_of:794, cut_samples:816, ecapa_embedder:832, plain_loader:877, enrollment_candidates:1002, pool_enrollment:1073, enroll_session:1153 C-10, enroll_participant:1266 C-10, consistency_check:1338, pooled_samples:1388, pool_record:1404, pool_cosine_min:1430, compare_speaker:1447, recording_condition:1536, condition_summary:1552, condition_blocks:1571, cluster_voices:1604, non_target_voices:1631, participant_nonmatch:1680, family_quantiles:1715, build_quantile_artefact:1742, write_quantile_artefact:1772, read_quantile_artefact:1788, duration_outlier:1807, run_checks:1865, cohort_key:1901, cohort_attributes:1936, write_cohort_reading:1981, write_enrollment_entity:2018, unavailable_attributes:2060, write_cohort_unavailable:2082, stale_reading_facts:2103, enrollment_config:2167, consistency_bound:2189, read_participant:2199, with_cross_recording:2301 |
| `config.py` | profile_config_values:319, load_triage_config:354 |
| `consensus.py` | word_timing_parameters:204, arbitration_parameters:215, missing_span:225, located_span:243, degenerate_parameters:278, degenerate_token:292, is_bracketed:320, vocabulary_key:333, bracketed_form:345, isotonic_median_fit:373, align_sources:443 C-8, word_attributes:618, word_from_attributes:664, arbitrate_time:720 C-8, rebracket:768, render_transcript:819 |
| `corpus_report.py` | duration_bucket:38, reason_ground:114, decisions:142, aggregate:172, render_markdown:343 |
| `cough_pattern.py` | cough_parameters:134, cough_extent_parameters:148, cough_review_parameters:158, band_levels_db:246, cough_extent:366, measure_cough_pattern:397, in_cough_review_band:443, speech_word_spans:456, cough_pattern_of:476 |
| `dataset_profile.py` | canonical_json:163, content_digest:213, recorded_digest_matches:358, profile_directory:372, load_profile:396, unlisted_files:473, load_fitted:505, activate_profile:533, deactivate_profile:554, active_profile:560, data_path:565, newest_member:593, check_run_data:624, set_run_data:654, run_data:670, merge_values:675, open_mappings:752, data_values:770, profile_cache:826, is_template:866, stage_dataset_paths:886, profile_values:905, needed:921, required_profile_values:939, unfitted_values:959, lookup_value:984, missing_dataset_values:1001, require_dataset_values:1165 |
| `ddk_task.py` | ddk_parameters:55, nucleus_score:135, syllable_runs:156 C-26, onset_intervals:201, cycle_period_s:213, cycles_of:239, identity_of:276, dispersion:337, trend:356, decide_ddk:436, ddk_reading_of:487, ddk_extent_check:601 |
| `decision.py` | reason_vocabulary:40, reviewed_releases:49, release_audible_share_min:59, second_opinion_withholds:68, reason_of:77, reasons_of:99, item:186, row_problems:226, decisive_items:262, records:274, from_records:286 |
| `decision_tables.py` | evidence_vocabulary:64, item_group:74, decision_rows:163, decisions_schema:254, evidence_schema:292, tables:322, write_tables:346, flat_for_tsv:374 |
| `discard_replaced_task.py` | parameters:42, enabled:51, rule_family:109, background_drowns:129, replaced_task:158 |
| `drivers/__init__.py` | - |
| `drivers/analyze_routing_evidence.py` | check_manifest_resolves:73, build_manifest:96, recorded_task:148, extract_all:216, main:289 |
| `drivers/build_classifier_ontology_map.py` | build:234, main:311 |
| `drivers/check_identity.py` | build_parser:100, read_recording_list:136, records_before_run:163, records_after_run:202, write_report:237, print_summary:252, main:272 |
| `drivers/evaluate_task_events.py` | recording_key:67, subject:72, with_subjects:90, family_group:97, load_labels:109, map_labels:134, make_split:161, load_or_write_split:183, named_by:202, side:211, load_decisions:227, score:258, review_band_rate:286, summarise:303, main:328 |
| `drivers/extend_background_floor.py` | build_parser:49, extend_one:69, process:100, run_slice:125, main:172 |
| `drivers/extend_clip_amplitudes.py` | build_parser:67, measure:94, extend_one:109, process:141, run_slice:169, main:221 |
| `drivers/extend_cohort.py` | build_parser:117, collect_rows:172, run_collect:200, facts_from_dir:233, facts_from_table:252, run_quantiles:292, participants_of:340, process_participant:401, run_apply:598, lower_fence:696, run_consistency:723, main:753 |
| `drivers/extend_diarization.py` | build_parser:93, pending:133, process_batch:211, run_slice:308, main:395 |
| `drivers/extend_llm_review.py` | build_parser:146, mirror_run_root:184, standing:218, failed_reading:261, live_annotations:276, review_one:302, extend_one:349, review_hint:442, process:500, run_slice:565, main:656 |
| `drivers/extend_ppg_praat.py` | build_parser:121, has_consensus_output:161, pending:179, ppg_idle_status:195, row_status:208, process_batch:247, run_slice:374, main:456 |
| `drivers/extend_quality.py` | build_parser:67, run_quality:90, extend_one:106, process:140, run_slice:167, main:223 |
| `drivers/extend_refold.py` | build_parser:83, refold_one:114, process:208, run_slice:256, main:329 |
| `drivers/extend_replay_decisions.py` | written_by_a_replayed_node:121, build_parser:134, mirror_root:171, mirror_run_root:185, replay_identity:228, replay_one:269, process:401, run_slice:475, main:588 |
| `drivers/extend_reprocessed_outputs.py` | build_parser:91, extend_rebracket:126, extend_phonation_tracks:148, extend_consensus_taxonomy:171, extend_one:192, process:232, run_slice:259, main:311 |
| `drivers/extend_second_opinion.py` | build_parser:89, ollama_asker:122, standing:240, live_opinions:272, extend_one:288, process:370, run_slice:428, main:517 |
| `drivers/extend_session_floor.py` | build_parser:62, sessions_of:82, process_session:101, run_slice:189, main:241 |
| `drivers/extend_task_audio.py` | build_parser:55, cut_one:78, process:119, run_slice:148, main:207 |
| `drivers/extend_task_squim.py` | build_parser:60, mirror_run_root:86, measure_one:117, process:155, run_slice:190, main:247 |
| `drivers/extend_withdraw_clips.py` | build_parser:68, run_withdrawal:91, extend_one:107, process:138, run_slice:162, main:218 |
| `drivers/fit_profile.py` | run_value:91, profile_value:103, exempt:121, document:164, main:242 |
| `drivers/free_speech_review_page.py` | free_response_families:121, read_store_light:136, marked_words:187, pii_scan_of:211, scan_state:227, ledger_of:306, proposal_content_ids:322, word_states:341, single_stream:436, residue_of:465, overlaps:488, word_hull:501, finding_key:518, marks_of:558, task_extent:695, recording_language:711, language_name:734, recording_record:759, condition_kind:857, tristate:872, determination:917, candidates_under:1004, admitted_family:1028, extract:1095, gate_state:1192, pooled_determination:1213, card_account:1269, load:1365, paragraph:1392, recording_html:1516, participant_html:1636, render:1658, themed:2051, buckets:2993, write_pages:3007, census:3066, compare:3111, main:3138 |
| `drivers/gate_family_matrix.py` | print_matrix:151, print_family_routing:176, print_agreement:229, print_groups:286, main:326 |
| `drivers/measure_session_background.py` | build_parser:77, background_view:104, reading_view:122, branch_decision:144, stored_decision:191, measure_session:220, draw_sessions:289, run:308, summarise:339, main:412 |
| `drivers/score_taxonomy_ruleset.py` | corpus_totals:58, print_table:80, print_recall_at_budget:145, family_rows:174, recall_rows:194, main:222 |
| `drivers/select_replay_manifest.py` | select:55, main:82 |
| `drivers/triage_audio.py` | build_parser:86, load_hint:150, load_enrollment:177, main:228 |
| `drivers/triage_corpus.py` | build_parser:104, row_path:141, finished:155, remove_earlier_attempts:177, glob_escape:199, triage_one:224, run_slice:318, finished_runs:387, unfinished_reasons:417, write_manifest:447, main:484 |
| `drivers/triage_corpus_report.py` | main:23 |
| `drivers/triage_gate_breakdown.py` | quantiles:34, fmt:50, table:68, by_task:83, by_gate:165, main:241 |
| `drivers/triage_measure_stats.py` | main:22 |
| `drivers/triage_profile_template.py` | main:27 |
| `drivers/triage_recording_vectors.py` | write_private:51, merge:66, merge_decision_tables:114, main:138 |
| `drivers/triage_replay_diff.py` | build_parser:64, replayed_root:94, process:125, run_slice:148, main:197 |
| `drivers/triage_rerender.py` | run_dirs:30, rerender:42, main:57 |
| `drivers/triage_review_cache_backfill.py` | main:34 |
| `drivers/triage_review_page.py` | speech_view:92, extract:169, load:214, listen_set:243, labelled_stems:277, already_labelled:302, main:329 |
| `drivers/triage_review_rows.py` | build_parser:76, replay_review_states:110, pick_rereads:137, classify:178, split_rows:201, main:249 |
| `drivers/triage_review_serve.py` | source_path:32, byte_range:48, main:184 |
| `drivers/triage_scan_audit.py` | build_parser:63, run_roots:79, earlier_scan_state:99, audit_store:111, summarise:154, audit:185, main:223 |
| `drivers/triage_speaker_vectors.py` | write_private:46, merge:61, main:94 |
| `drivers/triage_table.py` | main:40 |
| `drivers/triage_vectors_viewer.py` | main:19 |
| `drivers/verify_derivatives_copy.py` | census:95, summary:137, build_parser:157, main:172 |
| `drivers/verify_task_squim.py` | read_table:57, number:70, read_logs:88, describe:110, spearman:126, table:142, by_group:157, deciles:191, absent_kind:217, join:234, logged_family:267, report:291, main:462 |
| `enrollment.py` | - |
| `extend.py` | attempt_derivation:296, add_config_arguments:315, driver_config:336, worker_arguments:368, config_for_workers:385, pool_initargs:408, activate_in_worker:439, worker_failure:473, read_manifest:478, take_slice:506, logged:591, batches:642, run_root_of:661, read_store:679, write_store:699, export_prov:716, supersede:730, rewrite_consensus_taxonomy:755, rebracket_words:794, replay_run_id:907, corpus_inputs_digest:930, find_replay_marker:947, live_decisions:989, retire_decisions:1016, load_hint_builder:1077, load_hints:1097, source_of:1116, require_recorded_identity:1166, replayed_identity:1191, check_run_inputs:1426, read_checked_store:1463, record_profile_change:1514, decided_under:1538, check_replay_inputs:1628, record_moved:1762, record_replayed_hint:1795, realign_stimulus:1865, refold_verdict:1967, held_reading:2057, carry_reading_forward:2080, replay_decisions:2175, extend_quality:2287, withdraw_contradicted_clips:2352 |
| `finding_placement.py` | match_key:36, locate:51, is_temporal:124, cut:151 |
| `fit.py` | group_of:62, n_min_defaults:126, n_min_of:143, fit_methods:163, task_families:187, select:209, statistic:257, fit_value:294, fit_values:347, fitted_values:380, columns_read:400 |
| `hint_record.py` | field_digests:62, expected_speech_digest:78, hint_digest:90, hint_attributes:102, recorded_hint_digest:128, recorded_hint:143, recorded_voice:169, changed_fields:183, carries_voice:204 |
| `identity.py` | check_label:176, declared_task_token:201, identity_of:219, corpus_path_recorded:270, declared_target_speaker:284, recording_entity:306, admit_record:323, records_admission:341, admit_choice:354, recorded_identity:372, identity_from_attributes:385, declared_task_id:407, declared_session_key:422, identity_columns:438, row_identity:463, session_group:494, undeclared_session:509, is_undeclared_session:523, participant_group:535, speaker_group:548, row_groups:562, identity_disagreement:583 |
| `identity_check.py` | undescribed_task:204, identity_key:226, check_identities:270 |
| `label_membership.py` | load_label_membership:54, optional_label_membership:76, LabelMembership C-17 |
| `live_evidence.py` | required_sources:59, recording_stem:73, declared_task_of:93, read_live_features:121, evaluate_live_routes:169, route_attributes:196 |
| `measure_stats.py` | readings:80, collect:112, render_markdown:127 |
| `nodes/__init__.py` | - |
| `nodes/admit.py` | admit:45 C-4 |
| `nodes/airway.py` | label_sets_by_classifier:166, candidate_spans:208, classifier_windows:225, evidence_ids:237, stream_entity:256, sampling_rate_of:270, silence_windows:285, inside_certified_silence:301, overlaps_transcript:322, hear_score_windows:337, content_band_hz:364, rounded:378, airway_events:399, decided_label_sets:442, event_proposals:468, event_measurements:510, lexical_intrusions:558, declared_route:587, route_findings:607, events_found:633, instrument_absent:653, coverage_denominator:670, absence_note:685, absent_instruments:698, align_airway:995, with_task_extent:1036, detect_airway:1068, airway:1131 |
| `nodes/airway_task.py` | required_event:37, breath_attributes:54, cough_attributes:81, settle_task_extent:103, measure_airway_task:156 |
| `nodes/background.py` | write_own_floor:85, session_attributes:105, declared_family:152, speech_residual_attributes:186, write_speech_residual:225, write_session_floor:245, write_background:281 |
| `nodes/branches.py` | proposer:172, deviation:234, contest:257, count:272, count_against_instruction:287, instructed_fraction:302, count_beside_typical:325, measured:345, deviation_names:370, unviable:382, task_extent_absent:411, record_unrun_owner:424, propose_span:460, propose_spans:492, write_findings:507, declared_task_family:893, task_owner:912, branch_expectation:939, in_family_expectation:954, dispatch:1008, declared_carrier:1049, expected_names:1071, item_category_of:1091, item_category:1121, mode_of:1134, branch_params:1374, overlaps:1389, duration:1402, hull:1414, merge:1428, touches_edge:1448, stream_entity:1461, stream_extent:1479, stream_ids:1493, spans_by_measure:1510, amplitude_spans:1524, gaps:1536, lexical:1548, word_text:1560, word_extent:1572, off_task:1584, off_task_findings:1606, declared_duration_count:1622, derivative_arrays:1701, read_envelope_track:1725, read_continuity_track:1751, read_phonation_tracks:1771, read_spectrogram_block:1791, envelope_slice:1821, trace_slice:1841, boxcar:1858, track_slice:1896, voiced_extent:1920, semitones:1936, robust_spread:1957, windowed_spreads:1973, typical_windowed_spread:1997, longest_monotone_run:2012, smoothed_pitch:2048, longest_free_interval:2070, monotone_reversal:2094, band_power:2118, spectral_balance_db:2141, peak_over_floor_db:2159, acquisition_covariates:2175, events_in_extent:2206, events_in_span:2265, sounds_like:2281, train_rate_hz:2312, ordered_run:2350, ngram_echo_fraction:2380, content_coverage:2400, lexical_runs:2416, inter_word_gaps:2436, group_by_breaks:2455, token_occurrences:2479, relax:2495, without_unviable:2512, unviable_findings:2524 |
| `nodes/common.py` | describe_exception:54, software_agent:104, host_environment:116, capture_environments:141, mint_live:163, write_verdict:196, write_report:240, write_measurement:309, clamp_extent:345, bound_reading:372, find_measurement:393, find_verdict:409, find_branch_report:425, find_measurements:443, live_entities:460, recording_duration:477, clamp_to_recording:494, bound_word_extent:516, consensus_words:548, bound_word:575, lexical_words:594, word_hull:613, f0_range_parameters:660, cpps_settings:691, cache_attributes:718, resolve_stream:739, write_stream:763, path_attributes:791, report_entities:851, span_sources:867, envelope_span_label:891, initial_span_label:904, proposed_span_label:923, span_role_kind:944 |
| `nodes/ddk.py` | read_voicing:182, read_ddk:201, ddk_carrier:257, read_posteriorgram:286, phoneme_classes:333, class_masses:350, position_masses:373, syllables_per_cycle:404, contradicted_words:422, instrument_authority:436, reading_findings:492, task_extent_span:557, ddk_reading:584, ddk_speech_runs:622, align_ddk:636, syllable_detail:746 |
| `nodes/figure.py` | pages:260, taxonomy_summary_lines:713, cover_margins:890, wrap_measured:911, cover_body_capacity:962, paginate_body:977, monospace_columns:1005, cover_body_rect:1021, unreadable_gate_lines:1036, summary_panel_lines:1053, consensus_alignment_lines:1729, cover_lines:1792, summary_pages:1926, preprocess_figure:2163, branch_lanes:2361, rows_on_window:2518, rows_on_page:2534, lane_note:2547, initial_rows:2573, lane_roles:2592, initial_row_note:2604, span_axis_rows:2622, parent_anchor:2643, branch_report_lines:2824 |
| `nodes/gates.py` | conformance_gate_names:257, load_gate_bounds:383, apply_gates:542, apply_flag_gates:595 |
| `nodes/preprocess.py` | clip_amplitudes:446 C-4, reject_contradicted_clips:524, write_withdrawn_clips:575, write_clip_amplitudes:621, write_clip_spans:678, ppg_model_agent:732, ppg_input:744, write_ppg_posteriorgram:765, ppg_posteriorgram:823, stimulus_input:853, write_stimulus_alignment:893, stimulus_alignment:988, diarization_model:1026, diarization_parameters:1049, diarization_streams:1070, diarization_measurement:1088, diarization_input:1100, diarized_segments:1139, speaker_activity:1178, write_diarization:1231, diarization:1299, praat_features:1359, sharp_stream:1412, phonation_tracks:1433, extend_clip_amplitudes:1517, preprocess:1587 |
| `nodes/quality.py` | preceded_by:139, clip_spans:174, task_spans_of:221, task_events_of:234, spoken_task_words:259, measure_join:282, speech_quality_record:343, write_join:371, quality:388 |
| `nodes/redact.py` | padding_ms:161, name_approvals:191, word_keys:557, finding_keys:571, task_content:620, mask_coverage:813, fold_mask_plan:850, shipped_texts:882, redact:899 C-12, same_extents:1291, name_families:1305, category_family:1315, time_by_kind:1361, quote_tokens:1908, placeable_tokens:1925, place_quote:1939, task_text_keys:2135, task_texts:2152, task_text_positions:2172, mask_plan:2345, released_masks:3151, released_audio:3258, settle_release:3293, planned_extents:3350, residue_words:3373, transcript_texts:3397 |
| `nodes/report.py` | report:2005 |
| `nodes/review.py` | review_engine:275, configured_engine:287, task_context:299, consensus_transcript:352, bypass_reason:411, review_context:437, detector_state:456, review_cache_key:731, reading_key:773, reading_from_cache:793, migrated_fingerprint:832, read_under_this_policy:853, annotation_read_under_this_policy:879, cache_reading:904, restamp_reading:946, reading_runtime:982, backfill_from_store:1024, review:1133, refine_plan:1391, apply_proposal:1451, planned_extents_ids:1538 |
| `nodes/routing.py` | routing:176 |
| `nodes/second_opinion.py` | settings:66, pin_of:91, opinion_cache_key:110, masked_text:156, second_opinion:174 |
| `nodes/speech.py` | diarization_measurement:162, stimulus_tokens:924, prompt_tokens:946, in_stimulus:962, declared_content:980, align_speech:1623, detect_speech:1662, declared_enrollment:1724, choose_enrollment:1755, speech:1791 |
| `nodes/taxonomy.py` | taxonomy:313 |
| `nodes/verdict.py` | contest_events_min:350, contest_rise_db_min:369, minimum_duration_s:383, event_tokens_n:409, explained_gate:718, reviewer_other_spans:742, separated_speakers_n:774, extent_reading:808, background_of:849, atypical_readings:868, final_coverage:971, task_audible:996, scan_state:1026, declared_expectation:1149, gate_readings:1162, flag_gate_readings:1187, reading_absences:1231, gate_conformance:1346, flag_gate_exemptions:1391, verdict:1457 |
| `nodes/voice.py` | read_tracks:161, read_evidence:190, qualifying_phonation:358, phonation_words:440, read_phonation:456, agreed_speech_spans:474, count_in_span:494, phonation_attributes:514, align_voice:528, detect_voice:696, voice:765 |
| `profile_template.py` | values_to_supply:66, write_template:208 |
| `prov_types.py` | - |
| `quality_join.py` | quality_join_parameters:39, touches:48, split_by_task:63, faults_against:88, drop_levels:109, separate_gates:129, deciding_kinds:148, stream_agreement:170, join_record:201 |
| `recording_vectors.py` | quantise_time:206, quantise_value:221, dequantise_time:237, dequantise_value:250, decimate:264, encode_trace:290, encode_waveform:310, encode_records:335, decode_records:349, read_store:433, stem_of:484, view_identity:505, view_task:527, role_kind:544, evaluation_bounds:1114, extract:1525, schema:1976, dictionary:2110, dictionary_document:2143, to_table:2157, shard_of:2174, is_run_root:2187, recording_dirs:2199, latest_recordings:2276, recording_folder:2327, scan:2342 |
| `recruited_conditions.py` | condition_kind_of:49, ledger_value:62, load_recruited_conditions:128 |
| `replay_diff.py` | replay_markers:182, split_generations:228, generation:249, diff_generations:428, replay_blocker:497, diff_store:518, diff_run:550, read_rows:645, aggregate:797, render_markdown:1056, write_report:1144 |
| `residue.py` | function_words:118, residue_rule:220, residue_method:248, is_non_lexical:281, is_proper_form:319, is_name_homograph:342, is_content_word:354, is_function_word:370, token_key:448, task_residue:551 |
| `review_inputs.py` | redaction_lexicon:25, lexicon_version:37, review_policy:43, policy_fingerprint:56, legacy_policy_fingerprint:74 |
| `review_page/__init__.py` | - |
| `review_page/page.py` | record_key:64, ordered:69, participant_summaries:81, index_of:187, page_html:277, pack_index:298, read_index:312, write_page:332 |
| `review_page/records.py` | branch_of:40, overlays:103, transcripts:160, stream_paths:221, spectrogram_of:249, review_record:302, records:370 |
| `review_page/shards.py` | run_dir_of:126, speech_row:164, shard_rows:218, parquet_bytes:274, wrapper_script:297 |
| `review_page/spectrogram.py` | settings:22, band_powers:35 C-3, quantised_levels:71, pack:99, unpack:114 |
| `routing_analysis/__init__.py` | - |
| `routing_analysis/detectors.py` | load_detector_profile:230, profile_as_table:251, profile_from_table:271, derive_thresholds:340, build_catalogue:391, sweep_points:509, detector_value:521, evidence_blocks:628, detector_catalogue:1651 |
| `routing_analysis/families.py` | task_family:22 |
| `routing_analysis/features.py` | bracket_type:160, read_store:287, invalidated_ids:303, value_stats:785, span_label_memberships:1041, onomatopoeic_vocabulary:1066, extract_features:1080 |
| `routing_analysis/gate_matrix.py` | load_disagreement_profile:104, gate_order:135, routing_branch_of:156, relative_margin:173, gate_matrix:311, unassigned_families:358, qualify_disagreements:493, group_disagreements:589, family_routing:792, family_states:852 |
| `routing_analysis/gate_plot.py` | ordered_families:92, panel_values:107, branch_boundaries:128, draw_gate_matrix:195, write_gate_matrix:277 |
| `routing_analysis/labels.py` | peak_key:84, airway_labels:99, families:123, label_sets:138, tracked_labels:154 |
| `routing_analysis/report.py` | recall_at_budgets:445, detector_recall_at_budgets:536, score_detector:575, disagreements:671, prevalence:703, label_prevalence:722, taxonomy_as_run:756, detector_by_name:809, bucket_coverage:848, bucket_augmentation:888, write_report:966, shard_schema:1242, shard_files:1307, load_features:1319, load_feature_column:1334, dump_features:1350 |
| `routing_analysis/ruleset.py` | max_token_repeat:230, load_ruleset:269, evaluate_emptiness:337, gate_value:354, gate_outcome_of:372, unavailable_reason:395, evaluate_gate:413, critical_blocks:426, unreadable_branches:444, evaluate_routes:463, tally_families:527, score_branches:600, gate_recall:674, branch_recall_curves:727, branches_on:758 |
| `routing_analysis/tables.py` | write_table:27, read_header:43, write_rows:60, flatten:75 |
| `run.py` | entity_subdir:169, prepare_run_layout:190, drive_decisions:327, corpus_path_of:524, run_triage:548 |
| `session_background.py` | session_background_parameters:52, kind_of:61, speech_mask:85, speech_residual_of:106, session_background_of:197 C-9, background_floor_for:268 |
| `speaker_share.py` | merge_intervals:16 C-16, subtract_intervals:34 C-16, speakers_within:63 |
| `speaker_vectors.py` | load_min_extent_s:83, tell_shared_stems_apart:168, read_task_extents:183, table_recordings:255, shard_of:297, gather:333, row_for:394, schema:552, to_table:574, embed_subject:592 C-10, scan:735 |
| `stimulus.py` | near_match:313, split_prompts:332, align_stimulus:411 |
| `task_audio.py` | task_extent:138, sample_bounds:181, cut:202 C-21, masks_in_cut:217, verify_masks:248, cut_key:272, cut_task_audio:336 |
| `task_catalogue.py` | expectation_of:214, read_task_list:240, task_list:306, branch_rows:320, kinds_of_entry:332, kinds_of:359, tasks_of_kind:373, is_kind:414, voice_reading_text:432, task_carrier:445, item_category_rule:458, has_trait:472, has_own_words:491, generates_items:504, task_lexicon_file:517, unused_voice_rows:531, resolve_task:604, task_attributes:637, recorded_task:649, task_from_attributes:664 |
| `task_content.py` | task_content_parameters:35, readings_for:44, reading_events:61, task_events:82, share_inside:112, sound_spelling:136, readings_disagree:150, misreading:164, agreed_runs:178, task_content_ids:200 |
| `task_events.py` | task_events_parameters:64, generic_view:99, generic_view_of:118, word_runs:144, speech_spans:164, modulation_candidates:199, event_snr_db:221, local_snr_db:240, entangled:272, impulse_explained:291, rhythm_of:330, task_event:411, dominant_cluster:447, clusters_of:461, touches:480, cluster_scores:493, task_cluster:522, inhale_start:560, decide:664, decision_inputs:688, evidence_of:712, envelope_edge:829, background_reading:878 |
| `task_extent.py` | task_extent_parameters:39, enabled:48, overlaps:61, median_interval_s:74, grow:130, reachable_outside:184, extent_check:231, modulation_events:261, trim_train:335, margined_extent:379, word_span:415, agreed_speech_runs:431, diarized_turns:457 |
| `task_lexicon.py` | packaged_phrases:52, category_phrases:81, rule_member:107, category_members:127, recording_category:193, declared_names_lexicon:207, task_lexicon:224 |
| `task_speech.py` | task_speech_parameters:56, voice_task_text:65, lexical_voice_family:77, non_lexical_family:89, item_set_family:104, narrative_family:116, speech_before:132, reads_task_speech:155, words_min_for:167, timed:271, task_text_ids:284, utterances:332, is_phrase:363, item_utterances:377, task_speech_of:410, after_last_event:489, category_member_ids:505, write_task_speech:524 |
| `task_squim.py` | task_squim_parameters:74, task_windows:121 C-14, summarise:149, branch_of_family:170, declared_family:183, weights_path:201, verify_weights:215, squim_scorer:238, extent_bounds:285, measure_key:305, measure_task_squim:336 C-25 |
| `triage_table.py` | column_dictionary:71, columns:80, sidecar:109, write_sidecar:129, branch_of:139, compact:164, evidence_text:195, field_text:215, recording_key:235, acquisition_by_recording:252, acquisition:274, store_readings:350, manifest_sources:399, run_tree_facts:434, rows:480, vector_readings:522, row:539, coverage_problems:628, write_tsv:668 |
| `viewer/__init__.py` | - |
| `viewer/build.py` | build:66, write:89 |
| `vocabulary.py` | breath_present:536, breath_conforms:549, breath_shortfall:566, breath_review_reading:591, cough_present:610, cough_conforms:622, cough_shortfall:638, cough_review_reading:653, ddk_present:669, ddk_shortfall:681, ddk_review_reading:698, release_ground_meanings:1187, is_operational:1198, ground_key:1213, release_value:1238, release_ground_key:1250, second_opinion_disagreements:1673, reviewer_quotes_unplaced:1773, second_opinion_phrases_predominant:1786, second_opinion_not_free:1800, opinion_reads_other_voice:1818, second_voice_signals:1839, probability_yes:1870, speaker_of:1884, reviewer_named_no_words:1902, deciding_reading:1939, reviewer_may_unmask:1971, final_release:2052, release_empty:2095, declared_task_performed:2257, declared_task_absent:2280, no_required_event:2318, ddk_absent_ground:2350, discard_contested:2364, nothing_captured:2396, task_event_heard:2409, join_unread:2429, speaker_explanations:3045, cohort_extent_fraction:3260, replaced_task_inputs:3279, fold_file_verdict:3318, standing_task_extents:4075 |
| `voice_phonation.py` | voice_phonation_parameters:45, frames_of:71, pitch_of:97 C-5, octave_checked:135, hum_of:223 C-9, speech_words:279, speech_mask:290, extent_of:298, run_f0_hz:381, continues:402, voiced_onset:519, holds_and_breaks:561, glide_of:620, measure_phonation:765 C-5, voice_task_extent:1035, phonation_reading_of:1092 |
| `word_arbitration.py` | activity_spans:51, held_voicing:69, phonation_holds:95, with_mask_gaps:137, arbitrate:201 C-8, arbitrate_words:258 |
| `workflow.py` | check_stages:64, listed_stages:91, off_notes:104, running_stages:128, require_stage:141 |
