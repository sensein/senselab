# Audit of thresholds, parameters and ranges in senselab 2.x

Code read: `2x/phase-4`, plus the turn-taking (#827) and facial-analysis (#834) branches. Nothing was changed and no model was run. Paths are under `packages/senselab/src/senselab/` unless they start with `core:`. The order of harm is the author's own judgment. No value here is called robust, because for children, disordered voices, other languages and small faces almost none has been measured.

## 1. How many values

Seven independent readings were merged by a script, by path, nearby line, name and value.

| Reading | Lines | Distinct values |
|---|---|---|
| main | 238 | 238 |
| audio, by file / by effect | 240 / 284 | 228 / 270 |
| signal, metrics, labels, core, by file / by effect | 233 / 282 | 219 / 267 |
| video and text, by file / by effect | 354 / 432 | 332 / 406 |

- 2063 lines gave 1074 candidates; 651 were found by two or more readings and 423 by one.
- Each of the 423 was set against its line of code. 1 is wrong (`pasketti-phonetic` does scale its input). 77 are the same value under another name. 84 are not choices. 261 stay.
- **Merged set: 912 values**: 425 fixed in code, 253 in packaged settings, 122 params, 112 defaults of a wrapped library or model.
- 553 cannot be changed by a user, 327 can be changed in a call, 32 through a config or profile the user supplies.
- 276 were rated high risk by at least one reading; 128 of those cannot be changed (listed in the appendix).
- After the review, 226 values rest on one reading. 34 of these are library or model defaults: 9 were read in an installed library or cached model config, 25 were not checked beyond the line that calls the library.
- The 651 were not filtered again, so some are not choices. The matching is by rule and can be wrong for single rows.

**Missed by all.** Capture-recapture on the two readings of each area gives 3, 4 and 10 more values, about 17. This is a lower bound: the readings share one brief and one model family, so they miss the same things. The likeliest gap is defaults inside libraries that were not installed at the locked version.

**Left out as no choice (84 reviewed, plus those the brief skipped).** Examples: float32 precision, rounding of seconds to samples, `MIN_WLEN = 2`, chat templates, retry and memory settings.

## 2. The disputed points, settled

| Point | Result | How |
|---|---|---|
| Pitch ceiling 600 Hz, formant ceiling 5000 Hz | Both are params (`audio/tasks/voice_features/praat_backend.py:48,70`) and enter the key. 600 bounds the range for jitter, shimmer and HNR, not mean f0. The pitch study used 50 to 600 Hz for most trackers on adult speech, found no child corpus with reference pitch, and has no formant test. | code, study |
| Whisper, 128 tokens | Text is lost only with `timestamps="none"`; segment and word timestamps were not affected in the test (#918). `speech_pii` asks for segments. | run (coordinator) |
| CrisperWhisper repetition repair | On by default, never set by senselab. Its loop finder fires at 8 repeats of one token, 6 of two, 4 of three and 3 of four or five. One copy of the loop is kept. Installed 2.0.1 is the locked version. | finder function run on token lists |
| CrisperWhisper temperature fallback | On by default. A window with at least 5 s of speech and under 0.5 words per second is decoded again in the other mode; if that has 8 or more words and over twice as many, up to 12 random draws replace it. Seeds are fixed. | library source, 2.0.1 |
| pyannote `exclusive` | A param, on by default (`speaker_diarization/pyannote_backend.py:20`): overlapped speech goes to one speaker. | code |
| pyannote `min_active_ratio` | 0.2 of a 10 s window: a speaker with under 2 s alone in every window cannot form a group of their own. Not shown, not adjustable. | library source, 4.0.4; the lock has 4.0.7 |
| WER | English rules are the default for every language; `normalise="none"` turns them off. Run on strings: "किताब" becomes "कतब", "(be)cause" becomes "cause", "I w-w-want" becomes "iww want", "um" is dropped, "3,5" becomes "35". | run |
| ECG 200 beats a minute | `signal/data/peak_profiles/ecg_rpeak.yaml:9`. Above it the least prominent peaks are dropped without a note (`signal/tasks/peaks.py:199`). A dataset profile can replace it. | code |
| V-JEPA 2 crop | The processor scales the short side to 292 pixels and keeps the central 256 by 256. A 16:9 frame loses about half its width. | library source, 5.5.4; the lock has 5.27.1 and the model's own file was not read |
| SepFormer segments | Cut hard, no overlap (`audio/tasks/enhancement/speechbrain.py:179-187`). The length comes from a 2 GB memory budget, about 9 s; `segment_s` changes it. The derivation measured 3 to 73% difference between one 20 s pass and two 10 s segments, in seconds 10 to 16. | code, derivation |
| `signal` continuity and level | Depends on level (`signal/tasks/spectrum.py:270`): 0.918, 0.868 and 0.843 for the same noise at 0, -20 and -40 dB. | run on made-up noise |
| `text.pii_spans`, one bad quote | One quote with another capital letter fails the whole item (`text/tasks/pii_spans/engine.py:78-80`). It fails loudly, and the good spans are lost. | run |

**Can a user replace a packaged settings file?** No. Every file is read from the package, so the finder that said "none" is right about files. The other reading counted 40 values a user can set from outside a call. 35 of those are real, through four routes: the dataset profile (12 peak values), the run config's `pipelines` section (9), its `thresholds` and `identity` (7), and the execution profile (7). The other 5 are wrong: `core:runtime/data/comparison.yaml` and `identity_policies.yaml` are fixed.

## 3. Top 15

ADJUST: cannot be changed and should be. VISIBLE: can be changed, but the default is brittle and little says so. RELATIVE: better taken from the recording.

| # | Value | Judgment | Why | Recorded | Evidence for the value | Would a user notice | Status |
|---|---|---|---|---|---|---|---|
| 1 | Diarizer grouping: threshold 0.6, Fa 0.07, Fb 0.8, `min_active_ratio` 0.2 (`audio/tasks/speaker_diarization/pyannote.py:60,75`) | ADJUST | Decides how many speakers there are. A child who says little can join the adult. | Model commit only; not `min_active_ratio` | Model authors; none for children | No | Confirmed in code (model config, library 4.0.4) |
| 2 | English when no language is given (`speech_to_text/crisperwhisper.py:46`, `forced_alignment/mms.py:164`, `forced_alignment/qwen_aligner.py:122`) | VISIBLE | The recognizer's doc says it detects. In `speech_pii` the recognizer detects while the aligner uses English. | The param is empty | None | No | Confirmed in code (#919) |
| 3 | Repeated words cut to one copy, CrisperWhisper; 20 repeats, Qwen (`speech_to_text/crisperwhisper.py:269`, `qwen_asr.py:164`) | ADJUST | Removes real repetition: stuttering, syllable tasks. | No | Library authors | No | Confirmed by running (first), in library source (second) |
| 4 | Jitter and shimmer limits: longest period 0.02 s, period ratio 1.3, amplitude ratio 1.6 (`voice_features/praat.py:49,51`) | ADJUST | The most irregular voices are measured on their most regular parts. | Backend version only | Praat's defaults | No | Confirmed in code |
| 5 | Formant ceiling 5000 Hz (`praat_backend.py:70`) | VISIBLE, RELATIVE | An adult male setting for everyone; children need a higher one. | Yes | Praat's documentation | No | Value in code; effect from documentation |
| 6 | WER's English rules (`metrics/tasks/wer.py:26`) | VISIBLE | Drops vowel marks, fillers and text in parentheses, so errors there are not counted. | Yes | Open ASR Leaderboard, English | No | Confirmed by running |
| 7 | No silence, repetition or low-confidence guard for Whisper (`speech_to_text/huggingface.py:207-218`) | ADJUST | Words invented in silence look like speech. | No | None stated | Only through low confidence | Confirmed in code; effect from documentation |
| 8 | Sortformer onset and offset 0.5, four speakers, whole file in one pass (`speaker_diarization/sortformer.py:105`) | ADJUST | Quiet or distant speech is lost; a fifth speaker is merged; the model was trained on 90 s pieces. | No | NeMo defaults | No | Library source 2.7.3 (lock 3.0.0); the training length from documentation |
| 9 | Whisper 128 tokens with `timestamps="none"` (`huggingface.py:54`) | VISIBLE | The end of dense speech is lost. | Yes | 1.x | No | Confirmed by running (#918) |
| 10 | Pipelines cannot pass backend values (`pipelines/speech_pii.py`, `voice_activity.py:40-60`) | ADJUST | Every adjustable value above is out of reach in a pipeline. | n/a | n/a | Yes, unknown keys are refused | Confirmed in code |
| 11 | HNR silence 0.1; voicing 0.45 for pulses (`voice_features/praat.py:45,572`) | ADJUST | Weak or breathy voice is left out of its own measure. | Backend version only | Praat's defaults | No | First confirmed in code; second from documentation |
| 12 | Noise taken from the quietest tenth of frames (`signal/data/qc.yaml:18`) | ADJUST | Continuous speech reads as noisy, and home noise with speech over it reads as clean. | Task version only | None | No | Confirmed in code |
| 13 | Speaker vectors from 40 ms of audio (`audio/tasks/embeddings/speechbrain.py:26`) | VISIBLE | Very short turns get a vector that looks like any other. | n/a | The model's smallest input | No | Limit in code; effect not measured |
| 14 | Sentence marks `. ? !` and the ellipsis; whole-word matching (`text/tasks/conversation/lexicon.py:12-19`) | ADJUST | Without punctuation, or in Hindi, Chinese or Arabic, turns, questions and acts change. | Task version only | 1.x, unfitted | Sometimes, by a fault | Confirmed in code |
| 15 | Face confidence 0.5, faces scaled with the widest tile (#834: `video/data/face_landmarks.yaml:10`, `facial_affect.yaml:9`, `video/tile_frames.py:90`) | VISIBLE | Small and distant faces are missed first. | Yes | 1.x, unfitted | Yes, `face_present` | Confirmed in code; how many faces are missed is unknown |

Next in line: near-black limits 40 and 0.6, which can read a dim room as camera off (`video/data/frame_metrics.yaml:11,25`); softmax over AudioSet sounds that occur together (`audio/tasks/classify/transformers.py:53`); hard cuts in SepFormer; the V-JEPA 2 crop; the 200 beat cap for infants; one bad quote failing a text in `pii_spans`.

**Known or owned elsewhere, not ranked:** embedding bucket 0.1 (#916), MMS input scaling (#917), one face per tile, gaze constants, rotation of phone video, the example in the `localize_events` prompt.

**RELATIVE, with the risk**
- Formant ceiling: from the speaker's group, given once per person. A ceiling that moves between recordings changes formants by itself.
- Pause and stretched-word limits: from the speaker's own rate. A person who stretches many words hides them, as the present per-speaker score already can.
- Darkness: from the video's own light. A call that is dark throughout has nothing to compare with.

**FIXED, right to leave**
- Resampling filter (measured), filter orders, temperature 0 for generated answers, encoder check tolerances: they define the method or were measured.
- FCPE voicing 0.3 can stay the default for adults: chosen on one corpus, checked on another. For children it is unknown.

**Evidence in general.** Measured: FCPE voicing and range (adults), the resampler, the alignment margin (three utterances), the enrollment gap (simulated vectors). Fitted on one recognizer and meetings: `low_confidence_threshold` 0.45. The conversation, turn-taking, tile, face, gaze and frame settings are recorded as "inherited from 1.x and unfitted".

## 4. The four questions

**1. One way to set values for a use case.** There is none. Params enter the key and provenance, but must be repeated in every call; pipelines cannot pass them on; 553 values have no route.
*Recommendation:* a named settings profile in the run config, for example `settings: {name: home-children, audio.voice_features: {praat: {maximum_formant_hz: 8000}}}`. It fills task and backend params before the key is computed, for single calls and pipelines alike; a value in the call wins; unknown names are refused. The values then enter key and provenance as ordinary params, and each result lists the profile's name and every value that differs from the default. It needs #920 first, and hidden values must become backend params to be reachable. The peak profile (`dataset.fitted.peaks`) shows that checked, keyed profiles already work.

**2. Warning a user.** Some signals exist: the share of pitch frames outside the range, whether the range fell back, untimed words, invalid and cut replies, `face_present`, confidence. They are separate columns, and nothing compares them with what is usual.
*Recommendation:* every task with a cutoff returns one common measure, the share of its decisions that lie close to the cutoff, plus the count of what the cutoff removed. A large share means the value matters for this recording. First for: speech to text (repeats removed, windows decoded again), diarization (speakers dropped by `min_active_ratio`, distance of the closest two speakers), voice features (periods left out of jitter), quality control (share of quiet frames), faces (faces just under the confidence). Libraries that hide their scores need a small wrapper.

**3. Testing sensitivity.** The planned comparison (#912) takes several tools; one tool at several values is several tools, so no new design is needed. The robustness check (#914) supplies the varied recordings.
*Recommendation:* add a sweep to the comparison: one value, a list of settings, one recording set by condition; report the change in the result against the default, by condition. Start with these ten:

| Value | Range |
|---|---|
| pyannote threshold | 0.4 to 0.8 |
| pyannote Fa | 0.03 to 0.2 |
| pyannote `min_active_ratio` | 0.05 to 0.3 |
| Sortformer onset and offset | 0.3 to 0.7 |
| Repetition repair | on, off |
| Formant ceiling | 4500 to 8000 Hz |
| Pitch ceiling | 400 to 1000 Hz |
| FCPE voicing | 0.1 to 0.5 |
| Pause between turns (`pause_s`) | 0.15 to 0.5 s |
| Face confidence | 0.3 to 0.7 |

The ranges are the author's judgment. The three pyannote values, Sortformer's and the repetition repair must become params first.

**4. Stopping new hidden values.** The check named in P-17 does not exist. `scripts/check_fixed_parameters.py` looks only at names with endings such as `_S` or `_MS`; on this package it finds two places, both allowed. `check_config_derivations.py` checks that a settings key has a written reason, not that code holds no value.
*Recommendation:* one test per backend that compares a declared list of result-changing values with the code and with the pinned library or model config. A number in a comparison, or a library default that is not on the list, fails the test; each entry is a param or carries a one-line reason. Start with the values in the appendix as the allowed list and shrink it.

## 5. Proposed issues

| Title | Size | Done when |
|---|---|---|
| Diarizers show and accept their grouping and speech cutoffs | M | The values of rows 1 and 8 are backend params with today's defaults, are in the key, and match the pinned model in a test |
| Recognizers show and accept their repetition, fallback and silence guards | M | Rows 3 and 7 are backend params; the result counts repeats removed and windows decoded again |
| Voice features: expose Praat's perturbation and voicing limits | S | Rows 4 and 11 are params; the share of periods left out is a column |
| Named settings profile for a use case | L | One section of the run config fills params for calls and pipelines; key, provenance and result show it; unknown names are refused (after #920) |
| Report how close results lie to a cutoff | M | The common measure exists for the five tasks named under question 2 |
| Sweep one value in the comparison tool | M | The ten values above run on one public set, reported by condition (with #912) |
| Check for hidden values in tasks and wrapped libraries | M | The test of question 4 runs in CI; a new unlisted number fails it |
| WER: refuse or warn on English rules for other languages | S | A language other than English does not get English rules in silence; vowel marks are kept (with #876) |
| Quality control settings as params | S | `snr_noise_percentile`, clip and click limits can be given in a call |
| `pii_spans`: keep the good spans when one quote is not found | S | The result cannot be mistaken for complete; the item names the missing quote, and redaction refuses |

Row 2 is #919, row 9 is #918.

## 6. Not verified

- No value was tested on children, disordered voices, home recordings or small faces. All statements about them are judgment.
- Local libraries older than the lock: pyannote 4.0.4 (4.0.7), NeMo 2.7.3 (3.0.0), transformers 5.5.4 (4.57.6 to 5.27.1), MediaPipe 1.1.1 (0.10.33). Not compared with the lock: MaAI, py-feat.
- V-JEPA 2: the pinned model's own processor file. Praat's internal defaults come from its documentation.
- 25 library defaults found by one reading. Values found by two readings were not all checked again.
- Whether CrisperWhisper's repair changes real disordered speech, and how often.

## Appendix: rated high risk and not changeable (128)

"Runs" is the number of readings that found it. The last column is a finder's words, not a finding.

| Where | Value | Place | Runs | Who it can hurt (as the finders wrote it) |
|---|---|---|---|---|
| `audio/tasks/embeddings/memory.py:76` | length limit capped at longest measured = 180 (profile points 30-180) | literal | 2 | high: long conversations |
| `audio/tasks/embeddings/speechbrain.py:27` | ECAPA minimum input = 0.04 | literal | 2 | high: children, long conversations |
| `audio/tasks/embeddings/speechbrain.py:49` | speechbrain: encode_batch normalize=False and sentence mean_var_norm ( = False; per-utterance mean norm, 80 mels | library | 2 | high: home recordings, children, disordered voices |
| `audio/tasks/enhancement/speechbrain.py:184` | segment overlap = 0, hard cuts, no crossfade | literal | 2 | high: long conversations, disordered voices, children |
| `audio/tasks/forced_alignment/common.py:115` | MARGIN_SAMPLES = 8000 (0.5 s) | literal | 3 | high: long conversations, children (overlap) |
| `audio/tasks/forced_alignment/common.py:211` | confine rule = word crossing segment edge loses span; no tolerance | literal | 2 | high: children, disordered voices, long conversations |
| `audio/tasks/forced_alignment/ctc.py:44` | characters outside vocabulary dropped = silently dropped; word with none unplaced | literal | 2 | high: languages other than English |
| `audio/tasks/forced_alignment/ctc.py:71` | path end frame and no insertion/skip states = best frame for last token | literal | 2 | high: children, disordered voices |
| `audio/tasks/forced_alignment/ctc.py:126` | phone decoding = greedy argmax, no beam, no minimum probability | literal | 1 | high: children, disordered voices |
| `audio/tasks/forced_alignment/mms.py:134` | transformers: do_normalize=true in preprocessor_config.json is NOT app = raw waveform | library | 2 | high: home recordings, children, disordered voices, languages other than English |
| `audio/tasks/forced_alignment/pasketti_phonetic.py:161` | pasketti language = en only | literal | 2 | high: non-English |
| `audio/tasks/forced_alignment/qwen_aligner.py:98` | qwen_asr 0.0.6: fix_timestamp repairs non-monotonic times (runs of <=2 = 2 | library | 2 | high: disordered voices, children |
| `audio/tasks/redact/mask.py:134` | segment fallback when words and text differ = mask whole segment span | literal | 2 | high: non-English, disordered voices |
| `audio/tasks/scene_quality/brouhaha.py:96` | brouhaha checkpoint trained on synthetic English-corpus mixtures (mode = SNR and C50 outputs | library | 2 | high: children, disordered voices, non-English |
| `audio/tasks/speaker_diarization/pyannote.py:60` | pyannote community-1 clustering.Fa, Fb = 0.07, 0.8 | library | 3 | high: long conversations, children |
| `audio/tasks/speaker_diarization/pyannote.py:60` | pyannote community-1 clustering.threshold = 0.6 | library | 3 | high: children, home recordings, long conversations |
| `audio/tasks/speaker_diarization/pyannote.py:75` | pyannote PLDA (pinned plda/) [pinned model config] = VoxCeleb-trained transform | library | 1 | high: children, disordered voices, non-English |
| `audio/tasks/speaker_diarization/pyannote.py:75` | pyannote community-1 segmentation powerset (model card): speakers per  = 3 per 10 s chunk, 2 at once | library | 2 | high: home recordings, children |
| `audio/tasks/speaker_diarization/pyannote.py:75` | pyannote embedding model and window (checkpoint) [pinned model config] = WeSpeaker ResNet34, VoxCeleb; 5 s training chunks | library | 1 | high: children, disordered voices, non-English |
| `audio/tasks/speaker_diarization/pyannote.py:75` | pyannote.audio VBxClustering filter_embeddings min_active_ratio = 0.2 | library | 2 | high: children, long conversations |
| `audio/tasks/speaker_diarization/sortformer.py:22` | Sortformer speaker limit = 4 | library | 3 | high: long conversations, home recordings |
| `audio/tasks/speaker_diarization/sortformer.py:105` | NeMo Sortformer onset, offset = 0.5, 0.5 | library | 3 | high: home recordings, children, disordered voices |
| `audio/tasks/speaker_diarization/sortformer.py:105` | NeMo Sortformer v1 offline, whole file in one pass (model card trained = no chunking | library | 2 | high: long conversations, languages other than English, children |
| `audio/tasks/speaker_enrollment/centroid.py:104` | largest group wins; tie lowest label = majority | literal | 2 | high: children, home recordings |
| `audio/tasks/speech_to_text/canary_qwen.py:38` | PROMPT = Transcribe the following: | literal | 3 | high: disordered voices, children |
| `audio/tasks/speech_to_text/canary_qwen.py:39` | canary language = en only | literal | 2 | high: non-English |
| `audio/tasks/speech_to_text/crisperwhisper.py:269` | crisperwhisper 2.0.1 early_eot_recovery = True | library | 2 | high: disordered voices, children |
| `audio/tasks/speech_to_text/crisperwhisper.py:269` | crisperwhisper 2.0.1 hallucination_mitigation = True | library | 2 | high: disordered voices, children |
| `audio/tasks/speech_to_text/crisperwhisper.py:269` | crisperwhisper 2.0.1 timestamp_aware_drop = True | library | 2 | high: disordered voices, children, non-English |
| `audio/tasks/speech_to_text/crisperwhisper.py:269` | crisperwhisper MIN_WORDS_PER_SEC, MIN_SPEECH_SEC = 0.5, 5.0 | library | 3 | high: disordered voices (slow speech) |
| `audio/tasks/speech_to_text/crisperwhisper.py:269` | crisperwhisper context_words, drop_words = 12, 2 | library | 3 | high: disordered voices, children |
| `audio/tasks/speech_to_text/crisperwhisper.py:269` | crisperwhisper hallucination_mitigation (repair thresholds) = 8 (1-2 tokens), 4 (3), 3 (4-5) | library | 3 | high: disordered voices (repetition), children |
| `audio/tasks/speech_to_text/huggingface.py:211` | task not set (transcribe from generation_config) = model default | literal | 2 | high: non-English, children, disordered voices |
| `audio/tasks/speech_to_text/huggingface.py:218` | Whisper compression_ratio_threshold, logprob_threshold, temperature fa = unset | library | 2 | high: disordered voices, home recordings |
| `audio/tasks/speech_to_text/huggingface.py:218` | Whisper no_speech_threshold = unset | library | 3 | high: home recordings, long conversations, children |
| `audio/tasks/speech_to_text/huggingface.py:218` | transformers Whisper generate temperature fallback thresholds (compression = None (disabled) | library | 2 | high: home recordings, disordered voices, children |
| `audio/tasks/speech_to_text/qwen_asr.py:46` | qwen-asr max input = 120 | literal | 2 | high: long conversations |
| `audio/tasks/speech_to_text/qwen_asr.py:164` | qwen_asr detect_and_fix_repetitions threshold = 20 | library | 3 | high: disordered voices, syllable repetition tasks |
| `audio/tasks/speech_to_text/token_confidence.py:77` | word boundary is leading space = space | literal | 2 | high: languages other than English |
| `audio/tasks/speech_to_text/token_confidence.py:130` | word confidence is product of token probabilities = exp(sum logprob) | literal | 1 | high: languages other than English, children |
| `audio/tasks/turn_taking/maai.py:32` (#827) | MODEL_ID = maai-kyoto/vap_en_kyoto | literal | 2 | high: languages other than English, children, disordered voices |
| `audio/tasks/turn_taking/maai.py:40` (#827) | BACKCHANNEL_MODEL = maai-kyoto/vap_bc_en @ 3ff203c | literal | 2 | high: languages other than English, children |
| `audio/tasks/turn_taking/maai.py:168` (#827) | MaAI Maai() unset options (model.py) = use_kv_cache True, inference_chunk_frames 1, 20 ms padding | library | 2 | high: home recordings, quiet child voices |
| `audio/tasks/turn_taking/maai.py:170` (#827) | lang = en | literal | 2 | high: languages other than English |
| `audio/tasks/voice_features/opensmile.py:37` | eGeMAPS functional percentiles = 20, 50, 80 | library | 2 | high: children |
| `audio/tasks/voice_features/opensmile.py:142` | openSMILE eGeMAPSv02 formant maxF, nFormants = 5450, 5 | library | 3 | high: children |
| `audio/tasks/voice_features/opensmile.py:142` | openSMILE eGeMAPSv02 voicingCutoff = 0.70 | library | 3 | high: disordered voices, home recordings |
| `audio/tasks/voice_features/praat.py:45` | HNR_SILENCE_THRESHOLD = 0.1 | literal | 3 | high: disordered voices, home recordings, long conversations |
| `audio/tasks/voice_features/praat.py:49` | PERIOD_LIMITS longest period = 0.02 | literal | 3 | high: disordered voices (creak) |
| `audio/tasks/voice_features/praat.py:49` | PERIOD_LIMITS maximum period factor = 1.3 | literal | 3 | high: disordered voices |
| `audio/tasks/voice_features/praat.py:49` | PERIOD_LIMITS shortest period = 0.0001 | literal | 3 | high: disordered voices |
| `audio/tasks/voice_features/praat.py:51` | AMPLITUDE_FACTOR = 1.6 | literal | 3 | high: disordered voices |
| `audio/tasks/voice_features/praat.py:176` | f0 summary uses all voiced frames, not the range = no range filter | literal | 2 | high: home recordings, children, disordered voices |
| `audio/tasks/voice_features/praat.py:253` | FCPE bundled weights training domain (torchfcpe docs) = general singing/speech model | library | 2 | high: disordered voices, children |
| `audio/tasks/voice_features/praat.py:419` | unranged groups become NaN = no pitch gives NaN | literal | 1 | high: disordered voices (aphonia) |
| `audio/tasks/voice_features/praat.py:467` | intensity subtract_mean = True | literal | 2 | high: home recordings (gain) |
| `audio/tasks/voice_features/praat.py:473` | intensity mean over all frames = energy mean, pauses included | literal | 2 | high: home recordings, long conversations |
| `audio/tasks/voice_features/praat.py:475` | intensity range ratio over whole file = max dB / min dB | literal | 2 | high: home recordings |
| `audio/tasks/voice_features/praat.py:514` | Praat to_pitch_cc voicing_threshold (glottal pulses) = 0.45 | library | 2 | high: disordered voices |
| `audio/tasks/voice_features/praat.py:546` | Praat to_pitch_ac voicing_threshold (spectral moments) = 0.45 | library | 3 | high: disordered voices |
| `audio/tasks/voice_features/praat.py:547` | Praat to_spectrogram maximum_frequency = 5000 | library | 3 | high: children |
| `audio/tasks/voice_features/praat.py:586` | Praat To PointProcess (periodic, cc) voicing defaults = 0.45 | library | 3 | high: disordered voices |
| `core:runtime/data/identity_policies.yaml:9` | close: quantised types = annotation audio embedding events intervals layer-embeddings | yaml | 2 | high: reuse of results across differing inputs |
| `data/embedding_gap_significance.yaml:5` | margin = 5.0 | yaml | 3 | high: children, disordered voices, home recordings |
| `data/server_settings/pii_spans_vllm.yaml:13` | max_model_len = 8192 | yaml | 2 | high: long conversations |
| `labels/tasks/membership.py:49` | no lowest score for a label = none | literal | 1 | high: home recordings, disordered voices, children |
| `metrics/data/open_asr_english.json:7` | english_spelling_normalizer = 1743 pairs; also ok/kay->okay, mm->hmm | yaml | 2 | high: other languages sharing spellings |
| `metrics/open_asr/normalizer.py:42` | ADDITIONAL_DIACRITICS = 16 letter folds | literal | 2 | high: languages other than English |
| `metrics/open_asr/normalizer.py:74` | drop category Mn and MSP = marks removed, symbols to space | literal | 2 | high: languages other than English |
| `metrics/open_asr/normalizer.py:602` | filler_words = ah-ha, a+h+m*, h+m+, um, er, mm, mhm, huh, hum ... (29 patte | literal | 2 | high: disordered speech, children, non-English |
| `metrics/open_asr/normalizer.py:639` | replacers = o-clock, contractions, titles, st->saint, gen->general | literal | 2 | high: languages other than English |
| `metrics/open_asr/normalizer.py:705` | parenthesis removal = (..) removed | literal | 2 | high: children and disordered speech transcripts |
| `metrics/open_asr/normalizer.py:712` | digit comma and period removal = regex | literal | 1 | high: languages other than English |
| `metrics/tasks/_agreement.py:42` | _PUNCTUATION = [^\w\s'] | literal | 2 | high: languages other than English |
| `metrics/tasks/_agreement.py:51` | tokens split on whitespace = lowercase, split | literal | 1 | high: Chinese, Japanese, Thai |
| `metrics/tasks/wer.py:46` | segment join = texts joined by space, split on whitespace | literal | 1 | high: languages without word spaces |
| `multimodal/frames.py:726` | rotation metadata = not applied by decoder | library | 1 | high: phone home recordings; standardize first applies rotation |
| `pipelines/speech_pii.py:31` | pipeline settings: ASR and alignment backend params = not settable | literal | 1 | high: languages other than English, disordered voices, children |
| `pipelines/voice_activity.py:59` | voice activity: union of turns, no gap or duration rule = 0 | literal | 3 | high: home recordings, children |
| `signal/data/qc.yaml:15` | discontinuity_local_factor = 10 | yaml | 3 | high: children, disordered voices (abrupt onsets, plosives, quiet rooms) |
| `signal/data/qc.yaml:18` | snr_noise_percentile = 10 | yaml | 3 | high: disordered voices, children, home recordings |
| `signal/data/synchronize.yaml:3` | min_correlation = 0.5 | yaml | 3 | high: home recordings (different devices, noise) |
| `signal/tasks/mask_by_label.py:126` (#827) | raised-cosine ramp outside span = 0.5-0.5cos | literal | 2 | high: children, disordered voices |
| `signal/tasks/mask_by_label.py:132` (#827) | overlapping masks = max gain; no separation | literal | 1 | high: home recordings (single microphone overlap) |
| `signal/tasks/peaks.py:199` | rate cap over whole series = floor(max_rate_hz*frames/rate) | literal | 2 | high: infants, home recordings, long recordings |
| `signal/tasks/qc.py:201` | clip extremes = file max and min only | literal | 1 | high: long conversations, home recordings |
| `signal/tasks/regularize.py:151` | numpy.interp = linear, edge value held | literal | 2 | high: home wearables (consumer ignoring gaps) |
| `signal/tasks/spectrum.py:270` | continuity transform = log1p of magnitude, clip [0,1] | literal | 2 | high: home recordings, children (level) |
| `text/tasks/conversation/contributions.py:53` | utterance split = after sentence-final mark | literal | 2 | high: children, disordered voices, languages other than English |
| `text/tasks/conversation/contributions.py:68` | word requirement = timed, single token leaves | literal | 2 | high: languages other than English (no word spaces) |
| `text/tasks/conversation/dialogue_acts_rules.py:36` | question word first with ? or no mark = rule order | literal | 1 | high: languages other than English |
| `text/tasks/conversation/dialogue_acts_rules.py:37` | rule order = question, directive, social, response, statement | literal | 1 | high: non-English; unpunctuated ASR |
| `text/tasks/conversation/dialogue_acts_rules.py:50` | please-first needs len(head) > 1 = 1 | literal | 2 | high: languages other than English |
| `text/tasks/conversation/dialogue_acts_rules.py:52` | yes-no needs len(head) > 1 = 1 | literal | 1 | high: languages other than English |
| `text/tasks/conversation/dialogue_acts_rules.py:55` | "please" anywhere needs len(tokens) > 2 = 2 | literal | 2 | high: languages other than English |
| `text/tasks/conversation/disfluencies.py:151` | repetition definition = exact immediate token repeat, fillers skipped | literal | 1 | high: stuttering, disordered speech |
| `text/tasks/conversation/disfluencies.py:154` | repetition match = exact token equality, any non-exempt word | literal | 2 | high: disordered voices (stuttering), children |
| `text/tasks/conversation/disfluencies.py:166` | duration per letter = word duration / alphabetic characters | literal | 2 | high: languages other than English, children |
| `text/tasks/conversation/disfluencies.py:172` | zero-spread guard and std = population std of one speaker, all words | literal | 2 | high: disordered voices |
| `text/tasks/conversation/lexicon.py:12` | _EDGE/_BRACKETS/_CLOSING punctuation = ASCII and some European marks | literal | 2 | high: languages other than English |
| `text/tasks/conversation/lexicon.py:16` | sentence marks = . ? ! and ellipsis | literal | 3 | high: languages other than English |
| `text/tasks/conversation/lexicon.py:19` | lower-case whitespace tokenization = split on spaces | literal | 1 | high: languages other than English |
| `text/tasks/conversation/lexicon.py:77` | is_cutoff = word ends in dash with a letter | literal | 1 | high: disordered voices, children (ASR omits fragments) |
| `text/tasks/conversation/turn_markers.py:18` | ANYWHERE/AFTER_FIRST/OPENING strategy rules (lines 18-41) = position rules | literal | 2 | high: non-English |
| `text/tasks/conversation/turn_markers.py:97` | content words = non-stopword with a letter, trailing hyphen removed | literal | 1 | high: languages other than English |
| `text/tasks/conversation/turns.py:160` | asked(): question test = last word ends with ? and asker not moved on | literal | 2 | high: languages other than English, children |
| `text/tasks/conversation/turns.py:184` | backchannel rule = lexical OR (overlapped AND covered) AND not asked | literal | 2 | high: non-English falls back to full overlap only |
| `text/tasks/pii_spans/engine.py:20` | MODEL_ID = google/gemma-4-31B-it-qat-w4a16-ct | literal | 2 | high: non-English names, disordered ASR text |
| `text/tasks/pii_spans/engine.py:25` | MAX_NEW_TOKENS = 2048 | literal | 3 | high: long conversations |
| `text/tasks/pii_spans/engine.py:78` | quote location = exact case-sensitive text.find | literal | 2 | high: languages other than English, disordered voices, children |
| `text/tasks/pii_spans/engine.py:83` | all substring occurrences marked = no word boundary | literal | 1 | high: all groups, long conversations |
| `text/tasks/pii_spans/engine.py:95` | cross-category overlap = item fault | literal | 2 | high: long conversations |
| `text/tasks/pii_spans/transformers.py:39` | no chunking: whole text in one prompt = single user turn | literal | 1 | high: long conversations |
| `text/tasks/pii_spans/vllm.py:17` | SAMPLING temperature/max_tokens = 0 / 2048 | literal | 2 | high: long conversations |
| `video/tasks/embeddings/transformers.py:92` | VJEPA2 video processor resize + center crop (video_preprocessor_config = shortest edge 292, crop 256x256 | library | 2 | high: small faces, home recordings (off-center subject), children |
| `video/tasks/face_landmarks/mediapipe.py:126` (#834) | measured face = faces[0] | literal | 2 | high: two people in tile |
| `video/tasks/face_landmarks/mediapipe.py:175` (#834) | blendshape model = MediaPipe coefficients | library | 1 | high: children, facial palsy |
| `video/tasks/face_landmarks/mediapipe.py:222` (#834) | video mode smoothing = landmark smoothing when num_faces=1 | library | 1 | high: children; blink and tremor measures |
| `video/tasks/face_landmarks/mediapipe.py:234` (#834) | MediaPipe FaceLandmarker bundle short-range face detector and NMS defa = library default | library | 1 | high: small faces, children |
| `video/tasks/facial_affect/pyfeat.py:26` (#834) | emotion set = 7 basic emotions | literal | 1 | high: children, neurological conditions |
| `video/tasks/facial_affect/pyfeat.py:79` (#834) | largest face is measured = largest | literal | 3 | high: children (with a parent) |
| `video/tasks/gaze.py:95` (#834) | gaze formula = head angle - gain * iris offset | literal | 2 | high: children, small faces |
| `video/tasks/localize_events/vllm.py:32` | QWEN3_OMNI = Qwen/Qwen3-Omni-30B-A3B-Instruct | literal | 2 | high: children, disordered voices, languages other than English |
| `video/tasks/localize_events/vllm.py:92` | Qwen3-Omni processor frame resize (preprocessor_config.json: 3136 to 1 = library default | library | 2 | high: small faces |
| `video/tasks/sample_frames/pyav.py:41` | distance metric = half L1 of per-channel histograms, channel mean | literal | 1 | high: participant moves or swaps in unchanged scene |
| `video/tasks/tiles/opencv.py:39` (#834) | CASCADE = haarcascade_frontalface_default.xml | literal | 2 | high: children (turned or tilted heads), small faces |
| `video/tasks/tiles/opencv.py:75` (#834) | OpenCV detectMultiScale minSize unset (OpenCV docs; cascade 24x24) = 24x24 | library | 2 | high: small faces |
| `video/tile_frames.py:90` (#834) | common downscale factor = tile_width / widest tile | literal | 2 | high: small faces |
