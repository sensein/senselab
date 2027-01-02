# Coming from senselab 1.x

senselab 2.x is a new package: every task is declared with typed inputs and outputs, models are pinned to a
commit, and results are cached by content. Not every 1.x audio capability exists in 2.x yet. The tables below
list each one with its 2.x counterpart and a status: **same** (the same model and behavior), **renamed or
merged** (another name, or a combination of tasks), **partial** (some backends or options are missing),
**planned** (no counterpart yet; work is scheduled), **not planned yet** and **dropped**. A 2.x name without a link,
such as audio.separate, is a planned task that does not exist yet.

| Status | 1.x capabilities |
|---|---|
| partial | 32 |
| same | 8 |
| planned | 23 |
| renamed or merged | 37 |
| not planned yet | 9 |
| dropped | 2 |

### Speech to text

| 1.x | 2.x | Status | Note |
|---|---|---|---|
| transcribe_audios (Hugging Face) | [`audio.speech_to_text`](tasks/audio.speech_to_text.html) | partial | 1.x took any Hugging Face ASR model; the 2.x catalog has one, Whisper large-v3 turbo. |
| CrisperWhisper | [`audio.speech_to_text`](tasks/audio.speech_to_text.html) | same | The crisperwhisper backend. |
| Qwen3-ASR | [`audio.speech_to_text`](tasks/audio.speech_to_text.html) | partial | The qwen-asr backend; the vLLM engine and some tuning settings are not carried. |
| Canary-Qwen | [`audio.speech_to_text`](tasks/audio.speech_to_text.html) | partial | Inputs up to 40 s and no word times; 1.x cut long recordings at pauses. |
| NeMo ASR models | - | planned |  |
| Granite Speech | - | planned |  |
| fuse_word_streams (ASR ensemble) | [`audio.word_consensus`](tasks/audio.word_consensus.html) | partial | Matches the words by sequence and keeps every one with its agreement; no weights, speakers or calibration. |
| align_sources (consensus transcript of triage) | [`audio.word_consensus`](tasks/audio.word_consensus.html) | partial | Any number of transcripts; no choice between recognizers' times, and no bracketed sounds. |
| align_stimulus (triage) | [`metrics.expected_words`](tasks/metrics.expected_words.html) | partial | One expected text; no split into prompts, no near matches or swapped words, and `cow shed` is not `cowshed`. |
| WER, MER, WIL, WIP and CER | [`metrics.wer`](tasks/metrics.wer.html), [`metrics.mer`](tasks/metrics.mer.html), [`metrics.wil`](tasks/metrics.wil.html), [`metrics.wip`](tasks/metrics.wip.html), [`metrics.cer`](tasks/metrics.cer.html) | partial | Texts are first made alike by the normalizer of the Open ASR Leaderboard; `normalise="none"` takes them as written, as 1.x did. Words written together (`white paper`, `whitepaper`) count as correct, except in `metrics.cer`. |
| estimate_transcript_accuracy | [`metrics.asr_agreement`](tasks/metrics.asr_agreement.html) | partial | Measures how far two transcripts agree; 2.x predicts no error rate (the estimate is always absent). |

### Representation similarity

| 1.x | 2.x | Status | Note |
|---|---|---|---|
| compute_cca | [`metrics.cca`](tasks/metrics.cca.html) | partial | Two lists of embeddings of the same items, in the same order; a pair with an absent or missing member is left out. With `standardize=False` 1.x did not center, so a shift of every value changed the result; here each dimension is always centered. A constant dimension is dropped, and the mean is over the smaller rank after centering, not the smaller dimension count as in 1.x. Refused when either rank reaches one less than the number of items, since every correlation is then 1 by construction; when the ranks sum to more than that, a note counts the correlations that are 1 by construction. |
| compute_cka | [`metrics.cka`](tasks/metrics.cka.html) | partial | Two lists of embeddings of the same items, in the same order; a pair with an absent or missing member is left out. The kernel is a param, `linear` or `rbf`. The RBF width, `threshold` in 1.x, is `rbf_width`, so its squared width is `rbf_width` squared times the median squared distance, as in 1.x, and the regularization 1.x added to the Gram diagonal is not carried. It is the plain, biased estimator, as in 1.x, and takes three or more items. Standardization is off by default (1.x standardized by default), so a rotation leaves the value unchanged. |
| compute_cosine_similarity | [`audio.speaker_similarity`](tasks/audio.speaker_similarity.html) | renamed or merged | Already covered by `audio.speaker_similarity`, the cosine of two embeddings of one space; no second cosine task. |

### Diarization

| 1.x | 2.x | Status | Note |
|---|---|---|---|
| diarize_audios (pyannote) | [`audio.diarize`](tasks/audio.diarize.html) | same |  |
| Sortformer | [`audio.diarize`](tasks/audio.diarize.html) | partial | No speaker-count hints; the model is not for commercial use. |
| DiariZen, MOSS and VibeVoice | - | planned |  |
| child and adult speaker roles | [`audio.speaker_roles`](tasks/audio.speaker_roles.html) | same | Runs on a CPU too, takes recordings of any length, and hears the last part of each, which 1.x left out. |
| calculate_diarization_error_rate | [`metrics.der`](tasks/metrics.der.html) | partial | One number; the greedy speaker mapping, the error components and the returned mapping are not carried. collar and skip_overlap are new. |

### Speaker embeddings

| 1.x | 2.x | Status | Note |
|---|---|---|---|
| extract_speaker_embeddings_from_audios | [`audio.embeddings`](tasks/audio.embeddings.html) | partial | ECAPA only; 1.x took any SpeechBrain speaker encoder. |
| per-window speaker embeddings | [`signal.windows`](tasks/signal.windows.html), [`signal.crop`](tasks/signal.crop.html), [`audio.embeddings`](tasks/audio.embeddings.html) | renamed or merged | Windows, then cuts, then embeddings. |
| estimate_speaker_embedding_from_audios | [`audio.speaker_enrollment`](tasks/audio.speaker_enrollment.html) | partial | Contamination groups are ranked by size. |
| verify_speaker | [`audio.speaker_similarity`](tasks/audio.speaker_similarity.html) | renamed or merged | 2.x returns the score; the threshold is yours. |
| self-supervised embeddings (Hugging Face) | [`audio.embeddings`](tasks/audio.embeddings.html) | renamed or merged | The transformers backend with layers="all" and pool="none". |
| self-supervised embeddings (SpeechBrain) | - | not planned yet |  |
| S3PRL embeddings | - | planned |  |

### Dimensionality reduction

| 1.x | 2.x | Status | Note |
|---|---|---|---|
| compute_dimensionality_reduction | [`signal.reduce`](tasks/signal.reduce.html) | partial | PCA only, in pure numpy, of embeddings of one model reduced together; scaling to equal variance is a setting, off as in 1.x. t-SNE and UMAP are not here yet. It takes a list of embeddings of one space and returns a `ReducedEmbeddings`, not a tensor, with one row per row of a present value, its `source` and `row`, NaN rows for rows without an embedding, and `explained_variance_ratio` for the kept components. `n_components` is at most the number of directions the centered vectors vary in, and the sign of each component is fixed. The fit cannot be applied to new vectors, and the reduced vectors are still identifying data. |

### Voice activity

| 1.x | 2.x | Status | Note |
|---|---|---|---|
| detect_human_voice_activity_in_audios | the voice_activity pipeline; [`audio.diarize`](tasks/audio.diarize.html), [`signal.spans`](tasks/signal.spans.html) | renamed or merged |  |
| frame-level speech probabilities | Silero VAD, one value per 32 ms; [`audio.speech_probability`](tasks/audio.speech_probability.html) | renamed or merged | audio.scene_quality also gives a per-frame speech probability from Brouhaha. |
| qc_voice_activity_detection | - | planned |  |

### Enhancement and separation

| 1.x | 2.x | Status | Note |
|---|---|---|---|
| enhance_audios (SepFormer) | [`audio.enhance`](tasks/audio.enhance.html) | same | FRCRN is the default here; `model=sl.audio.enhance.models.SepFormer` gives the 1.x model, once you accept its terms. |
| enhance_audios (MetricGAN+, spectral masks) | - | planned |  |
| ClearVoice enhancement and residual | [`audio.enhance`](tasks/audio.enhance.html) | partial | Of the three ClearVoice enhancers, FRCRN_SE_16K only. `residual` is the input minus `enhanced` sample by sample, with no lag alignment or gain fit. |
| DriftSE | - | planned |  |
| separate_audios (ClearVoice) | [`audio.separate`](tasks/audio.separate.html) | partial | MossFormer2_SS_16K gives two channels of one `Audio`, in the model's order, not a list of two `Audio` values; each channel is scaled to the input's level. |
| UNASDiff separation | - | planned |  |
| super_resolve_audios | audio.super_resolve | planned |  |
| scene_quality (Brouhaha) | [`audio.scene_quality`](tasks/audio.scene_quality.html) | same |  |

### Voice cloning and speech synthesis

| 1.x | 2.x | Status | Note |
|---|---|---|---|
| clone_voices (Coqui kNN-VC) | - | not planned yet |  |
| SPARC voice conversion | - | not planned yet |  |
| synthesize_texts | audio.synthesize | planned |  |

### Forced alignment

| 1.x | 2.x | Status | Note |
|---|---|---|---|
| align_transcriptions (MMS) | [`audio.align`](tasks/audio.align.html) | same | The model is not for commercial use. |
| align_transcriptions (per-language wav2vec2 models, the 1.x default) | [`audio.align`](tasks/audio.align.html) | partial | These models are not carried; qwen-aligner is the permissive choice. |
| align_words_mms_fa (torchaudio) | - | planned |  |
| Qwen forced aligner | [`audio.align`](tasks/audio.align.html) | renamed or merged | The qwen-aligner backend; pasketti-phonetic is new. |
| compare_alignments | - | dropped | Test tooling. |

### Voice features

| 1.x | 2.x | Status | Note |
|---|---|---|---|
| Praat features (parselmouth) | [`audio.voice_features`](tasks/audio.voice_features.html) | renamed or merged | The praat backend; the pitch range comes from the FCPE tracker. |
| speech rate, cepstral peak prominence (CPP) and period marks | [`audio.voice_features`](tasks/audio.voice_features.html) | renamed or merged | The praat backend; speech rate and CPP are summary features, nuclei and period marks are Events. |
| phonation tracks (HNR, f0, formants) | [`audio.voice_features`](tasks/audio.voice_features.html) | renamed or merged | output="track". |
| held notes and glides in triage (voice_phonation) | [`signal.activity`](tasks/signal.activity.html), [`signal.spans`](tasks/signal.spans.html), [`signal.track_movement`](tasks/signal.track_movement.html) | partial | Holds, breaks, and how far the pitch moves; the example of `signal.track_movement` has the steps. The rules on a task that was asked for are not here. |
| openSMILE | [`audio.voice_features`](tasks/audio.voice_features.html) | partial | The opensmile backend gives the eGeMAPS summary only; 1.x took `feature_set` and `feature_level`. |
| torchaudio spectrogram, mel spectrogram, MFCC and filter banks | [`signal.spectrogram`](tasks/signal.spectrogram.html), [`signal.mel_filter_bank`](tasks/signal.mel_filter_bank.html) | renamed or merged | signal.spectrogram with scale linear, mel or mfcc; signal.mel_filter_bank applies the mel bank to a linear spectrogram. With the same frame, window, hop, and bands the values are torchaudio's, except that the MFCC decibel floor (80 dB below the highest value) is taken in each channel here and over all channels in torchaudio, and that an odd FFT length is rounded up to even. Frames are given in seconds, not in counts of samples, and returned as one row per frame with a column per bin, band or coefficient, not as a (frequency, time) tensor. |
| mel filter bank over spectrograms | [`signal.mel_filter_bank`](tasks/signal.mel_filter_bank.html) | renamed or merged | Takes a linear spectrogram from signal.spectrogram and the sampling rate it was made at, and applies the HTK bands, unnormalized, as signal.spectrogram with scale mel does, so the same frames give the same mel values. |
| extract_pitch_from_audios (torchaudio) | - | planned | audio.voice_features gives f0. |
| SQUIM speech quality | audio.speech_quality | planned |  |
| ClearVoice SpeechScore | - | planned |  |
| SPARC articulatory features | - | not planned yet |  |
| phonetic posteriorgrams and phone events | audio.posteriorgram and audio.phone_events | planned |  |
| posteriorgram measures (phone rate, durations, turn transitions) | - | not planned yet |  |
| extract_mean_phoneme_durations | [`signal.summarize`](tasks/signal.summarize.html) | planned | Works once posteriorgrams land. |
| extract_features_from_audios (all extractors at once) | - | planned | Run the tasks side by side in a pipeline. |
| extract_temporal_features | [`signal.windows`](tasks/signal.windows.html), [`signal.crop`](tasks/signal.crop.html), [`audio.voice_features`](tasks/audio.voice_features.html) | renamed or merged |  |
| band profile, LTAS, gammatone and spectral continuity | [`signal.spectrum`](tasks/signal.spectrum.html) | renamed or merged |  |
| Hilbert and RMS envelopes | [`signal.envelope`](tasks/signal.envelope.html) | renamed or merged |  |
| global_floor_dbfs | [`signal.background_level`](tasks/signal.background_level.html) | partial | The quietest stretch, not a percentile of the recording; `signal.activity` has the percentile inside. |
| how far an event stands out of the background around it in triage (task_events) | [`signal.above_background`](tasks/signal.above_background.html), [`signal.track_movement`](tasks/signal.track_movement.html) | partial | The height in dB; the example of `signal.above_background` has the steps. The limits for a clear, a faint, and an absent event are not here. |
| impulses in triage (background_model) | [`signal.above_background`](tasks/signal.above_background.html), [`signal.activity`](tasks/signal.activity.html), [`signal.select_rows`](tasks/signal.select_rows.html), [`signal.spans`](tasks/signal.spans.html) | partial | Short knocks and clicks by height, length, and how fast they rise, with limits of its own; the example of `signal.above_background`. |
| dynamic_range_normalize | - | not planned yet | Nothing in 2.x replaces it: audio.normalize_loudness applies one gain to the whole recording and does not change the dynamic range. |

### Health acoustics

| 1.x | 2.x | Status | Note |
|---|---|---|---|
| centred_cosine_similarity | [`audio.embedding_mean`](tasks/audio.embedding_mean.html), [`audio.embedding_centre`](tasks/audio.embedding_centre.html), [`audio.speaker_similarity`](tasks/audio.speaker_similarity.html) | partial | A HeAR helper in 1.x that returns an n-by-m matrix; 2.x centers embeddings and scores one pair. |
| HeAR embeddings and events | - | planned |  |

### Classification and emotion

| 1.x | 2.x | Status | Note |
|---|---|---|---|
| classify_audios | [`audio.classify`](tasks/audio.classify.html), [`labels.membership`](tasks/labels.membership.html) | renamed or merged | The top_k labels 1.x kept in the call are labels.membership. |
| YAMNet | [`audio.classify`](tasks/audio.classify.html) | same | The yamnet backend. |
| classify_emotions_from_speech (Hugging Face heads) | [`audio.classify`](tasks/audio.classify.html) | renamed or merged | The emotion model through the transformers backend. |
| emotion models with SpeechBrain, custom or regression heads | [`audio.vocal_affect`](tasks/audio.vocal_affect.html) | partial | A regression model of valence, arousal, and dominance. No SpeechBrain emotion model is ported. |
| emotion2vec | - | planned |  |
| label_scores and top_label | [`labels.membership`](tasks/labels.membership.html) | renamed or merged |  |
| AudioSet ontology categories | labels.ontology | planned |  |
| level_probe | - | dropped | Benchmark tooling. |

### Preprocessing

| 1.x | 2.x | Status | Note |
|---|---|---|---|
| resample_audios | [`signal.resample`](tasks/signal.resample.html) | same |  |
| downmix_audios_to_mono and select_channel_from_audios | [`signal.channels`](tasks/signal.channels.html) | renamed or merged |  |
| chunk_audios and extract_segments | [`signal.crop`](tasks/signal.crop.html) | renamed or merged |  |
| evenly_segment_audios | [`signal.windows`](tasks/signal.windows.html), [`signal.crop`](tasks/signal.crop.html) | renamed or merged |  |
| pad_audios and concatenate_audios | [`signal.pad`](tasks/signal.pad.html), [`signal.concatenate`](tasks/signal.concatenate.html) | renamed or merged |  |
| segment_audios_at_pauses and pause_aware_boundaries | [`signal.segment`](tasks/signal.segment.html) | partial | The greedy last pause that fits, with a threshold in place of the energy percentile. The 1.x default strategy, `dp`, is not carried. The pause is read from the largest RMS level over the channels, not the mean of the channels, and the cut is the middle sample of the pause, not its quietest frame. It gives intervals in integer nanoseconds for `signal.crop`, not the pieces themselves, and `max_s` is rounded down to whole samples. |
| loudness normalization | [`signal.loudness`](tasks/signal.loudness.html), [`audio.normalize_loudness`](tasks/audio.normalize_loudness.html) | renamed or merged | signal.loudness measures integrated loudness in LUFS after ITU-R BS.1770-4; audio.normalize_loudness applies one gain to a target you give. signal.filter and signal.rescale are new in 2.x. |
| compute_normalized_cross_correlation | [`signal.synchrony`](tasks/signal.synchrony.html) | partial | signal.synchrony gives the Pearson correlation, with the mean removed, at each lag, not the raw correlation over the energies; one channel, one clock, one rate, and NaN for a constant series. |
| propose_spans and span grouping | [`signal.activity`](tasks/signal.activity.html), [`signal.spans`](tasks/signal.spans.html) | renamed or merged |  |

### Data augmentation

| 1.x | 2.x | Status | Note |
|---|---|---|---|
| augment_audios, augment_audios_with_audiomentations and augment_audios_with_torch_audiomentations | [`audio.augment`](tasks/audio.augment.html), [`audio.reverberate`](tasks/audio.reverberate.html) | renamed or merged | All three are replaced by `audio.augment` and, for an impulse response, `audio.reverberate`, run one recording at a time; the `audiomentations` and `torch-audiomentations` backends are gone, and the change is plain numpy code. 1.x applied a `Compose` of transforms, each drawn from a range with a probability `p`. 2.x takes one named transform with exact values: `gain_db` in dB, `snr_db` over the whole recording for a named noise color, `shift_s` rounded to the nearest sample, and `clip` at a quantile of the whole recording, not at full scale. `applied` reports the values measured, `snr_db` and `clip_share`, and `seed` seeds the noise. Time stretch and pitch shift, mixing two recordings at a stated ratio, and the other transforms of those libraries, are not offered. `add_noise` puts nothing below `noise_low_hz` (20 Hz by default). |

### Quality control

| 1.x | 2.x | Status | Note |
|---|---|---|---|
| clipping and disruption detection | [`signal.qc`](tasks/signal.qc.html) | renamed or merged |  |
| the 21 qc_* measures | [`signal.qc`](tasks/signal.qc.html) | partial | Twenty of the 21 qc_* measures are `signal.qc` measures now; qc_voice_activity_detection stays planned, as do primary_speaker_ratio_metric and voice_signal_to_noise_power_ratio_metric, which need a diarization and voice activity respectively. proportion_clipped_metric is `at_range_fraction` (the share at full scale) and its plateaus below full scale are `clipped_fraction`; phase_correlation_metric is `channel_correlation`, the same Pearson correlation, which reads NaN, not 1 or 0, for one channel or no frame to measure. Values here are per window and per channel; 1.x gave one per recording, over all channels' samples or averaged. To combine channels, take the smallest headroom (and lead and tail, which 1.x counted only where all channels are silent), not the mean. Other differences are that variance is the population value (skew and kurtosis are as in 1.x); headroom past full scale is negative instead of an error; an empty window reads NaN, not 0 or 1; silence reads NaN for crest factor and modulation depth, not infinity or 0. The spectral SNRs use frames of 0.128 s at every rate (1.x, 2048 samples), leave silent frames out, measure each channel (1.x averaged the channels first) and read NaN with no frame left. On mono, 1.x took the noise percentile over frequency and not over time. On a 10 s test signal at 16 kHz, a tone on for half the time in noise, 1.x reads a gating SNR of 23.6 dB and this one 10.5 dB. 1.x's peak SNR also does not normalize its spectrum by the window, which alone makes it lower by 28.9 dB at 2048 samples. |
| check_quality and evaluate_dataset | - | planned |  |
| quality checks, taxonomies and file review | - | not planned yet |  |

### Input and output

| 1.x | 2.x | Status | Note |
|---|---|---|---|
| read_audios | a task takes a file path directly | renamed or merged |  |
| get_audio_files_from_directory | sl.Dataset.files | renamed or merged |  |
| save_audios | sl.write_audios | renamed or merged | Takes the results of a run and a folder, and names the files by record and output. |
| Audio.save_to_file, write_audio | sl.write_audio | partial | Writes FLAC, and WAV only for what FLAC cannot hold; the name ends in .flac or .wav. No other format. 16 bits for samples that are 16-bit numbers, else 24, or bits=16 for bits_per_sample=16. out_of_range is as in 1.x. A file that is there already is refused without replace=True. |
| Audio | the Audio kernel type | renamed or merged |  |
| AudioClassificationResult | [`audio.classify`](tasks/audio.classify.html), [`labels.membership`](tasks/labels.membership.html) | renamed or merged |  |
| AudioHints | dataset-profile sidecar fields | partial |  |
| plotting and playback | `senselab.plotting`: `plot_aligned` and `play` | renamed or merged |  |

### Other

| 1.x | 2.x | Status | Note |
|---|---|---|---|
| describe_audios (Audio Flamingo 3) | - | not planned yet |  |
| turn-taking projection (VAP) | - | not planned yet |  |
| detect_pii_in_audios | the speech_pii pipeline; [`text.pii_spans`](tasks/text.pii_spans.html), [`audio.redact`](tasks/audio.redact.html) | renamed or merged |  |
| PII detection rules cascade (rules.py) | [`text.pii_patterns`](tasks/text.pii_patterns.html) | partial | Has the patterns of 1.x. It has no names, places, organizations, professions, gazetteers, NER or demographics. |
| GLiNER PII (nvidia/gliner-pii) | [`text.pii_spans`](tasks/text.pii_spans.html) | renamed or merged | The `gliner` backend, asked the HIPAA-18 labels of 1.x in windows of the model's own length. |
| ask_decisions (typed questions to Clef) | [`text.decide`](tasks/text.decide.html) | renamed or merged | The pinned weights without Ollama; a long text is refused, not cut. The question sets stay with triage. |
| the review of a masked transcript in triage (Gemma) | [`text.judge_masking`](tasks/text.judge_masking.html) | renamed or merged | It lists what is still in the masked text. Proposals to redact or release, and the verdict, stay with triage. |
| plan_redactions and apply_redactions | [`audio.redact`](tasks/audio.redact.html) | renamed or merged |  |

### Text

| 1.x | 2.x | Status | Note |
|---|---|---|---|
| extract_embeddings_from_text | [`text.embeddings`](tasks/text.embeddings.html) | partial | One text a call (map over a list). One vector per text, or per token with `pool="none"`, through transformers. 1.x gave for a plain Hugging Face model every layer's vector for each token; 2.x gives the last layer only, so other layers are not reachable. The model's own pooling and normalization are read; a further layer of a sentence-transformers model (Dense) is not, so such a model needs `pool` and `normalize`. |

### Workflows

| 1.x | 2.x | Status | Note |
|---|---|---|---|
| extract_health_measurements | a health_measurements pipeline | planned |  |
| explore_conversation | an explore_conversation pipeline | planned |  |

In 1.x a task was a function over `Audio` objects, such as `transcribe_audios(audios, model)`. In 2.x every task is
called the same way, on a file or an object, with params by keyword:

```python
import senselab as sl

transcript = sl.audio.speech_to_text("interview.wav").outputs["transcript"]
```

## Faces in a video

In 1.x `extract_facial_affect` kept one face of each tile and frame, the largest, and `extract_face_geometry` one that
the model followed. In 2.x `video.facial_affect`, `video.face_landmarks`, and `video.face_embeddings` return every face,
each as a row with its box in pixels of the video. To keep the largest as 1.x did, choose it by the longer side of its
box:

```python
import numpy

import senselab as sl

tiles = sl.video.tiles("call.mp4").outputs["tiles"]
faces = sl.video.facial_affect("call.mp4", tiles).outputs["affect"]

side = faces.values[:, [faces.value_names.index(n) for n in ("face_width", "face_height")]].max(axis=1)
largest = {(faces.label[k], faces.start_ns[k]): k for k in numpy.argsort(side)}  # the last one stays: the largest
values = faces.values[sorted(largest.values())]  # a row per tile and frame, in their order
```

The largest face can be another person from one frame to the next. With `backend_params={"mediapipe": {"settings": {"num_faces": 1}}}`
the model of `video.face_landmarks` follows one face, as in 1.x.

The head angles of `video.face_landmarks` are not those of 1.x: they are fitted against the line from the face to the
camera, so 0 is a face turned to the camera wherever it is in the picture. The `toward_camera` score of
`extract_face_geometry` is gone, as it held a limit of its own. `video.gaze` gives `gaze_off_camera`, in degrees: state
your limit, such as `gaze_off_camera < 10`. That is False, too, for a face with no gaze (NaN): none found, or a head
turned further than `max_head_turn_deg`.

`count_faces` of the scene description is the column `n_faces` of `video.face_boxes`, which also says where the faces
are. It uses another detector, so the counts differ. The default of 2.x is Metrika's detector, which needs no permission.

The default before it, MediaPipe's, is still there. In a portrait, 1.x took parts of a coat for faces, and MediaPipe did
not. In a call with seven faces, 1.x counted 1 to 6 and MediaPipe 2 to 5: both miss small and tilted faces. YuNet counted
5 to 7; it has to be allowed once, as its training data has non-commercial terms. Metrika's counts on these two files are
not recorded.

## Poses in a video

`estimate_pose` read one picture and found the people itself, by MediaPipe or YOLO. `video.body_pose` reads a video and
measures the person in each box you give it, a row per person and frame, so you say who is measured. The places are in
pixels, not in shares of the picture. The default model gives 17 points; for the 33 of MediaPipe, name its model, as
the task's page shows. YOLO is not in 2.x.
