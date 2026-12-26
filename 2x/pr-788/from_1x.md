# Coming from senselab 1.x

senselab 2.x is a new package: every task is declared with typed inputs and outputs, models are pinned to a
commit, and results are cached by content. Not every 1.x audio capability exists in 2.x yet. The tables below
list each one with its 2.x counterpart and a status: **same** (the same model and behaviour), **renamed or
merged** (another name, or a combination of tasks), **partial** (some backends or options are missing),
**planned** (no counterpart yet; work is scheduled), **not planned yet** and **dropped**. A 2.x name without a link,
such as audio.separate, is a planned task that does not exist yet.

| Status | 1.x capabilities |
|---|---|
| same | 10 |
| partial | 11 |
| planned | 33 |
| not planned yet | 16 |
| renamed or merged | 23 |
| dropped | 2 |

### Speech to text

| 1.x | 2.x | Status | Note |
|---|---|---|---|
| transcribe_audios (Hugging Face) | [`audio.speech_to_text`](tasks/audio.speech_to_text.html) | same | Whisper large-v3 turbo through transformers. |
| CrisperWhisper | [`audio.speech_to_text`](tasks/audio.speech_to_text.html) | same | The crisperwhisper backend. |
| Qwen3-ASR | [`audio.speech_to_text`](tasks/audio.speech_to_text.html) | partial | The qwen-asr backend; the vLLM engine and some tuning settings are not carried. |
| Canary-Qwen | [`audio.speech_to_text`](tasks/audio.speech_to_text.html) | partial | Inputs up to 40 s and no word times; 1.x cut long recordings at pauses. |
| NeMo ASR models | - | planned |  |
| Granite Speech | - | planned |  |
| fuse_word_streams (ASR ensemble) | audio.word_consensus | planned |  |
| WER, MER, WIL, WIP and CER | [`metrics.wer`](tasks/metrics.wer.html) | partial | WER only. |
| estimate_transcript_accuracy | - | not planned yet | Reference-free accuracy estimate. |

### Diarization

| 1.x | 2.x | Status | Note |
|---|---|---|---|
| diarize_audios (pyannote) | [`audio.diarize`](tasks/audio.diarize.html) | same |  |
| Sortformer | [`audio.diarize`](tasks/audio.diarize.html) | partial | No speaker-count hints; the model is not for commercial use. |
| DiariZen, MOSS and VibeVoice | - | planned |  |
| child and adult speaker roles | - | not planned yet |  |
| calculate_diarization_error_rate | [`metrics.der`](tasks/metrics.der.html) | partial | One number; the greedy speaker mapping, the error components and the returned mapping are not carried. collar and skip_overlap are new. |

### Speaker embeddings

| 1.x | 2.x | Status | Note |
|---|---|---|---|
| extract_speaker_embeddings_from_audios | [`audio.embeddings`](tasks/audio.embeddings.html) | same | ECAPA only. |
| per-window speaker embeddings | [`signal.windows`](tasks/signal.windows.html), [`signal.crop`](tasks/signal.crop.html), [`audio.embeddings`](tasks/audio.embeddings.html) | renamed or merged | Windows, then cuts, then embeddings. |
| estimate_speaker_embedding_from_audios | [`audio.speaker_enrollment`](tasks/audio.speaker_enrollment.html) | partial | Contamination groups are ranked by size. |
| verify_speaker | [`audio.speaker_similarity`](tasks/audio.speaker_similarity.html) | renamed or merged | 2.x returns the score; the threshold is yours. |
| self-supervised embeddings (Hugging Face) | [`audio.embeddings`](tasks/audio.embeddings.html) | renamed or merged | The transformers backend with layers="all" and pool="none". |
| self-supervised embeddings (SpeechBrain) | - | not planned yet |  |
| S3PRL embeddings | - | planned |  |

### Voice activity

| 1.x | 2.x | Status | Note |
|---|---|---|---|
| detect_human_voice_activity_in_audios | the voice_activity pipeline; [`audio.diarize`](tasks/audio.diarize.html), [`signal.spans`](tasks/signal.spans.html) | renamed or merged |  |
| frame-level speech probabilities | - | not planned yet | audio.scene_quality gives a per-frame speech probability from Brouhaha. |
| qc_voice_activity_detection | - | planned |  |

### Enhancement and separation

| 1.x | 2.x | Status | Note |
|---|---|---|---|
| enhance_audios (SepFormer) | [`audio.enhance`](tasks/audio.enhance.html) | same |  |
| enhance_audios (MetricGAN+, spectral masks) | - | planned |  |
| ClearVoice enhancement and residual | - | planned |  |
| DriftSE | - | planned |  |
| separate_audios (ClearVoice) | audio.separate | planned |  |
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
| speech rate, cepstral peak prominence (CPP) and period marks | - | planned |  |
| phonation tracks (HNR, f0, formants) | [`audio.voice_features`](tasks/audio.voice_features.html) | renamed or merged | output="track". |
| openSMILE | [`audio.voice_features`](tasks/audio.voice_features.html) | same | The opensmile backend (eGeMAPS). |
| torchaudio spectrogram, mel spectrogram, MFCC and filter banks | signal.spectrogram | planned |  |
| mel filter bank over spectrograms | - | not planned yet |  |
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
| global_floor_dbfs | audio.noise_floor | planned |  |
| dynamic_range_normalize | - | not planned yet |  |

### Health acoustics

| 1.x | 2.x | Status | Note |
|---|---|---|---|
| centred_cosine_similarity | [`audio.embedding_mean`](tasks/audio.embedding_mean.html), [`audio.embedding_centre`](tasks/audio.embedding_centre.html), [`audio.speaker_similarity`](tasks/audio.speaker_similarity.html) | partial | A HeAR helper in 1.x that returns an n-by-m matrix; 2.x centres embeddings and scores one pair. |
| HeAR embeddings and events | - | planned |  |

### Classification and emotion

| 1.x | 2.x | Status | Note |
|---|---|---|---|
| classify_audios | [`audio.classify`](tasks/audio.classify.html), [`labels.membership`](tasks/labels.membership.html) | renamed or merged | The top_k labels 1.x kept in the call are labels.membership. |
| YAMNet | [`audio.classify`](tasks/audio.classify.html) | same | The yamnet backend. |
| classify_emotions_from_speech (Hugging Face heads) | [`audio.classify`](tasks/audio.classify.html) | renamed or merged | The emotion model through the transformers backend. |
| emotion models with SpeechBrain, custom or regression heads | - | planned |  |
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
| pad_audios and concatenate_audios | - | not planned yet |  |
| segment_audios_at_pauses | signal.segment | planned |  |
| loudness normalisation | audio.normalize_loudness | planned | signal.filter and signal.rescale are new in 2.x. |
| propose_spans and span grouping | [`signal.activity`](tasks/signal.activity.html), [`signal.spans`](tasks/signal.spans.html) | renamed or merged |  |

### Data augmentation

| 1.x | 2.x | Status | Note |
|---|---|---|---|
| augment_audios | audio.augment | planned |  |

### Quality control

| 1.x | 2.x | Status | Note |
|---|---|---|---|
| clipping and disruption detection | [`signal.qc`](tasks/signal.qc.html) | renamed or merged |  |
| the 21 qc_* measures | [`signal.qc`](tasks/signal.qc.html) | partial | Five measures so far; the rest are planned. |
| check_quality and evaluate_dataset | - | planned |  |
| quality checks, taxonomies and file review | - | not planned yet |  |

### Input and output

| 1.x | 2.x | Status | Note |
|---|---|---|---|
| read_audios | a task takes a file path directly | renamed or merged |  |
| get_audio_files_from_directory | sl.Dataset.layout and from_records | partial | No directory-glob helper. |
| save_audios | - | not planned yet | There is no public export of an enhanced or redacted Audio to a file yet. |
| Audio | the Audio kernel type | renamed or merged |  |
| AudioClassificationResult | [`audio.classify`](tasks/audio.classify.html), [`labels.membership`](tasks/labels.membership.html) | renamed or merged |  |
| AudioHints | dataset-profile sidecar fields | partial |  |
| plotting and playback | - | not planned yet |  |

### Other

| 1.x | 2.x | Status | Note |
|---|---|---|---|
| describe_audios (Audio Flamingo 3) | - | not planned yet |  |
| turn-taking projection (VAP) | - | not planned yet |  |
| detect_pii_in_audios | the speech_pii pipeline; [`text.pii_spans`](tasks/text.pii_spans.html), [`audio.redact`](tasks/audio.redact.html) | renamed or merged |  |
| plan_redactions and apply_redactions | [`audio.redact`](tasks/audio.redact.html) | renamed or merged |  |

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
