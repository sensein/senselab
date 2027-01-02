# All tasks

Every task senselab declares, by modality and by API name. To start from what you want to know instead, use the
[questions on the home page](index.html#what-do-you-want-to-know-about-a-recording). The same list for machines is
[`tasks.json`](tasks.json).

`signal` tasks work on series of any modality, such as audio or accelerometry. `labels` and `metrics` tasks work
on the outputs of other tasks.

## By modality

### Audio

| Task | What it gives |
|---|---|
| [`audio.speech_to_text`](tasks/audio.speech_to_text.html) | What was said: the text, divided into segments and, by default, words, each with its start and end time. |
| [`audio.align`](tasks/audio.align.html) | The same words, each placed where it is spoken in the audio. |
| [`audio.diarize`](tasks/audio.diarize.html) | Who speaks when: one interval per speaker turn, labeled by an anonymous speaker label. |
| [`audio.embeddings`](tasks/audio.embeddings.html) | A vector that places the recording in the model's space: recordings that sound alike are close. |
| [`audio.classify`](tasks/audio.classify.html) | A score per label of the model, window by window: sound events for AudioSet models, emotion categories for the emotion model. |
| [`audio.speaker_enrollment`](tasks/audio.speaker_enrollment.html) | One reference vector for a speaker, pooled from their recordings. |
| [`audio.speaker_similarity`](tasks/audio.speaker_similarity.html) | How alike two voice embeddings are. |
| [`audio.embedding_mean`](tasks/audio.embedding_mean.html) | The mean of a set of embeddings. |
| [`audio.embedding_centre`](tasks/audio.embedding_centre.html) | The embedding with the center subtracted. |
| [`audio.enhance`](tasks/audio.enhance.html) | The recording with background noise suppressed. |
| [`audio.separate`](tasks/audio.separate.html) | The two voices the model separated, as two channels of one recording. |
| [`audio.scene_quality`](tasks/audio.scene_quality.html) | Frame by frame: the probability that speech is present, the signal-to-noise ratio and the room's clarity (C50, how much reverberation blurs speech). |
| [`audio.speech_probability`](tasks/audio.speech_probability.html) | For each 32 ms chunk of the recording, the model's probability that it holds speech. |
| [`audio.speaker_roles`](tasks/audio.speaker_roles.html) | When each voice type of the model is heard, in the model's own labels: `child`, `adult` and `both` with `whisper-child-adult`; `KCHI` (the child who wears the recorder), `OCH` (another child), `MAL` (a man) and `FEM` (a woman) with `vtc`. |
| [`audio.voice_features`](tasks/audio.voice_features.html) | Acoustic voice measures over the whole recording: pitch (f0), intensity, jitter, shimmer, harmonics-to-noise ratio, formants, spectral shape, cepstral peak prominence (CPP), and speech rate; with openSMILE, the 88 eGeMAPS measures, including voiced and unvoiced segment rates and lengths. |
| [`audio.vocal_affect`](tasks/audio.vocal_affect.html) | How the voice sounds, window by window: `valence` (0 very negative, 1 very positive), `arousal` (0 very calm, 1 very active), and `dominance` (0 very weak, 1 very strong), as the model learned them from raters' averages. |
| [`audio.word_consensus`](tasks/audio.word_consensus.html) | One transcript of the recording, with every word that any recognizer read. |
| [`audio.redact`](tasks/audio.redact.html) | The recording with the identifying words silenced or replaced by a tone. |
| [`audio.augment`](tasks/audio.augment.html) | The recording with one change, named by `transform`, at its rate and length. |
| [`audio.reverberate`](tasks/audio.reverberate.html) | Each channel convolved with the impulse response, longer by the response's length less one sample. |
| [`audio.mask_spans`](tasks/audio.mask_spans.html) | The recording with the stretches silenced or replaced by a tone. |
| [`audio.unwritten_speech`](tasks/audio.unwritten_speech.html) | Where someone speaks and no word is written near (`UNRECOGNIZED_SPEECH`). |
| [`audio.backchannels`](tasks/audio.backchannels.html) | Short stretches of one speaker's speech whose midpoint lies inside another speaker's turn. |
| [`audio.turn_taking`](tasks/audio.turn_taking.html) | For each of two speakers, who is projected to hold the floor 0 to 0.6 s and 0.6 to 2 s ahead (`p_now`, `p_future`), whether they are speaking (`vad`) and whether they give a backchannel now (`p_bc`). |
| [`audio.turn_taking_events`](tasks/audio.turn_taking_events.html) | Each change of speaker: the gap, and whether the projection foresaw who takes the floor. |
| [`audio.normalize_loudness`](tasks/audio.normalize_loudness.html) | The audio times one gain, in its rate, length, and clock. |

### Video

| Task | What it gives |
|---|---|
| [`video.standardize`](tasks/video.standardize.html) | A copy of the video in one standard format (H.264 and AAC in MP4) that every tool can seek in, with its original timing. |
| [`video.embeddings`](tasks/video.embeddings.html) | A vector that places one video clip in the model's space: clips with similar content and motion are close. |
| [`video.localize_events`](tasks/video.localize_events.html) | Experimental, not for event times: the events of a label set you give that a video-language model finds in a clip's frames and sound, one interval per answer. |
| [`video.sample_frames`](tasks/video.sample_frames.html) | The still frames chosen: one at each scene cut and one per interval between them, with the color-histogram distance to the frame compared before it. |
| [`video.frame_metrics`](tasks/video.frame_metrics.html) | Light, contrast, sharpness, color, dark area and letterbox or pillarbox bars of each frame. |
| [`video.describe_scene`](tasks/video.describe_scene.html) | The visible environment of one frame of a recorded call: number of tiles, cameras on and people visible, layout, and whether other people or distractions are seen. |
| [`video.tiles`](tasks/video.tiles.html) | Where each participant's tile is in a recorded video call, where its name label is, and which rule found it. |
| [`video.face_landmarks`](tasks/video.face_landmarks.html) | Head pose and position, iris offset, mouth opening, movement and 52 expression scores of each face in each tile, with the number of faces the model could find (`n_faces`). |
| [`video.gaze`](tasks/video.gaze.html) | An estimate of where each face looks against the line from the face to the camera, and the angle between the gaze and the camera (`gaze_off_camera`). |
| [`video.track`](tasks/video.track.html) | The rows given, with the number of each box's track in the column `track`. |
| [`video.kinematics`](tasks/video.kinematics.html) | For each row of `poses`: `track` first when `poses` has that column, the angle in degrees at the middle point of each joint, and the speed of each named point in pixels a second, raw and divided by the reference length at that row. |
| [`video.match_boxes`](tasks/video.match_boxes.html) | The rows given, with the track of the box that each belongs to (`track`), how much the two boxes overlap (`track_overlap`), and how much the next best ones do (`track_next_overlap`). |
| [`video.track_people`](tasks/video.track_people.html) | Each person found in each tile: a number that stays the same (`track`), a box around what is seen of the person, and how sure the model is, with the number of people found (`n_people`). |
| [`video.face_embeddings`](tasks/video.face_embeddings.html) | Each face found in each tile: its box, the detector's score, and the places of the eyes, the nose and the corners of the mouth, with the number of faces found (`n_faces`). |
| [`video.face_boxes`](tasks/video.face_boxes.html) | Each face found in each tile: its box and the detector's score, with the number of faces found (`n_faces`). |
| [`video.body_pose`](tasks/video.body_pose.html) | The rows given, with the place of each named point of the body and the model's score for it. |
| [`video.facial_affect`](tasks/video.facial_affect.html) | Emotions, valence, and arousal of each face in each tile, with the number of faces found (`n_faces`). |
| [`video.active_speaker`](tasks/video.active_speaker.html) | The rows given, with `speaking_score` for each: how much the face looks and sounds like the one speaking, as a logit. |

### Text

| Task | What it gives |
|---|---|
| [`text.pii_spans`](tasks/text.pii_spans.html) | The stretches of a text that identify a person (names, places, dates, contact details, ID numbers, organizations, rare conditions), each with its category and a score. |
| [`text.turns`](tasks/text.turns.html) | The transcript divided into one segment per turn or backchannel, in start order. |
| [`text.dialogue_acts`](tasks/text.dialogue_acts.html) | What each utterance does: asks, states, directs, agrees, thanks and so on, with a confidence. |
| [`text.disfluencies`](tasks/text.disfluencies.html) | Each filled pause, repetition, cut-off word and prolongation, with the silence around filled pauses. |
| [`text.turn_markers`](tasks/text.turn_markers.html) | Per turn: discourse markers, hedges, pronouns, politeness strategies and the share of content words taken up from the other speaker. |
| [`text.classify`](tasks/text.classify.html) | A probability for each of the model's labels (sentiment or emotion) over the text, summing to one. |
| [`text.embeddings`](tasks/text.embeddings.html) | A vector that places one text in the model's space: texts with similar meaning are close. |
| [`text.decide`](tasks/text.decide.html) | How probable each option is as the answer to its question. |
| [`text.judge_masking`](tasks/text.judge_masking.html) | Each place where a name, place, organization, date, contact detail, or number of somebody is still in the text, with its kind. |
| [`text.pii_patterns`](tasks/text.pii_patterns.html) | The stretches of a text that have the form of a contact detail, an identifying number, a numeric date or an age over 89, each with its category and a score. |
| [`text.syntax`](tasks/text.syntax.html) | One row for the text: `words` and `sentences`, `mean_words_per_sentence`, a count of the tokens of each universal part of speech (`pos_*`, punctuation and symbols included), `clauses` and `clauses_per_sentence`, and `mattr`, the moving-average type-token ratio over `mattr_window` words, with `mattr_too_short`. |
| [`text.valence`](tasks/text.valence.html) | The positive score less the negative score of each scored span of a text. |

### Multimodal

| Task | What it gives |
|---|---|
| [`multimodal.demux`](tasks/multimodal.demux.html) | The soundtrack of a video. |

### Signal

| Task | What it gives |
|---|---|
| [`signal.resample`](tasks/signal.resample.html) | The series at a new sampling rate. |
| [`signal.pad`](tasks/signal.pad.html) | The series with zeros added at one end, so that it lasts `length_s`. |
| [`signal.concatenate`](tasks/signal.concatenate.html) | The series one after another, on a new timeline from zero. |
| [`signal.stack`](tasks/signal.stack.html) | One series with every channel of every input. |
| [`signal.mix`](tasks/signal.mix.html) | The sum in one channel, on the timeline of the first input. |
| [`signal.channels`](tasks/signal.channels.html) | One channel mixed from several (mean or vector magnitude), or re-referenced channels. |
| [`signal.mask_by_label`](tasks/signal.mask_by_label.html) | One channel per label: the signal inside that label's spans, silence outside. |
| [`signal.filter`](tasks/signal.filter.html) | The series filtered (low-pass, high-pass, band-pass, notch or detrend) without shifting it in time. |
| [`signal.group_embeddings`](tasks/signal.group_embeddings.html) | The group of each embedding, such as one per person: `label` where it is clearly in one, else a `status` of `unsure` or `left_out` with its `reason`. |
| [`signal.reduce`](tasks/signal.reduce.html) | Each embedding in fewer dimensions, by principal components, in the order given: `source` is the place of its value in the list, from 0, and `row` its row in that value, always 0 for an `Embedding`. |
| [`signal.rescale`](tasks/signal.rescale.html) | The series converted to other units of the same kind. |
| [`signal.crop`](tasks/signal.crop.html) | One piece of the recording or video per interval, each on its own timeline from zero. |
| [`signal.place`](tasks/signal.place.html) | Results computed on clips, joined back on the original recording's timeline. |
| [`signal.merge_windows`](tasks/signal.merge_windows.html) | Intervals or events found in overlapping windows, joined into one result on the whole recording's timeline. |
| [`signal.envelope`](tasks/signal.envelope.html) | How loud the signal is over time (Hilbert or RMS envelope), optionally in dB relative to full scale. |
| [`signal.windows`](tasks/signal.windows.html) | Fixed-length windows across a recording or video. |
| [`signal.segment`](tasks/signal.segment.html) | Pieces of at most `max_s`, covering the series in order. |
| [`signal.spectrum`](tasks/signal.spectrum.html) | Spectral measures per window: band power, roll-off, dominant frequency, spectral entropy. |
| [`signal.spectrogram`](tasks/signal.spectrogram.html) | Power per frame: bins (`linear`), mel bands (`mel`) or MFCC coefficients (`mfcc`). |
| [`signal.mel_filter_bank`](tasks/signal.mel_filter_bank.html) | The bins weighted into HTK mel bands, one column per band. |
| [`signal.above_background`](tasks/signal.above_background.html) | How far each sample of a track, such as a level, is above the background around it: the percentile you name of the track within the window you name. |
| [`signal.activity`](tasks/signal.activity.html) | Where a level track (such as an envelope in dB) is above a threshold, with hysteresis, with its highest value in each span (`peak`) and the seconds the span takes to it (`rise_s`). |
| [`signal.background_level`](tasks/signal.background_level.html) | The quietest stretch of each channel of a level track: where it is, its mean level, and how long it is (0 when no stretch could be measured). |
| [`signal.track_movement`](tasks/signal.track_movement.html) | How a track, such as a pitch or a level, moves within each span: the largest `rise` from a value to a later one, the largest `fall`, the `largest_step` from one reading to the next, and the `median`, `lowest`, and `highest` value. |
| [`signal.select_rows`](tasks/signal.select_rows.html) | The rows that fulfill the rule, whole and in their order, with all their columns. |
| [`signal.select_embeddings`](tasks/signal.select_embeddings.html) | The rows that fulfill the rule, whole and in their order, with all their columns. |
| [`signal.not_requested`](tasks/signal.not_requested.html) | Nothing: the value is absent, with the cause `not-requested`. |
| [`signal.spans`](tasks/signal.spans.html) | Intervals combined (union, intersection, subtraction), gaps merged or short ones dropped. |
| [`signal.qc`](tasks/signal.qc.html) | Runs where the signal is held at its extreme (clipping). |
| [`signal.summarize`](tasks/signal.summarize.html) | Statistics (mean, median, min, max, standard deviation, ...) of each measure, over all rows, per label, such as per speaker, or per value of a column, such as per person's track. |
| [`signal.changes`](tasks/signal.changes.html) | Where a value column differs from the row before, labeled by the column, with the values `before` and `after`. |
| [`signal.synchronize`](tasks/signal.synchronize.html) | The offset and drift between two recordings of the same event, with its uncertainty. |
| [`signal.synchrony`](tasks/signal.synchrony.html) | The Pearson correlation of `first` with `second` at each lag, over the whole series or in windows, with the mean `\|r\|` of circular shifts of `second` and the share of them that reach `\|r\|`. |
| [`signal.impute`](tasks/signal.impute.html) | The series with short gaps filled. |
| [`signal.regularize`](tasks/signal.regularize.html) | An irregularly timed recording interpolated onto a regular grid. |
| [`signal.detect_peaks`](tasks/signal.detect_peaks.html) | The peaks of a signal, such as heartbeats in ECG or steps in accelerometry. |
| [`signal.event_rhythm`](tasks/signal.event_rhythm.html) | The interval between the starts of two events in time order. |
| [`signal.loudness`](tasks/signal.loudness.html) | The integrated loudness of the whole recording, K-weighted and gated as in ITU-R BS.1770-4. |

### Labels

| Task | What it gives |
|---|---|
| [`labels.membership`](tasks/labels.membership.html) | The top labels of each window or span, from a classifier's scores. |
| [`labels.floor_transfers`](tasks/labels.floor_transfers.html) | The gap or overlap at every change of speaker between consecutive turns. |
| [`labels.overlaps`](tasks/labels.overlaps.html) | Where two speakers' spans overlap, whether the overlap is competitive and who keeps speaking. |
| [`labels.entrainment`](tasks/labels.entrainment.html) | Whether a speaker's measurements, such as mean pitch per turn, move toward and with those of the turn they answer: proximity, convergence and synchrony, each with a surrogate mean and a p-value. |
| [`labels.check_rules`](tasks/labels.check_rules.html) | True when any rule fires, False when none does. |

### Metrics

| Task | What it gives |
|---|---|
| [`metrics.wer`](tasks/metrics.wer.html) | Word error rate: substituted, deleted and inserted words over the reference's words. |
| [`metrics.mer`](tasks/metrics.mer.html) | Match error rate: substituted, deleted and inserted words over the reference's and the inserted words. |
| [`metrics.wil`](tasks/metrics.wil.html) | Word information lost: 1 minus the word information preserved (`metrics.wip`). |
| [`metrics.wip`](tasks/metrics.wip.html) | Word information preserved: the share of the reference's words that are correct, times that of the hypothesis's words. |
| [`metrics.cer`](tasks/metrics.cer.html) | Character error rate: substituted, deleted and inserted characters over the characters of the reference. |
| [`metrics.der`](tasks/metrics.der.html) | Diarization error rate: missed speech, false alarm and speaker confusion over the reference's speech time. |
| [`metrics.eer`](tasks/metrics.eer.html) | Equal error rate of same-speaker and different-speaker trials scored by cosine. |
| [`metrics.span_f1`](tasks/metrics.span_f1.html) | Exact-match F1, precision or recall of found text spans against reference spans, over all labels or one. |
| [`metrics.interval_detection`](tasks/metrics.interval_detection.html) | Detection of intervals against reference intervals by temporal overlap. |
| [`metrics.event_detection`](tasks/metrics.event_detection.html) | Detection of point events against reference events within a time tolerance. |
| [`metrics.box_detection`](tasks/metrics.box_detection.html) | The boxes found, missed, and given falsely in the labeled frames, at one overlap. |
| [`metrics.pose_similarity`](tasks/metrics.pose_similarity.html) | How alike the poses are to the labeled ones, or the share of people without one. |
| [`metrics.tracking`](tasks/metrics.tracking.html) | How well each track keeps to one person, and each person to one track. |
| [`metrics.resample_error`](tasks/metrics.resample_error.html) | Relative RMS error of a resampled series against its reference. |
| [`metrics.cca`](tasks/metrics.cca.html) | The mean of the squared canonical correlations of the two sets, over the smaller of the two ranks after centering (the number of canonical correlations): the share of the linear structure one set shares with the other. |
| [`metrics.cka`](tasks/metrics.cka.html) | Centered kernel alignment of the two sets: how alike their rows sit against each other, by a linear dot product or an RBF kernel whose squared width is `rbf_width` squared times the median squared distance between rows. |
| [`metrics.asr_agreement`](tasks/metrics.asr_agreement.html) | The word count of each transcript, the primary scored against the secondary (`inter_system_wer`), the word edits over the longer count (`inter_system_disagreement`) and the primary's word confidences, over the whole recording. |
| [`metrics.expected_words`](tasks/metrics.expected_words.html) | What was said of each expected word (`status`): it was said `as_expected`, `replaced` by another word, or `left_out`. |

## By API name

| Task | Function | Class | Backends |
|---|---|---|---|
| [`audio.align`](tasks/audio.align.html) | `senselab.audio.align` | `senselab.audio.Align` | qwen-aligner, mms, pasketti-phonetic |
| [`audio.augment`](tasks/audio.augment.html) | `senselab.audio.augment` | `senselab.audio.Augment` | numpy |
| [`audio.backchannels`](tasks/audio.backchannels.html) | `senselab.audio.backchannels` | `senselab.audio.Backchannels` | numpy |
| [`audio.classify`](tasks/audio.classify.html) | `senselab.audio.classify` | `senselab.audio.Classify` | transformers, yamnet |
| [`audio.diarize`](tasks/audio.diarize.html) | `senselab.audio.diarize` | `senselab.audio.Diarize` | pyannote, sortformer |
| [`audio.embedding_centre`](tasks/audio.embedding_centre.html) | `senselab.audio.embedding_centre` | `senselab.audio.EmbeddingCentre` | numpy |
| [`audio.embedding_mean`](tasks/audio.embedding_mean.html) | `senselab.audio.embedding_mean` | `senselab.audio.EmbeddingMean` | numpy |
| [`audio.embeddings`](tasks/audio.embeddings.html) | `senselab.audio.embeddings` | `senselab.audio.Embeddings` | speechbrain, transformers |
| [`audio.enhance`](tasks/audio.enhance.html) | `senselab.audio.enhance` | `senselab.audio.Enhance` | sepformer, clearvoice |
| [`audio.mask_spans`](tasks/audio.mask_spans.html) | `senselab.audio.mask_spans` | `senselab.audio.MaskSpans` | numpy |
| [`audio.normalize_loudness`](tasks/audio.normalize_loudness.html) | `senselab.audio.normalize_loudness` | `senselab.audio.NormalizeLoudness` | numpy |
| [`audio.redact`](tasks/audio.redact.html) | `senselab.audio.redact` | `senselab.audio.Redact` | numpy |
| [`audio.reverberate`](tasks/audio.reverberate.html) | `senselab.audio.reverberate` | `senselab.audio.Reverberate` | numpy |
| [`audio.scene_quality`](tasks/audio.scene_quality.html) | `senselab.audio.scene_quality` | `senselab.audio.SceneQuality` | brouhaha |
| [`audio.separate`](tasks/audio.separate.html) | `senselab.audio.separate` | `senselab.audio.Separate` | clearvoice |
| [`audio.speaker_enrollment`](tasks/audio.speaker_enrollment.html) | `senselab.audio.speaker_enrollment` | `senselab.audio.SpeakerEnrollment` | numpy |
| [`audio.speaker_roles`](tasks/audio.speaker_roles.html) | `senselab.audio.speaker_roles` | `senselab.audio.SpeakerRoles` | whisper-child-adult, vtc |
| [`audio.speaker_similarity`](tasks/audio.speaker_similarity.html) | `senselab.audio.speaker_similarity` | `senselab.audio.SpeakerSimilarity` | numpy |
| [`audio.speech_probability`](tasks/audio.speech_probability.html) | `senselab.audio.speech_probability` | `senselab.audio.SpeechProbability` | silero |
| [`audio.speech_to_text`](tasks/audio.speech_to_text.html) | `senselab.audio.speech_to_text` | `senselab.audio.SpeechToText` | transformers, crisperwhisper, qwen-asr, canary-qwen |
| [`audio.turn_taking`](tasks/audio.turn_taking.html) | `senselab.audio.turn_taking` | `senselab.audio.TurnTaking` | maai |
| [`audio.turn_taking_events`](tasks/audio.turn_taking_events.html) | `senselab.audio.turn_taking_events` | `senselab.audio.TurnTakingEvents` | numpy |
| [`audio.unwritten_speech`](tasks/audio.unwritten_speech.html) | `senselab.audio.unwritten_speech` | `senselab.audio.UnwrittenSpeech` | numpy |
| [`audio.vocal_affect`](tasks/audio.vocal_affect.html) | `senselab.audio.vocal_affect` | `senselab.audio.VocalAffect` | transformers |
| [`audio.voice_features`](tasks/audio.voice_features.html) | `senselab.audio.voice_features` | `senselab.audio.VoiceFeatures` | praat, opensmile |
| [`audio.word_consensus`](tasks/audio.word_consensus.html) | `senselab.audio.word_consensus` | `senselab.audio.WordConsensus` | numpy |
| [`labels.check_rules`](tasks/labels.check_rules.html) | `senselab.labels.check_rules` | `senselab.labels.CheckRules` | numpy |
| [`labels.entrainment`](tasks/labels.entrainment.html) | `senselab.labels.entrainment` | `senselab.labels.Entrainment` | numpy |
| [`labels.floor_transfers`](tasks/labels.floor_transfers.html) | `senselab.labels.floor_transfers` | `senselab.labels.FloorTransfers` | numpy |
| [`labels.membership`](tasks/labels.membership.html) | `senselab.labels.membership` | `senselab.labels.Membership` | numpy |
| [`labels.overlaps`](tasks/labels.overlaps.html) | `senselab.labels.overlaps` | `senselab.labels.Overlaps` | numpy |
| [`metrics.asr_agreement`](tasks/metrics.asr_agreement.html) | `senselab.metrics.asr_agreement` | `senselab.metrics.AsrAgreement` | numpy-asr-agreement |
| [`metrics.box_detection`](tasks/metrics.box_detection.html) | `senselab.metrics.box_detection` | `senselab.metrics.BoxDetection` | numpy-box-detection |
| [`metrics.cca`](tasks/metrics.cca.html) | `senselab.metrics.cca` | `senselab.metrics.Cca` | numpy-cca |
| [`metrics.cer`](tasks/metrics.cer.html) | `senselab.metrics.cer` | `senselab.metrics.Cer` | numpy-cer |
| [`metrics.cka`](tasks/metrics.cka.html) | `senselab.metrics.cka` | `senselab.metrics.Cka` | numpy-cka |
| [`metrics.der`](tasks/metrics.der.html) | `senselab.metrics.der` | `senselab.metrics.Der` | numpy-der |
| [`metrics.eer`](tasks/metrics.eer.html) | `senselab.metrics.eer` | `senselab.metrics.Eer` | numpy-eer |
| [`metrics.event_detection`](tasks/metrics.event_detection.html) | `senselab.metrics.event_detection` | `senselab.metrics.EventDetection` | numpy-event-detection |
| [`metrics.expected_words`](tasks/metrics.expected_words.html) | `senselab.metrics.expected_words` | `senselab.metrics.ExpectedWords` | numpy |
| [`metrics.interval_detection`](tasks/metrics.interval_detection.html) | `senselab.metrics.interval_detection` | `senselab.metrics.IntervalDetection` | numpy-interval-detection |
| [`metrics.mer`](tasks/metrics.mer.html) | `senselab.metrics.mer` | `senselab.metrics.Mer` | numpy-mer |
| [`metrics.pose_similarity`](tasks/metrics.pose_similarity.html) | `senselab.metrics.pose_similarity` | `senselab.metrics.PoseSimilarity` | numpy-pose-similarity |
| [`metrics.resample_error`](tasks/metrics.resample_error.html) | `senselab.metrics.resample_error` | `senselab.metrics.ResampleError` | numpy-resample-error |
| [`metrics.span_f1`](tasks/metrics.span_f1.html) | `senselab.metrics.span_f1` | `senselab.metrics.SpanF1` | numpy-span-f1 |
| [`metrics.tracking`](tasks/metrics.tracking.html) | `senselab.metrics.tracking` | `senselab.metrics.Tracking` | numpy-tracking |
| [`metrics.wer`](tasks/metrics.wer.html) | `senselab.metrics.wer` | `senselab.metrics.Wer` | numpy-wer |
| [`metrics.wil`](tasks/metrics.wil.html) | `senselab.metrics.wil` | `senselab.metrics.Wil` | numpy-wil |
| [`metrics.wip`](tasks/metrics.wip.html) | `senselab.metrics.wip` | `senselab.metrics.Wip` | numpy-wip |
| [`multimodal.demux`](tasks/multimodal.demux.html) | `senselab.multimodal.demux` | `senselab.multimodal.Demux` | pyav |
| [`signal.above_background`](tasks/signal.above_background.html) | `senselab.signal.above_background` | `senselab.signal.AboveBackground` | numpy |
| [`signal.activity`](tasks/signal.activity.html) | `senselab.signal.activity` | `senselab.signal.Activity` | numpy |
| [`signal.background_level`](tasks/signal.background_level.html) | `senselab.signal.background_level` | `senselab.signal.BackgroundLevel` | numpy |
| [`signal.changes`](tasks/signal.changes.html) | `senselab.signal.changes` | `senselab.signal.Changes` | numpy |
| [`signal.channels`](tasks/signal.channels.html) | `senselab.signal.channels` | `senselab.signal.Channels` | numpy |
| [`signal.concatenate`](tasks/signal.concatenate.html) | `senselab.signal.concatenate` | `senselab.signal.Concatenate` | numpy |
| [`signal.crop`](tasks/signal.crop.html) | `senselab.signal.crop` | `senselab.signal.Crop` | numpy, pyav |
| [`signal.detect_peaks`](tasks/signal.detect_peaks.html) | `senselab.signal.detect_peaks` | `senselab.signal.DetectPeaks` | numpy |
| [`signal.envelope`](tasks/signal.envelope.html) | `senselab.signal.envelope` | `senselab.signal.Envelope` | numpy |
| [`signal.event_rhythm`](tasks/signal.event_rhythm.html) | `senselab.signal.event_rhythm` | `senselab.signal.EventRhythm` | numpy |
| [`signal.filter`](tasks/signal.filter.html) | `senselab.signal.filter` | `senselab.signal.Filter` | numpy |
| [`signal.group_embeddings`](tasks/signal.group_embeddings.html) | `senselab.signal.group_embeddings` | `senselab.signal.GroupEmbeddings` | numpy |
| [`signal.impute`](tasks/signal.impute.html) | `senselab.signal.impute` | `senselab.signal.Impute` | numpy |
| [`signal.loudness`](tasks/signal.loudness.html) | `senselab.signal.loudness` | `senselab.signal.Loudness` | numpy |
| [`signal.mask_by_label`](tasks/signal.mask_by_label.html) | `senselab.signal.mask_by_label` | `senselab.signal.MaskByLabel` | numpy |
| [`signal.mel_filter_bank`](tasks/signal.mel_filter_bank.html) | `senselab.signal.mel_filter_bank` | `senselab.signal.MelFilterBank` | numpy |
| [`signal.merge_windows`](tasks/signal.merge_windows.html) | `senselab.signal.merge_windows` | `senselab.signal.MergeWindows` | numpy |
| [`signal.mix`](tasks/signal.mix.html) | `senselab.signal.mix` | `senselab.signal.Mix` | numpy |
| [`signal.not_requested`](tasks/signal.not_requested.html) | `senselab.signal.not_requested` | `senselab.signal.NotRequested` | numpy |
| [`signal.pad`](tasks/signal.pad.html) | `senselab.signal.pad` | `senselab.signal.Pad` | numpy |
| [`signal.place`](tasks/signal.place.html) | `senselab.signal.place` | `senselab.signal.Place` | numpy |
| [`signal.qc`](tasks/signal.qc.html) | `senselab.signal.qc` | `senselab.signal.Qc` | numpy |
| [`signal.reduce`](tasks/signal.reduce.html) | `senselab.signal.reduce` | `senselab.signal.Reduce` | numpy |
| [`signal.regularize`](tasks/signal.regularize.html) | `senselab.signal.regularize` | `senselab.signal.Regularize` | numpy |
| [`signal.resample`](tasks/signal.resample.html) | `senselab.signal.resample` | `senselab.signal.Resample` | numpy-sinc |
| [`signal.rescale`](tasks/signal.rescale.html) | `senselab.signal.rescale` | `senselab.signal.Rescale` | numpy |
| [`signal.segment`](tasks/signal.segment.html) | `senselab.signal.segment` | `senselab.signal.Segment` | numpy |
| [`signal.select_embeddings`](tasks/signal.select_embeddings.html) | `senselab.signal.select_embeddings` | `senselab.signal.SelectEmbeddings` | numpy |
| [`signal.select_rows`](tasks/signal.select_rows.html) | `senselab.signal.select_rows` | `senselab.signal.SelectRows` | numpy |
| [`signal.spans`](tasks/signal.spans.html) | `senselab.signal.spans` | `senselab.signal.Spans` | numpy |
| [`signal.spectrogram`](tasks/signal.spectrogram.html) | `senselab.signal.spectrogram` | `senselab.signal.Spectrogram` | numpy |
| [`signal.spectrum`](tasks/signal.spectrum.html) | `senselab.signal.spectrum` | `senselab.signal.Spectrum` | numpy |
| [`signal.stack`](tasks/signal.stack.html) | `senselab.signal.stack` | `senselab.signal.Stack` | numpy |
| [`signal.summarize`](tasks/signal.summarize.html) | `senselab.signal.summarize` | `senselab.signal.Summarize` | numpy |
| [`signal.synchronize`](tasks/signal.synchronize.html) | `senselab.signal.synchronize` | `senselab.signal.Synchronize` | numpy |
| [`signal.synchrony`](tasks/signal.synchrony.html) | `senselab.signal.synchrony` | `senselab.signal.Synchrony` | numpy |
| [`signal.track_movement`](tasks/signal.track_movement.html) | `senselab.signal.track_movement` | `senselab.signal.TrackMovement` | numpy |
| [`signal.windows`](tasks/signal.windows.html) | `senselab.signal.windows` | `senselab.signal.Windows` | numpy, pyav |
| [`text.classify`](tasks/text.classify.html) | `senselab.text.classify` | `senselab.text.Classify` | transformers |
| [`text.decide`](tasks/text.decide.html) | `senselab.text.decide` | `senselab.text.Decide` | clef, clef-flash |
| [`text.dialogue_acts`](tasks/text.dialogue_acts.html) | `senselab.text.dialogue_acts` | `senselab.text.DialogueActs` | rules, vllm |
| [`text.disfluencies`](tasks/text.disfluencies.html) | `senselab.text.disfluencies` | `senselab.text.Disfluencies` | numpy |
| [`text.embeddings`](tasks/text.embeddings.html) | `senselab.text.embeddings` | `senselab.text.Embeddings` | transformers |
| [`text.judge_masking`](tasks/text.judge_masking.html) | `senselab.text.judge_masking` | `senselab.text.JudgeMasking` | vllm, glimmer, clef |
| [`text.pii_patterns`](tasks/text.pii_patterns.html) | `senselab.text.pii_patterns` | `senselab.text.PiiPatterns` | patterns |
| [`text.pii_spans`](tasks/text.pii_spans.html) | `senselab.text.pii_spans` | `senselab.text.PiiSpans` | vllm, transformers, clairic, clairic-flash, gliner |
| [`text.syntax`](tasks/text.syntax.html) | `senselab.text.syntax` | `senselab.text.Syntax` | spacy, stanza |
| [`text.turn_markers`](tasks/text.turn_markers.html) | `senselab.text.turn_markers` | `senselab.text.TurnMarkers` | numpy |
| [`text.turns`](tasks/text.turns.html) | `senselab.text.turns` | `senselab.text.Turns` | numpy |
| [`text.valence`](tasks/text.valence.html) | `senselab.text.valence` | `senselab.text.Valence` | numpy |
| [`video.active_speaker`](tasks/video.active_speaker.html) | `senselab.video.active_speaker` | `senselab.video.ActiveSpeaker` | lr-asd |
| [`video.body_pose`](tasks/video.body_pose.html) | `senselab.video.body_pose` | `senselab.video.BodyPose` | mediapipe, movenet, rtmw |
| [`video.describe_scene`](tasks/video.describe_scene.html) | `senselab.video.describe_scene` | `senselab.video.DescribeScene` | transformers, vllm |
| [`video.embeddings`](tasks/video.embeddings.html) | `senselab.video.embeddings` | `senselab.video.Embeddings` | transformers |
| [`video.face_boxes`](tasks/video.face_boxes.html) | `senselab.video.face_boxes` | `senselab.video.FaceBoxes` | metrika, mediapipe, retinaface, yunet |
| [`video.face_embeddings`](tasks/video.face_embeddings.html) | `senselab.video.face_embeddings` | `senselab.video.FaceEmbeddings` | sface |
| [`video.face_landmarks`](tasks/video.face_landmarks.html) | `senselab.video.face_landmarks` | `senselab.video.FaceLandmarks` | mediapipe |
| [`video.facial_affect`](tasks/video.facial_affect.html) | `senselab.video.facial_affect` | `senselab.video.FacialAffect` | emotieff, pyfeat |
| [`video.frame_metrics`](tasks/video.frame_metrics.html) | `senselab.video.frame_metrics` | `senselab.video.FrameMetrics` | pyav |
| [`video.gaze`](tasks/video.gaze.html) | `senselab.video.gaze` | `senselab.video.Gaze` | numpy |
| [`video.kinematics`](tasks/video.kinematics.html) | `senselab.video.kinematics` | `senselab.video.Kinematics` | numpy |
| [`video.localize_events`](tasks/video.localize_events.html) | `senselab.video.localize_events` | `senselab.video.LocalizeEvents` | vllm, glimmer |
| [`video.match_boxes`](tasks/video.match_boxes.html) | `senselab.video.match_boxes` | `senselab.video.MatchBoxes` | numpy |
| [`video.sample_frames`](tasks/video.sample_frames.html) | `senselab.video.sample_frames` | `senselab.video.SampleFrames` | pyav |
| [`video.standardize`](tasks/video.standardize.html) | `senselab.video.standardize` | `senselab.video.Standardize` | libx264, nvenc |
| [`video.tiles`](tasks/video.tiles.html) | `senselab.video.tiles` | `senselab.video.Tiles` | opencv |
| [`video.track`](tasks/video.track.html) | `senselab.video.track` | `senselab.video.Track` | numpy |
| [`video.track_people`](tasks/video.track_people.html) | `senselab.video.track_people` | `senselab.video.TrackPeople` | transformers |
