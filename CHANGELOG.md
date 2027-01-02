# Unreleased
- `text.embeddings` (2.x) gives a vector for each text, in the space of the model that produced it, with each model's own pooling and normalization unless you set them. Its default model, `google/embeddinggemma-2` (Apache-2.0), is not evaluated by senselab; `sentence-transformers/all-MiniLM-L6-v2` is refused until you accept it, because its card names training data with non-commercial terms, as are `Qwen/Qwen3-Embedding-0.6B` and `microsoft/harrier-oss-v1-270m`, for theirs; `ibm-granite/granite-embedding-small-english-r2` is the smallest open one. An `instruction` setting puts text before each input ([#887](https://github.com/sensein/senselab/issues/887)).
- `audio.speech_probability` (2.x) gives the probability of speech in each 32 ms of a recording, with Silero VAD on the CPU (MIT, no sign-up). It gives a track, not spans: `signal.activity` makes them at thresholds you state. Not evaluated by senselab ([#800](https://github.com/sensein/senselab/issues/800)).
- Each tool with models lists them by name (2.x): `sl.video.body_pose.models` prints a table with the default and its reason, the license, the sign-up, the GPU, and what each gives, and `model=sl.video.body_pose.models.RTMW` takes one at its commit. An editor completes the names. `sl.models("video.body_pose")` prints the same table, stays a list of records, and refuses a tool that does not exist. The page of a tool whose default loads a refused model no longer says that the model runs by default ([#1286](https://github.com/sensein/senselab/issues/1286)).
- `text.syntax` (2.x) measures the words, sentences, parts of speech, clauses and word variety of a text, or of each turn run separately, with spaCy's `en_core_web_sm` on the CPU (MIT, no sign-up), or with Stanza's English parser, on a CPU or an NVIDIA GPU, whose model is refused until you allow it, as parts of its training data are for non-commercial use only. The two give different counts, so stay with one in an analysis. The language is a setting, only `en` is supported, and its accuracy is not evaluated ([#896](https://github.com/sensein/senselab/issues/896)).
- `text.pii_patterns` (2.x, new) finds private details by their form, with no model, on any computer. It finds no names, places, organizations or health conditions, so it is not enough alone to make a text safe to share. `text.pii_spans` has one more backend, `gliner`, NVIDIA's GLiNER PII model in its own env, which finds no organizations or health conditions and runs once you accept its license, the NVIDIA Open Model License. The default is unchanged, and the accuracy of both is not evaluated ([#756](https://github.com/sensein/senselab/issues/756)).
- `audio.convert_voice` (2.x) gives the speech of one recording in the voice of one or more reference recordings of another speaker, at 16 kHz and the source's length, with kNN-VC on a CPU or an NVIDIA GPU. It makes speech in another person's voice, so ask that person first; words, timing, and emotion may change. Its license is MIT with one added condition, so it is refused until you accept it, and its accuracy is not evaluated ([#795](https://github.com/sensein/senselab/issues/795)).
- A pipeline step that is given a video runs on the backend that reads videos, with nothing to set (2.x). Before, `localize_events` and `sweep_events` failed on every video unless `stack_preferences` named `pyav` for `signal.windows` and `signal.crop`; a stated preference still wins.
- The page of `labels.membership` (2.x) shows how to take the top label of a text from `text.classify`, alone or as a step of a pipeline ([#837](https://github.com/sensein/senselab/issues/837)).
- `audio.enhance` (2.x) has a ClearVoice backend, FRCRN_SE_16K, and gives `residual`, the input minus the enhanced audio, when `with_residual` is true. `audio.separate` (2.x) gives the two voices of overlapping speech as two channels of one audio, with MossFormer2_SS_16K in the ClearVoice environment. FRCRN is now the default enhancer: its license is open, while SepFormer, the default before, is refused until you accept its terms; `model=sl.audio.enhance.models.SepFormer` still selects it ([#752](https://github.com/sensein/senselab/issues/752)).
- `audio.voice_features` with `praat` (2.x, version 8) also gives cepstral peak prominence and speech rate as summary features, the syllable nuclei counted as `Events` in `nuclei`, and glottal period marks as `Events` in `period_marks` when a track call asks for them. The other values do not change ([#751](https://github.com/sensein/senselab/issues/751)).
- `signal.regularize` (2.x, version 2) takes `group`, the name of a channel whose value divides the samples into runs: interpolation stays inside a run, so two values, such as two voices, never mix, and grid points between runs are in `gaps`. Without it, results are as before ([#751](https://github.com/sensein/senselab/issues/751)).
- The page of `signal.spans` (2.x) shows how to give each speaker of `audio.diarize` their seconds, their share of the speech and their turns, and the overlapped time by itself, from one union per speaker ([#755](https://github.com/sensein/senselab/issues/755)).
- `signal.event_rhythm` (2.x) gives the intervals between the starts of events, such as coughs or syllables: their count and rate over the time looked at, their median and IQR, and the share within a tolerance you state of the median ([#819](https://github.com/sensein/senselab/issues/819)).
- `video.active_speaker` (2.x) scores, for each face in tracked boxes, how much it looks and sounds like the one speaking, as a logit, from the video and its mono 16 kHz sound. The score is not a probability, and no threshold is applied ([#890](https://github.com/sensein/senselab/issues/890)).
- `video.facial_affect` (2.x) has a second model, EmotiEffLib's `enet_b0_8_va_mtl` (16 MB, runs on a CPU or an NVIDIA GPU): 8 emotions, valence, and arousal for each face, on the boxes of Metrika's face detector. It has no action units, head pose, or gaze. It is refused until you allow it, as it was trained on data with non-commercial terms. `pyfeat` stays the default and gives what it gave ([#1297](https://github.com/sensein/senselab/issues/1297)).
- A call of a pipeline written as a function (2.x) gives `language_notes` for every step that notes a language, named by step, and says each step's language in the log as a tool's call does; `result.language` still gives the output step's notes ([#1290](https://github.com/sensein/senselab/issues/1290)).
- `audio.vocal_affect` (2.x) scores the valence, arousal, and dominance heard in a voice, window by window, in the whole recording or in spans you give. It runs a WavLM model trained on natural English podcast speech, and runs no code of the model's repository. Not evaluated by senselab; do not read low values in disordered speech as feelings. Its model is refused until you allow it, because its training data allows non-commercial research only ([#1297](https://github.com/sensein/senselab/issues/1297), [#814](https://github.com/sensein/senselab/issues/814)).
- `audio.speech_to_text` (2.x) with `transformers` (version 14) gives a one-segment transcript `no_speech_prob` and `token_entropy` on its segment: the share of the no-speech token right after the start token, before the first word, and the mean token entropy in nats over the text tokens, without time or other control tokens. A recording has the same values alone and in a batch. `openai/whisper-large-v3-turbo` gave 0 for silence too, so with it `no_speech_prob` says nothing. Other backends, and transcripts with several segments, give neither ([#1109](https://github.com/sensein/senselab/issues/1109)).
- `senselab.plotting` (2.x) draws recordings, `Intervals`, `Events`, and transcripts one under the other on one time axis (`plot_aligned`), and plays sound in a notebook (`play`). It needs the extra `plot`: `pip install 'senselab[plot]'` ([#806](https://github.com/sensein/senselab/issues/806)).
- `video.kinematics` (2.x) gives the angle at each joint you name and the speed of each point you name, in pixels a second and divided by a body length you name, from the body points of `video.body_pose`, and the spectral arc length smoothness of each point in each span you give ([#899](https://github.com/sensein/senselab/issues/899)).
- `metrics.cca` and `metrics.cka` (2.x) compare two lists of embeddings of the same items, such as those of two models of `audio.embeddings`, by canonical correlation and by centered kernel alignment ([#895](https://github.com/sensein/senselab/issues/895)).
- `signal.spectrogram` (2.x) gives the power of each frame of a series in linear, mel or MFCC form, on the series' clock, and `signal.mel_filter_bank` applies the mel bank to a linear spectrogram it gave ([#802](https://github.com/sensein/senselab/issues/802), [#754](https://github.com/sensein/senselab/issues/754)).
- `signal.segment` (2.x) cuts a recording at pauses into pieces of at most `max_s`, as intervals for `signal.crop` ([#810](https://github.com/sensein/senselab/issues/810)).
- The page of `video.facial_affect` (2.x) says how far off its `gaze_pitch` and `gaze_yaw` are: 22.9 degrees in the median for 15 people with known gazes, more than the 14.8 of supposing that everyone looks at the camera ([#957](https://github.com/sensein/senselab/issues/957)).
- `video.face_landmarks` (2.x, version 6) gives the head's angles against the line from the face to the camera, fitted to the mesh in the picture for a camera that spans `long_side_fov_deg` degrees (67 unless set) along the longer side of a tile, so that a face turned to the camera reads 0 wherever it is. `video.gaze` (2.x, version 6) gives `gaze_pitch` and `gaze_yaw` against the same line, and `gaze_off_camera` in degrees. `eye_horizontal` and `eye_vertical` are along and across the eye, so a tilted head reads as an upright one; a head turned more than `max_head_turn_deg` (45 unless set) from the camera has no gaze; the blink scores stand beside the gaze. `toward_camera` and the params `sigma_deg`, `target_pitch_deg`, and `target_yaw_deg` are gone: a pipeline states its own limit. On 15 adults with known gazes the error was 6.8 degrees in the median, from 13.2 ([#957](https://github.com/sensein/senselab/issues/957)).
- `audio.augment` (2.x) changes a recording one way per call: noise of a stated color at a stated signal-to-noise ratio, gain, polarity, clipping at a stated share, or a time shift. Each random choice takes a `seed`, and the values applied are in the result. `audio.reverberate` convolves a recording with an impulse response you give ([#901](https://github.com/sensein/senselab/issues/901)).

#### Known Limits

- `video.localize_events` and the `localize_events` pipeline (2.x) are experimental, not for event times. With the default model, in 54 public landscape clips with 140 events, 54 events had no answer. The task put 49 starts (35 %) within a second and 24 of its 98 answers were made up; the pipeline, which joins answers up to 1 s apart, 43 starts (31 %) and 7 of 66 ([#883](https://github.com/sensein/senselab/issues/883))
- The `speech_pii` pipeline (2.x) does not remove every name. A word that the recognizer does not write is not searched: in three public meetings of four people that was 21 % of the words spoken. Silencing speech that was not written, with pyannote finding who speaks when, reached 40 % of these words, so 60 % of them, 12 % of all words spoken, stayed audible. The identifier can miss a person, leaves countries and states in on purpose, and is not asked for companies that are nobody's employer. Of 12 mentions of people in the room, each recorded in two ways, all were silenced, 2 of them in one recording only in part; nobody outside the room was named, so that was not measured. Listen to a result before it is shared ([#1182](https://github.com/sensein/senselab/issues/1182))
- `signal.group_embeddings` (2.x) has no recommended `band` for any model, and was tested on made-up vectors only: nothing was measured on real voices or faces ([#972](https://github.com/sensein/senselab/pull/972))

#### 🚀 Enhancement

- The docs site of 2.x has a new layout: a page per question, a menu grouped by question, search, light and dark, and tables that a phone can show. A task page starts with what it answers, where it runs, its default model with the license, and what is refused by default. Every page says that 2.x is a draft with no release yet. Page addresses are unchanged.
- `senselab.evaluation.box_report` (2.x) scores a tool's boxes on a whole dataset, with the average precision at each overlap and their mean. What counts as found or false is the same as in `metrics.box_detection` ([#1239](https://github.com/sensein/senselab/issues/1239)).
- `sl.evaluation.compare` (2.x) takes several metrics by name and runs the tools once; the result is `Comparisons`, and its intervals are not adjusted for the number of metrics. Scores give the counts they are ratios of. With `failed="nothing_found"`, a recording a tool failed on by its own fault counts as nothing found; left out, as before, the table says how many each score leaves out. `metrics.span_f1` also gives precision or recall, over one label or all. A ratio with nothing to count now says so instead of 1 ([#912](https://github.com/sensein/senselab/issues/912)).
- `text.pii_spans` (2.x) has two more backends, `clairic` and `clairic-flash` (Apache-2.0, no sign-up, a GPU with about 71 or 28 GB of memory and a CUDA 13 toolkit); the default is unchanged. With every backend, text that a model lists under two categories is now one span over all of it, under the category with the higher score, and the item's note counts it (`two_categories`); before, the text failed with nothing marked. The `transformers` and `vllm` backends go to version 3 ([#1179](https://github.com/sensein/senselab/pull/1179)).
- More tools (2.x) have an input that may be left out. `sl.video.face_landmarks("interview.mp4")` and `sl.video.facial_affect` look at the whole frame when no `tiles` are given: right for one camera, wrong for a recorded call. `video.localize_events` runs without `audio`. `signal.background_level` takes `leave_out`, spans such as speech in which it does not look for the background, and `signal.activity` takes `floor`, a track whose floor serves for a part of a recording or for several channels. Results of earlier calls keep their keys ([#1142](https://github.com/sensein/senselab/issues/1142), [#950](https://github.com/sensein/senselab/issues/950)).
- A tool (2.x) can have an input that may be left out: `spans: Intervals | None` in its declaration, and the tool's code reads None. Leave it out of a call or a step, or give None. In a dataset, records without it are run without it, and the plan says for how many it is given. A result without it keeps its key when the input is added later. `metrics.asr_agreement` (version 3) is the first: with `spans` it measures each span, without them the whole recording, and its setting `resolution` is gone ([#1142](https://github.com/sensein/senselab/issues/1142)).
- A tool (2.x) can have an input that may be left out: `spans: Intervals | None` in its declaration, and the tool's code reads None. Leave it out of a call or a step, or give None. In a dataset, records without it are run without it, and the plan says for how many it is given. A result without it keeps its key when the input is added later. A pipeline says it of its own inputs (`T | None`, or `p.input(..., optional=True)` in the builder) and requires every other one. `metrics.asr_agreement` (version 3) is the first: with `spans` it measures each span, without them the whole recording, and its setting `resolution` is gone ([#1142](https://github.com/sensein/senselab/issues/1142)).
- `labels.membership` (2.x) also takes the scores of `text.classify`, and gives the top labels and their scores for a text or for each of its windows, as it does for `audio.classify` ([#837](https://github.com/sensein/senselab/issues/837)).
- `audio.diarize` (2.x) now defaults to `nvidia/diar_streaming_sortformer_4spk-v2`, which needs no sign-up and allows commercial use (CC-BY-4.0). It tells at most four speakers apart and takes no speaker count, so name `pyannote/speaker-diarization-community-1` for more than four speakers or when you know how many there are. It reads a long recording chunk by chunk, so it takes recordings on which version 1 runs out of memory ([#1294](https://github.com/sensein/senselab/issues/1294)).
- `video.body_pose` (2.x) says where the joints of each person in a video are, in the boxes you give it: 17 points of the body with `movenet`, the default, 33 with a guess of the depth with `mediapipe`, or 133 of body, feet, face, and hands with `rtmw`, which is refused until you allow it because of the terms of its training labels. Its page says how close each comes to the labels of public pictures ([#885](https://github.com/sensein/senselab/issues/885)).
- `text.decide` (2.x) answers closed questions about a text, or about several named texts: yes or no, one of the options you give, or a level. You get the probability of every option, the most probable one, and the mean level; the threshold is yours. It runs Cloudflare's Clef (27B) or Clef Flash (9B), refuses an input over the limit instead of cutting it, and writes no reason. The probabilities were not measured on transcripts ([#889](https://github.com/sensein/senselab/issues/889)).
- `text.judge_masking` (2.x) looks for what a masking left in a text: each place where a name, place, organization, date, contact detail, or number still stands, with its kind and the model's reason. Gemma 4 31B is the default, Muse Glimmer 1.5 an option, and Clef gives a probability per kind for each piece of the text. It changes nothing and calls no text safe; an answer that cannot be read fails the item ([#889](https://github.com/sensein/senselab/issues/889)).
- `video.body_pose` (2.x) says where the joints of each person in a video are, in the boxes you give it: 33 points of the body with `mediapipe`, or 133 of body, feet, face, and hands with `rtmw`, which is refused until you allow it because of the terms of its training labels. Its page says how close both come to the labels of public pictures ([#885](https://github.com/sensein/senselab/issues/885)).
- `signal.loudness` (2.x) measures the integrated loudness of a recording in LUFS after ITU-R BS.1770-4, and `audio.normalize_loudness` brings it to a target with one gain. By default the gain is lowered when the target would take a sample past full scale, and the report says so. A recording too short or silent to measure has no value and is left as it is ([#804](https://github.com/sensein/senselab/issues/804)).
- `audio.speaker_roles` (2.x) finds when a child and when an adult is heard, as spans with a score, where both can be heard at once. A label is a type of voice, never a person. The default model is whisper-child-adult, which 1.x has; VTC 2.1 tells the child who wears the recorder, other children, men, and women apart, and is refused until you accept its terms, which forbid commercial use ([#798](https://github.com/sensein/senselab/issues/798)).
- `video.match_boxes` (2.x) gives each measure of a face or a person the track of its box, by place and time, when the tool that measured and the one that found the followed boxes are not the same. Where two boxes fit alike it gives none, and the record says how often ([#885](https://github.com/sensein/senselab/issues/885)).
- `metrics.tracking` (2.x) scores a tracker against labeled people: IDF1, how often a track goes over to another person, how often a person gets a new track, and how many boxes get none. `sl.evaluation.compare` takes it ([#1239](https://github.com/sensein/senselab/issues/1239)).
- `metrics.pose_similarity` (2.x) scores the body points of a tool against labeled ones, person by person, by COCO's object keypoint similarity, and says how many people got no pose. `sl.evaluation.compare` takes it ([#1239](https://github.com/sensein/senselab/issues/1239)).
- `metrics.box_detection` (2.x) scores the boxes of a tool, such as faces or people, against labeled ones: how many it found, how many were wrong, and how many false boxes it gives a frame, at an overlap you name. `sl.evaluation.compare` takes it, so face finders are compared in a few lines. Frames a tool did not look at are left out by default, and a comparison prints how many of the labeled frames each tool looked at ([#1239](https://github.com/sensein/senselab/issues/1239)).
- Faults and notes of `text.pii_spans` (2.x) no longer quote the text or the model's answer, so that names do not reach logs or stored records: they say places, counts, and categories. So does the note of the words that the aligners and `qwen-asr` left without a time, which now counts them and names none; `audio.align` (`mms` version 7, `pasketti-phonetic` and `qwen-aligner` version 6) and `audio.speech_to_text` with `qwen-asr` (version 6) compute their stored results again once. Runs made before this change can still hold such text, failed ones in their stored faults and logs, others in their notes. To remove it, end the Python processes that ran them, then delete the folder you chose with `sl.use(store=...)` or, if you chose none, `2x/runs/`, `2x/pools/`, and the `2x/results-<number>/` folders in the cache root ([#1288](https://github.com/sensein/senselab/pull/1288)).
- `signal.reduce` (2.x) puts embeddings of one model in fewer dimensions by principal components, saying how much of the variance each component explains. Only PCA is here for now; t-SNE and UMAP are not yet ([#895](https://github.com/sensein/senselab/issues/895)).
- `signal.stack` (2.x) makes recordings the channels of one, such as one microphone for each speaker, and `signal.mix` adds them up in one channel, each times its gain, such as a voice and a noise. Recordings of other rates, lengths, or known starts are refused, and a sum above full scale is kept as it is ([#1237](https://github.com/sensein/senselab/issues/1237)).
- `signal.pad` (2.x) adds zeros at one end of a recording until it lasts `length_s` seconds and says in `added` where they are. `signal.concatenate` joins recordings one after another and says in `extents` which stretch came from which, so a time in the joined sound can be led back to its recording. Time that passed between two recordings is not kept ([#803](https://github.com/sensein/senselab/issues/803)).
- `signal.activity` (2.x, version 4) also says how long each span takes to its highest value, in the column `rise_s` ([#1123](https://github.com/sensein/senselab/issues/1123)).
- A run (2.x) says when it is printed for how many recordings each tool left out or changed part of a model's reply, `results.reply_notes` has the counts for each recording, also for results from the store, and the page of each tool says what they mean ([#967](https://github.com/sensein/senselab/issues/967)).
- `audio.speech_to_text` (2.x) with `transformers` (version 13) and `crisperwhisper` (version 7) counts the starts and ends the model did not report and that senselab filled in, in `results.reply_notes` as `filled_in_starts` and `filled_in_ends`. The times themselves do not change ([#1110](https://github.com/sensein/senselab/issues/1110)).
- `signal.select_rows` (2.x) keeps the rows of a result by label or by the value of a column, with a rule you write in the pipeline, and `signal.select_embeddings` keeps the embeddings of the same rows with them. `signal.summarize` (version 4) also groups by the value of a column with `over_column`, such as the number of each person's track ([#885](https://github.com/sensein/senselab/issues/885)).
- `signal.above_background` (2.x) says how far a track, such as a level, is above the background around it, where the noise changes on the way: the percentile you name in the window you name, read in the spans you give. Its example measures how far each sound stands out, and finds short knocks and clicks in quiet recordings without speech ([#1123](https://github.com/sensein/senselab/issues/1123)).
- The record of a result (2.x) says which processor computed it, by vendor and model, since processors can give slightly different values. Results of another processor are still reused, and records made before say nothing ([#1111](https://github.com/sensein/senselab/issues/1111)).
- `sl.write_audio` and `sl.write_audios` (2.x) write one sound, or all sounds of a run, to files. They are FLAC: sound of a 16-bit file reads back equal, and other sound is rounded to 24 bits, or to 16 with `bits=16`, with the most a sample moved in the report. Sound above full scale is refused unless you ask to scale it or to cut it off, as in 1.x. WAV is written only when you ask for it and FLAC cannot hold the sound, as with more than 8 channels ([#805](https://github.com/sensein/senselab/issues/805))
- The page of each tool with a default model (2.x) says why it is the default, that defaults are chosen because most people can use them and not for best performance, and which model was measured to be more accurate; `sl.describe` says the same ([#1284](https://github.com/sensein/senselab/issues/1284)).
- `signal.track_movement` (2.x) says how a track, such as a pitch or a level, moves within each span: the largest rise and fall in time order, the largest step, and the median, lowest, and highest value, in semitones for a pitch. Its example finds the holds and breaks of a sung or held note from the level ([#1123](https://github.com/sensein/senselab/issues/1123)).
- `signal.synchrony` (2.x) gives the correlation of two series on one clock at each lag, over the whole series or in windows, against circular shifts of the second series. A positive lag means the second series leads. It gives numbers, not a yes or no ([#897](https://github.com/sensein/senselab/issues/897)).
- `sl.evaluation.detection_report` (2.x) scores the detected events of a whole dataset against the true ones: mean average precision, matches by overlap and by time, which recordings each label is found in and how often, and which labels are confused. Beside each score is what the same detections at random places get, and what marking every recording whole gets ([#910](https://github.com/sensein/senselab/issues/910)).
- `sl.evaluation.compare_classifiers` (2.x) gives each metric of two classifiers on the same rows, their difference, its interval and its p-value, and `classification_report` has an interval for each metric. Whole people are drawn again, so an interval is for the chance in who was tested, not for training the model again. Tables with other items, people or true labels are refused, and fewer than 60 people, or 40 of a label, give no interval. The differences of `sl.evaluation.compare` have a p-value too ([#908](https://github.com/sensein/senselab/issues/908)).
- `sl.describe` and `help` (2.x) say what a task does, what each input and output holds, and where it fails, in the words of the task's page: `help(sl.video.localize_events)` tells that its times are rough. Every setting of a task and of its backends has a text and its default ([#948](https://github.com/sensein/senselab/issues/948)).
- `sl.evaluation.delong` (2.x) compares the AUROCs of two classifiers by DeLong's method and refuses tables with several rows of a person, for which `compare_classifiers` is. `sl.evaluation.holm` adjusts the p-values of one family; an undefined one counts as the largest ([#908](https://github.com/sensein/senselab/issues/908)).
- `signal.merge_windows` (2.x) gives each merged event a score when asked. With `score="agreement"` it is the number of windows that hold a piece of the event, divided by the number that cover its middle, at most 1, so `detection_report` has an average precision for detectors without scores, such as `video.localize_events`. It is no confidence of a model, and means little where windows do not overlap. A long event can score 1 although windows over it found nothing, so compare the scores of events no longer than a window. `max` and `mean` join the scores the pieces have, however long each piece is. The pipelines `localize_events` and `sweep_events` take `score: agreement` in their settings; it is off by default ([#1152](https://github.com/sensein/senselab/issues/1152)).
- `audio.redact` (2.x) can mask from the end of the word before to the start of the word after, in time and whoever speaks, with `expand_to_neighbors=True`; the first and last word are masked to the edges of the recording. Word times can miss the first and last sounds of a name, which then stay audible. With `mms` and `pad_s` 0.3, more than 5 ms stayed outside the mask for none of 9,467 words of read English and for 0.6 to 2.1 % in meetings, against 0.3 % and 14 to 15 % without it; when people talked at once it was 0.7 % at a headset and 9.2 % at a table microphone, against 15 and 21 %. It is no guarantee: where a word's time is wrong, a whole word can stay audible, as 82 of 2,252 did at that table microphone. It also masks the silence beside a word, however long. It is off by default in the tool ([#1086](https://github.com/sensein/senselab/issues/1086)).
- `contract_cases` (2.x) also gives a backend of your own that runs in senselab's environment the values that a real call gives it, and names the backend when it cannot read them. Before, such a backend could pass every case and fail on every recording ([#1079](https://github.com/sensein/senselab/issues/1079)).
- `sl.evaluation.check_robustness` (2.x) says of a tool that gave no output on any recording that it is not shown to run, names apart a tool whose every output was empty, and lists tools with errors first. The page "Runs on" of the documentation has the results of every tool, with the reasons for refusals. Three videos are new: 64 frames, sound at 8 kHz, and upright with 48 kHz stereo sound, as phones record. The others now have sound at 16 kHz, each with a tone of its own. Of two recordings with equal sound on different clocks, `check_robustness` and `compare` leave out the second and name both, where they stopped before; `check_robustness` calls it refused ([#914](https://github.com/sensein/senselab/issues/914)).
- `sl.fetch(plan)` (2.x) downloads the models and builds the environments a plan needs, and the command `senselab fetch` does so without the plan, for computers without internet access such as the nodes of many clusters. A second fetch does nothing. With `network: offline` in the profile, or `HF_HUB_OFFLINE=1`, planning warns and a run or call is refused at its start when something is missing, with the name of each and the command; until now it was accepted and failed when a worker started. A run declared offline also no longer waits minutes for the Hub with the tools that run in the environment of senselab itself, such as `transformers` for speech ([#875](https://github.com/sensein/senselab/issues/875)).
- `text.classify` and `audio.turn_taking` (2.x) take a `language`. `English` and `en-US` are `en`, and `zh-yue` is `yue`, there and in every setting for a language. Their packaged models are for English: another language, given or named by a transcript, is refused, and with none known the result says that English was assumed. `audio.speech_to_text` with `drivendata/pasketti-word` refuses other languages too. A model of your own is never refused; its result says that its languages are not known to senselab ([#876](https://github.com/sensein/senselab/issues/876)).
- The docs of 2.x have a page of comparisons: how the tools for a task did on the same public data, with the data, the models, their licenses, and what the comparison does not show. `scripts/record_comparison.py` saves a result of `sl.evaluation.compare` for it without recordings, people, or messages ([#1240](https://github.com/sensein/senselab/issues/1240)).
- `video.face_boxes` (2.x) finds every face in each tile of a video and gives its box, five points, and score, without a vector for each ([#866](https://github.com/sensein/senselab/issues/866)).
- `audio.speech_to_text` (2.x) says when a recognizer changed the model's text, and `crisperwhisper` changes less of it. A text of `crisperwhisper` that ends by itself keeps its repeats, as in "pa-ta-ka" said many times; before, 8 copies on end of a syllable were enough to cut them to one. It still cuts where the text would run into `max_new_tokens`, from 40 copies on (`copies_to_cut`); `cut_repeats=False` turns that off, and `decode_again=False` keeps the first text of slow speech. `qwen-asr` now keeps every repeat; before, 20 or more copies on end were cut to one, which its backend param `cut_repeats=True` still does. The run counts the repeats removed and the windows decoded again, with their times. Stored results of `crisperwhisper` and `qwen-asr` are computed again once ([#923](https://github.com/sensein/senselab/issues/923)).
- The `speech_pii` pipeline (2.x) also silences speech that the recognizer did not write: speech with no word near it, and speech of several people at once. It gives them as `gaps` and `overlaps`, with their seconds. In two meetings this reached 41 % of the unwritten words; the others stay audible. Sortformer 2 finds who speaks when, which needs no sign-up. `mask_unwritten` changes it, and with `none` no diarizer runs; `diarize_model` names another diarizer. Printed results say how many seconds were silenced, and a run warns of recordings in which nothing was. New tools: `audio.unwritten_speech` lists such speech, `audio.mask_spans` silences given stretches, and `signal.not_requested` says that a step was left out. A run that needs a model behind a sign-up, such as pyannote's diarizer, now stops before any work when the Hub does not let you have it, and says how to get it or do without ([#1256](https://github.com/sensein/senselab/issues/1256)).
- A wrong time of a segment is no longer silent (2.x). `audio.speech_to_text` with `transformers` warns when a segment is too short for its text, is out of order with the one beside it, or when more than 5 s as loud as speech are in no segment. The warning names the recordings, and `senselab.doubtful.doubtful_times` gives the places. `audio.redact` has `mask_doubtful_times`, which masks more in these places, and the `speech_pii` pipeline sets it: speech that no segment holds is silenced, as nobody searched it for names. `mask_doubtful_times: False` in its settings turns it off. Stored results of `audio.redact` are computed again once, as the new parameter is part of what identifies them ([#1182](https://github.com/sensein/senselab/issues/1182)).
- `video.face_boxes` (2.x) finds faces with MediaPipe's full-range face detector by default, which runs without a permission. YuNet, the default until now, is chosen by `model=`: it finds more small and distant faces, and asks for one. The page compares both by the size of the face ([#866](https://github.com/sensein/senselab/issues/866)).
- `video.track_people` (2.x) finds the people in a video and follows each one with SAM 3, on an NVIDIA GPU: a number, a box, and a score per person and frame, and a table of the tracks. It follows a video in pieces of `piece_s` seconds, so memory does not grow with the length, and says how many people it joined from piece to piece. The page compares it with known trackers and says how often a track went over to someone else. SAM 3's license sets conditions on use and Meta approves each sign-up on the Hugging Face Hub, so it is refused until you allow it ([#885](https://github.com/sensein/senselab/issues/885)).
- `video.face_boxes` (2.x) finds faces with Metrika's FaceDetector Medium by default (backend `metrika`, Apache 2.0, no permission), in place of MediaPipe's. Its rows have no points of the eyes, nose, or ears: give the line of `mediapipe`, `yunet`, or `retinaface` as `model=` to get points. The new backend `retinaface` (RetinaFace R50) finds more small and turned faces with fewer wrong boxes, and is refused until you allow it ([#866](https://github.com/sensein/senselab/issues/866)).
- `video.track` (2.x) gives each box that a tool found in a video the number of its track, so that one person's rows can be kept. Where two people could be exchanged it ends both tracks; a swap is still possible, and nothing shows it. `margin` trades the two: at its packaged 0.1, heads of children and adults who play were followed well on real videos, and tracks in crowds are less sure than with SORT ([#885](https://github.com/sensein/senselab/issues/885)).
- `video.face_embeddings` (2.x) finds the faces in each tile of a video and gives each a vector to compare, so that `signal.group_embeddings` can group the faces of one person. It was compared on 30 photographs of ten adults only: the vectors of one person are more alike in the median, but the two sets of cosines overlap. Nothing was measured on children, and no threshold is given. With `face="largest"`, a result's record counts the frames in which another face had a higher score than the one taken ([#1083](https://github.com/sensein/senselab/issues/1083)). Its two models are refused by default, as they point to training data with non-commercial terms: the error has the line that allows them
  ([#1058](https://github.com/sensein/senselab/pull/1058)).
- `video.embeddings`, `video.frame_metrics`, `video.sample_frames`, `video.face_boxes`, `video.face_embeddings`, `video.face_landmarks`, and `video.facial_affect` (2.x) say in the result's record how much of the video they covered, and at which instants of the rate no frame was there or one may be too late, as in a video with a gap in its frame times ([#873](https://github.com/sensein/senselab/issues/873)).
- `audio.voice_features` with `praat` (2.x) reports what jitter, shimmer, and the harmonics-to-noise ratio leave out, as four more columns: `jitter_periods_left_out`, `shimmer_periods_left_out`, `time_without_periods`, and `hnr_frames_left_out`. `signal.qc` has the measure `snr_frames_left_out` beside `snr_db`. The other values do not change ([#924](https://github.com/sensein/senselab/issues/924)).
- `signal.qc` (2.x, version 2) now also measures silence shares, headroom, spectral SNRs, crest factor, kurtosis and the other sample-only quality measures of 1.x, per window and channel ([#819](https://github.com/sensein/senselab/issues/819)).
- `audio.diarize` (2.x) lets you change what decides how many speakers it finds: `evidence_weight`, `speaker_penalty`, and `min_active_ratio` of `pyannote`, and `onset` and `offset` of `sortformer`. The defaults are the models' own, so results without them stay the same. The record counts the voices too short to help find the speakers, per window of 10 s and not per person, and says when Sortformer found four speakers, the most it can ([#922](https://github.com/sensein/senselab/issues/922))
- `video.localize_events` (2.x) has a second, experimental backend, `glimmer` (Muse Glimmer 1.5 30B), and the `sweep_events` pipeline asks it window by window. What it adds over guessing is fewer made-up answers, hardly more starts: on 24 short public videos with 59 events it found 32 to 39 starts within a second in four runs, with 12 to 19 of 64 to 70 answers made up; a guess every 4 s finds 35, with 64 of 122 made up, and the default backend 19, with 3 of 31. It hears no sound, and takes about 3.5 GPU minutes for a minute of video, against 6 seconds. The default backend and its results do not change ([#988](https://github.com/sensein/senselab/issues/988)).
- `video.localize_events` with backend `vllm` (2.x) says how many of the frames it was sent are so small that the model's software enlarges them, as it does with 320 x 240 ([#879](https://github.com/sensein/senselab/issues/879)).

- The result of a model that writes text (2.x) records when another run on a GPU may answer the same input differently, or when runs were measured to; the limits of its task name those backends, the kinds of GPU, and the settings. It is in the provenance and in no key ([#871](https://github.com/sensein/senselab/issues/871)).
- `results.table("turns")` (2.x) gives an output of all recordings as rows, and `to_csv` writes them. A pipeline written for one recording runs over each of a dataset ([#915](https://github.com/sensein/senselab/issues/915)).
- The `voice_activity` pipeline (2.x) takes recordings of any channels and rate: it averages the channels and resamples ([#1117](https://github.com/sensein/senselab/issues/1117)). A single tool still takes only what its model takes. It refuses another recording by itself, with the steps to put before it, and the others go on.
- The `speech_pii` pipeline (2.x) runs without settings. Its mask is wide on purpose: from the word before to the word after, and 0.3 s further on both sides, filled with silence. It costs other words: in meetings at a table microphone, with 2 % of the words masked, 19 % of the others were silenced, against 15 % without `expand_to_neighbors`. A run config that set only `pad_s` and `fill` now gets the wide mask too ([#1117](https://github.com/sensein/senselab/issues/1117)).
- The settings of a packaged pipeline (2.x) are given as `sl.RunConfig(settings={"pipelines": {"speech_pii": {"pad_s": 0.5}}})`, to `sl.use` or to the pipeline's `build`. A run whose pipeline was built before its settings were given is refused, and settings for a name no pipeline has are named in a warning ([#790](https://github.com/sensein/senselab/issues/790)).
- `multimodal.demux` (2.x) takes a clip and gives the sound of its part of the video, the same samples as before by way of the whole, and holds only that part in memory. PCM, FLAC and ALAC in MP4, MOV and M4A are read from there, and PCM in AVI; AAC, Opus and MP3, and all sound in MKV and WebM, are decoded from the start of the file ([#821](https://github.com/sensein/senselab/issues/821))
- `audio.speech_to_text` with `transformers` and `video.localize_events` with `glimmer` (2.x) compute their stored results again once, as the length of a recording is no longer part of their key ([#1120](https://github.com/sensein/senselab/pull/1120)).
- `sl.safe_summary` (2.x) tells what failed in a run or a call without a name, a text, a path, or a hash of the data, so it can be sent to someone who may not see the recordings: steps by number, records by a number drawn at random, the kind of each fault, and the place in the code. A new page says what never to send ([#911](https://github.com/sensein/senselab/issues/911)).
- `signal.channels` with `mean` (2.x) refuses channels that cancel each other; before, it gave silence
- senselab (2.x) warns once when a step goes to the CPU because the graphics card has too little memory for its model, with both numbers ([#872](https://github.com/sensein/senselab/issues/872)). Before, such a step ran very slowly without a word.
- `metrics.mer`, `metrics.wil`, `metrics.wip`, and `metrics.cer` (2.x) give the match error rate, the word information lost and preserved, and the character error rate of a transcript, beside `metrics.wer`. Their pages say where they differ from `jiwer`, which 1.x used.
- `sl.Dataset.files` (2.x) reads the sound files of a folder at all levels, of a pattern or of a list, one record each, and videos with `kind="video"`. It opens each file to see what it is. A message counts the files left out, `ignored` names them, and a run is refused when one of them may be a recording: a broken sound file, a linked folder, or sound in M4A, which `multimodal.demux` reads and `files` does not yet ([#1051](https://github.com/sensein/senselab/issues/1051)). `Dataset.layout` raises `NoRecordings` when it finds none, where it gave an empty dataset ([#811](https://github.com/sensein/senselab/issues/811)).
- `sl.Dataset.files(folder, demux=True)` (2.x) takes the sound out of M4A, AAC, WMA, AMR, and MKA files first, so that a folder with WAV and M4A is one dataset. The lineage of a result goes back to the M4A file, and says which sound track was read and by which decoder. `multimodal.demux` computes its stored results again once ([#1051](https://github.com/sensein/senselab/issues/1051)).
- **Draft:** a pipeline can be written as a Python function (2.x): `@sl.pipeline` above a function that calls the tools. It is called as a tool is, on a file or, with `.map`, on a dataset. A result says of each output which step made it (`origins`). The form may change after real pipelines are written with it ([#1139](https://github.com/sensein/senselab/pull/1139)).
- `lineage()` of a single call (2.x) goes back to the call that gave its input, when you hand that output on unchanged: `b = tool(a.outputs["audio"])` names `a`. For any other value it says that no earlier result is known. A single call also takes a path to an M4A or another sound file that needs `multimodal.demux` ([#945](https://github.com/sensein/senselab/issues/945)).
- `audio.embeddings` with its default model (2.x) says in the result's provenance when the audio was shorter than the 3 s pieces the model was trained on (`shorter_than_training`), as a vector of a short piece may tell speakers apart less well ([#932](https://github.com/sensein/senselab/issues/932)).
- `Audio` (2.x) is sound only: linear samples in units of full scale (`FS`). `signal.envelope` (version 4) gives a `RegularRecording`, a series on the clock of its input, so a level in dB can no longer go to a task for sound or be written to a sound file; the tasks for series take it as before. `signal.channels` (version 2) refuses the `vector_magnitude` of sound, which is an envelope, and names `signal.envelope`. The stored results of both tasks are computed again once ([#1108](https://github.com/sensein/senselab/issues/1108)).
- Sound that senselab (2.x) stores keeps 24 bits below its peak; source files are never changed. The sound of a 16-bit or 24-bit file stays as it is. Other sound moves by at most a 16-millionth of the next power of two above its peak, and the provenance of each step and `lineage()` say by how much. The default cache starts a new results folder; one you chose with `sl.use(store=...)` before is refused: choose another, or remove it. The next step reads the stored sound, so a run from the store gives the same results ([#1108](https://github.com/sensein/senselab/issues/1108)).
- The result store (2.x) holds sound as FLAC files. An hour of clean speech at 48 kHz took 13 % of the room of the array when it came from a 16-bit file, and about a third when it was computed; noisy sound shrinks less. Reading an hour takes about 2 s in place of 0.5 s, and the samples are the same ([#1108](https://github.com/sensein/senselab/issues/1108)).

#### 🐛 Bug Fix

- `Dataset.from_records`, `Dataset.from_mapping`, `Dataset.from_frame`, and `Dataset.from_hf` (2.x) refuse an empty source with `NoRecordings`, as `Dataset.files` and `Dataset.layout` do. A filter or a shard may still leave no record: the plan and the printed results then say so, and a step with `over=` runs over no groups, where the plan was refused ([#1070](https://github.com/sensein/senselab/issues/1070)).
- A tool (2.x) whose worker does not start now says why: the error names the tool and its environment and ends with the last lines the worker printed, in the run, its record, `compare`, and `check_robustness`. Before, it said only that the worker exited before its hello. Paths, access tokens, and passwords in stored error texts are labels ([#977](https://github.com/sensein/senselab/issues/977)).
- Two installs (2.x) that need the same package at once no longer fail after five minutes: the second waits up to an hour for the first, or as long as `UV_LOCK_TIMEOUT` says, and says so after 30 s. When it gives up, the error names the package and the lock ([#1032](https://github.com/sensein/senselab/issues/1032)).
- `results.outputs` and `results.table` (2.x) give the output of a step that ran once for all recordings too, under the key `"all records"`. Before, they raised a bare `KeyError`. A wrong name raises one that lists the outputs there are ([#975](https://github.com/sensein/senselab/issues/975)).
- `audio.voice_features` with `praat` (2.x, version 7) names the ratio of the highest to the lowest intensity `range_ratio_intensity`. It was `range_ratio_intensity_db`, but a ratio of two values in dB has no unit. The value is the same ([#846](https://github.com/sensein/senselab/issues/846)).
- `signal.activity` (2.x, version 3) takes the lowest level for digital silence in a track in `dB` too, as it did in `dBFS` only. Before, silence in such a track set the floor of `relative` ([#1123](https://github.com/sensein/senselab/issues/1123)).
- `signal.background_level`, `signal.activity`, `signal.above_background`, and `signal.track_movement` (2.x) read a measured track, and refuse the sound itself. Before, it gave a wrong number without an error. The message names `signal.envelope` ([#1205](https://github.com/sensein/senselab/issues/1205)).
- A loop over the results of a run (2.x) no longer keeps every sound in memory: a value over 64 MB is let go when the next one is read, smaller ones are kept up to 64 MB in all, and what was let go is read again when it is asked for ([#1172](https://github.com/sensein/senselab/issues/1172)).
- `import senselab` (2.x) on native Windows says that senselab runs on Linux and macOS and that WSL 2 is the way on Windows. Before, it failed with `No module named 'pwd'`, and the install page called Windows partly supported ([#760](https://github.com/sensein/senselab/issues/760))
- After an upgrade that identifies results in another way, senselab (2.x) with the default cache starts a new results folder by itself and says once where the old one is and that it can be removed. Before, every run stopped until that folder was deleted by hand. A folder you chose with `sl.use(store=...)` is still refused. The default folder is now `2x/results-<number>/` in the cache root, so results kept in `2x/results/` are computed again once.
- A long recording no longer needs several times its size in memory for a moment while senselab (2.x) computes its identity: for an hour at 48 kHz in stereo (1.4 GB) this took up to 8.3 GB, and now takes 4 MB. All identities stay as they were ([#1108](https://github.com/sensein/senselab/issues/1108)).
- `signal.spans` (2.x) combines the spans that several tools found in one recording in a pipeline, such as windows of the recording and the activity of its envelope. Before, it refused them as on more than one clock. Spans of two recordings are still refused, as are spans of a clip with those of its recording, and the message says what to do. A tool that needs its inputs on one clock now also refuses two recordings on one clock name with different start times ([#1149](https://github.com/sensein/senselab/issues/1149)).
- In a pipeline (2.x), a clip that is cut there from a recording of unknown start can be cropped at the activity of its own envelope, and `signal.spans` combines such times with others of the clip. Before, they were refused as of "two recordings or clips" ([#1165](https://github.com/sensein/senselab/issues/1165)).
- `signal.envelope` with `rms` (2.x, version 3) reads digital silence as silence after loud sound. Before, a rest of the loud sound could stay in its running sum: zeros read up to about -132 dBFS after five minutes of loud noise, and sound at -120 dBFS was read wrongly by about 0.06 dB. `signal.activity` (version 2) leaves out digital silence in float64 tracks too ([#1140](https://github.com/sensein/senselab/pull/1140))
- `signal.detect_peaks` (2.x, version 2) can be called directly and with `.map`. Give `prominence`, how far a peak must stand out, as a param; the other values of the profile are params too. A dataset profile no longer holds them ([#959](https://github.com/sensein/senselab/issues/959)).
- `results.lineage` of one record (2.x) reads what belongs to that record, not the provenance of the whole run: 0.1 s in a run of 10,000 recordings. It needs a run of this version; run an older one again ([#960](https://github.com/sensein/senselab/issues/960)).
- A store chosen with `sl.use(store=...)` (2.x) now holds everything a run writes about its data: results, copies of inputs and logs. Before, a single call ignored it, `plan.run()` and `plan.explain()` used the default cache, and every run left its inputs there. A plan made before a store is chosen keeps the cache, and warns when it is run. `resume` looks for a run in the chosen store. The folder of a run made with one before this change is in the cache: `resume` finds it only when no store is chosen, or plan it again over the same store, and finished jobs are reused. Several processes can start on one new store at once, and a process killed as it starts leaves the store usable. Workers' temporary files stay in `TMPDIR` ([#943](https://github.com/sensein/senselab/issues/943), [#836](https://github.com/sensein/senselab/issues/836)).
- `video.face_landmarks`, `video.facial_affect`, and `video.face_embeddings` (2.x) give every face they find, a row each. The param `face`, the column `face`, and the two counts that warned of a wrong choice are gone. `video.face_landmarks` no longer follows and smooths one face, unless its backend has `num_faces=1`. The page "From 1.x to 2.x" says how to take the largest face ([#1178](https://github.com/sensein/senselab/pull/1178)).
- The boxes and points of `video.face_landmarks`, `video.facial_affect`, and `video.face_embeddings` (2.x) are in pixels of the upright video, at the size of its first frame, as those of `video.tiles`. `eye_vertical`, `mouth_aspect`, and the gaze change slightly, as they now use the size of the tile in the video and not that of the smaller picture the model read. Rows given as `tiles` that have columns, but not `x`, `y`, `width`, and `height`, are refused; before, they were read as the whole frame ([#1176](https://github.com/sensein/senselab/pull/1176)).
- `video.face_embeddings` (2.x) no longer loses a face about 500 pixels high that only its smaller copy of the picture shows ([#1184](https://github.com/sensein/senselab/pull/1184)).
- `video.gaze` (2.x, version 3) refuses faces of more than one tile of a video call when a target is given: each tile is a camera of its own, and one direction was used for all. `signal.changes` (2.x, version 2) refuses rows that start together with different values; the number of faces in two tiles was given as changing in every frame ([#951](https://github.com/sensein/senselab/issues/951)).
- `audio.speech_to_text` (2.x) with `transformers` or `crisperwhisper` refuses a recording whose transcript lost text at `max_new_tokens`. Recordings that came back shortened before, without a sign, now fail: mostly Hindi and Telugu, and any where Whisper repeats a phrase up to the limit. `accept_cut_off` returns the transcript as it is, and the run records how many windows were cut off and where; `speech_pii` never accepts one. The default of `transformers` changes from 128 to 444, the most Whisper allows, so fewer are cut off; word timestamps then take up to twice the time and memory. Values that can never work, above 444 (`transformers`) and 439 (`crisperwhisper`), are refused before the run. So is a `chunk_length_s` above 30 (`transformers`): Whisper hears 30 s at once, and the rest of each window was missing without a sign ([#918](https://github.com/sensein/senselab/issues/918)).
- `audio.speech_to_text` (2.x) with `transformers` gives the segments of recordings over 30 s their right times and keeps repeated text. In every build before, a segment could start much too late or hold minutes of speech, with no sign of it, and where speech repeats, sentences could be missing. The audio library joined overlapping windows wrongly. The recording is now cut into pieces that do not overlap, each at the quietest place of its last 5 s (`cut_within_s`, in place of `chunk_length_s`). Transcripts are computed again; if you have masked names or measured times or word counts with an earlier build, do so again ([#1182](https://github.com/sensein/senselab/issues/1182)).
- `audio.speech_to_text` (2.x) with `transformers` (version 12) gives words their confidence at `timestamps: word`. Until now it was always missing. The confidence of the whole transcript also changes where a piece had several segments, as those counted more than once ([#1187](https://github.com/sensein/senselab/issues/1187)).
- `audio.speech_to_text` (2.x) with `transformers` no longer stops to compile for every new length of text on a GPU. Without timestamps, the first recordings of a run took up to 8 times as long, or 50 with PyTorch 2.11 ([#918](https://github.com/sensein/senselab/issues/918)).
- `audio.embeddings` (2.x) works with the `transformers` models, `facebook/wav2vec2-base` and `openai/whisper-large-v3`: it failed on every recording with `'Audio' object is not subscriptable`. The default model was not affected ([#1075](https://github.com/sensein/senselab/issues/1075)).
- A run warns once about input files that were cut (2.x): wav, mp4, mov, mkv and webm files that end before their header says they do. The step that reads a file notes it with its result, and `results.cut_inputs` lists them by record and input ([#1014](https://github.com/sensein/senselab/issues/1014)).
- `results.left_out` (2.x) names each file that could not be read, by its record and input, with the records that a group was computed without. Printed `results` say how many records have such a file ([#1040](https://github.com/sensein/senselab/issues/1040)).
- `signal.crop` of a clip (2.x) names the clip's own file as the source. Before, when clips of equal pictures from two recordings were each cut again, the second came from the store with the file of the first ([#1066](https://github.com/sensein/senselab/issues/1066))
- A pipeline (2.x) can hold pipelines to any depth, and gives the same results as its steps written in one graph. An item of a list can be read on two inputs of a step or in a list, a second step on each item can be gathered, also for a recording with no items, and a pipeline can read the output of a route ([#1141](https://github.com/sensein/senselab/issues/1141)).
- A list that a step of a pipeline takes (2.x) can hold the inputs of the pipeline beside the results of steps, in any order: `[audio, enhanced.out.audio]`, or `[p.map(audio), enhanced.out.audio]` in a pipeline that maps its input. Until now such a pipeline was refused, unless a step handed the input on unchanged ([#1141](https://github.com/sensein/senselab/issues/1141)).
- A transcript (2.x) holds its language: the one given to `audio.speech_to_text`, or the one the model detected, and later steps use it. Until now `audio.align` took every transcript without a `language` for English, so `speech_pii` could mask French or German speech in the wrong places. `crisperwhisper` detects the language; it used to assume English. A recording whose language could not be told, or that is in more than one, is `und`, and `audio.align` refuses it until `language=` is given. The backend param `min_language_probability` sets how sure the model must be. Results of `audio.speech_to_text` and `audio.align` are computed again; other stored results stay valid ([#919](https://github.com/sensein/senselab/issues/919)).
- `audio.align` with `mms` (2.x) scales a recording as the model asks, so word times hardly depend on how loud it is, except in very quiet recordings. At the recorded level, 0.4 to 0.8 % of the words of read English move by more than 20 ms, 28 % in meetings heard from a table microphone, and 25 to 34 % in Vietnamese, Arabic and Hindi. Against known times, meetings get better (181 to 136 ms on average from the table microphone) and read English stays the same. Norwegian and Urdu, which always failed, now work. Stored results of `mms` are computed again ([#917](https://github.com/sensein/senselab/issues/917)).
- `audio.align` with `mms` (2.x) keeps the pauses between words. Until now a word lasted until the next one started, in every language, so a pause of half a second or more measured 1 to 8 % of its length; it now measures 1.0 to 1.3 times its length. In Arabic, Spanish, Vietnamese, Ukrainian, Hindi and Russian, words after a pause could be placed before it, with nothing to show it: 1067 of 3293 words in pairs of sentences joined by a second of silence, now none. Measure again what you took from word times of `mms`, such as pauses and speaking rate, and check what you redacted by them. **Redaction needs more padding than before:** a word used to reach to the next one, and now ends 40 ms early at the median in read English, more than 210 ms in 1 % of words; before a pause of half a second or more it is 90 and 220 ms. Starts are 60 ms late, as before. The limits of `audio.redact` say which `pad_s` covers how much, and the safest way. In meetings, more words now end over 0.2 seconds from the reference (headset 5.4 to 17.7 %, table microphone 11.3 to 19.2 %), partly because the reference has no gap shorter than 0.4 seconds. Gaps are 0.18 seconds too long at the median, so more of them pass a limit such as `pause_s` of `text.turns` or `silent_pause_s` of `text.disfluencies`. Stored results of `mms` are computed again ([#1071](https://github.com/sensein/senselab/issues/1071)).
- Steps whose word lists or rules are for English (2.x) refuse a transcript in another language and say what to give: `text.turns`, `text.turn_markers`, `text.disfluencies`, `text.dialogue_acts`, `metrics.wer` and `metrics.asr_agreement`. When the language is not known they assume English, as do `audio.align`, `canary-qwen` and `audio.turn_taking`; the result records it, and a run warns once, with the number of results ([#876](https://github.com/sensein/senselab/issues/876)).
- A file that is no video (2.x), such as one cut before its index, now gives an `Absent` output of cause `unreadable` from each task that reads a video, not a failure: it is stored, and a group is computed without it. A read that failed, or a codec without a decoder, stays a failure of that recording alone, also for `video.standardize`, which stored some of these as absent. Only the stream that a task reads needs a decoder, so a second sound track or a track of other data, such as a camera's timecode, no longer stops the read ([#1005](https://github.com/sensein/senselab/issues/1005)).
- A run (2.x) is refused when two of its inputs hold the same samples, or the same video file, and were given different start times or clock names in Python. Until now both silently got the start and clock name of the last one. Run them separately, or leave the starts and names out. Inputs given as files have no start and are not affected, and stored results are right ([#1035](https://github.com/sensein/senselab/issues/1035)).
- A tool called again and again in one Python process, as in a notebook (2.x), no longer keeps every sound it was given: after 30 sounds of 50 MB, 1.5 GB stayed in memory until Python ended. Each sound now goes as soon as you drop it, also when a run fails or is stopped.
- A run (2.x) no longer fails at its start, rarely and on a busy computer, with `KeyError` and `cannot hash`. A run also starts sooner, and one with a pipeline inside a pipeline is much faster: over 20 small records, 1.3 s instead of 21.
- A run in a Slurm job with too little time left no longer starts one worker after another that can take no work (2.x). It ends with the time left, the time needed and the setting that asks for it, and can be resumed in a longer job; `plan` warns. A plan on a Slurm resource class whose `time_s` is too short for any work is refused ([#1012](https://github.com/sensein/senselab/issues/1012)).
- `audio.speech_to_text` (2.x) takes much less memory for word times: for one recording, 4.3 GiB instead of 15 on a CPU and 1.7 GiB instead of 4.4 on a GPU. This holds for the `transformers` backend and for `crisperwhisper` with its `transformers` engine. Text, words, times and confidences are the same, and stored results stay valid ([#1028](https://github.com/sensein/senselab/issues/1028)).
- A recording that fails (2.x) ends only its own steps. Before, one failure inside a step on each item of a list could leave every good recording without a result, and lists of different lengths stopped the run, when the list step read the recording and another step's output ([#1168](https://github.com/sensein/senselab/pull/1168)).
- A run no longer stops at a pipeline step that accepts a missing input (2.x), such as the sound of a silent video in the `localize_events` pipeline ([#1001](https://github.com/sensein/senselab/pull/1001)).
- A group's result (2.x) says which records it was computed without, because their list, such as the turns of a recording without speech, was absent. `Output.left_out` and the lineage name each one and its cause; when another run may take the record in, or a single element of it such as one clip, `results.failures` lists that too. A task that takes absent values itself, such as `signal.group_embeddings`, gets one at the place of that recording ([#1011](https://github.com/sensein/senselab/issues/1011)).
- `signal.merge_windows` (2.x) has a second output, `absent`: the windows without a result and why, which `merged` alone cannot tell from windows where nothing was found. The `localize_events` pipeline returns them as `failed`. A run with `merge_windows` that was not finished before this change cannot be resumed: plan it again over the same store, and the model is not asked again for stored answers ([#851](https://github.com/sensein/senselab/issues/851)).
- A run of `video.localize_events` through `senselab.run`, `senselab.resume` or `.map` (2.x) warns when an answer of the model could not be read, and `senselab.pipelines.localize_events.unread_windows` names the windows. Events and stored results are as before, and earlier runs can be read too ([#1020](https://github.com/sensein/senselab/issues/1020)).
- `video.facial_affect` with `pyfeat` (2.x) starts on a CPU under Rocky Linux 8 and other systems with an older libstdc++. Its environment no longer holds `torchcodec`, which it did not use; the values are the same. The keys of stored results do not change, but the environment does, so by default old `pyfeat` results are computed again; `reuse: tolerant` still serves them ([#1021](https://github.com/sensein/senselab/issues/1021)).
- `qwen-asr` and `qwen-aligner` (2.x) name the model of the `nagisa` package that splits Japanese text into words, which they always loaded: it is in a plan, its licenses and each result, and stored results of the two are computed again. A plan made before a backend named such a model cannot be run or resumed: plan it again over the same store ([#868](https://github.com/sensein/senselab/issues/868)).
- `video.tiles` (2.x) names OpenCV's trained face detector, which it always loaded: it is in a plan, its licenses and each result, and stored results of `video.tiles` are computed again. A plan made before cannot be run or resumed: plan it again over the same store ([#868](https://github.com/sensein/senselab/issues/868)).

- A stored result (2.x) stays in use when the identity policy gains a type, or changes the rule of a type, that the result does not use. Results stored before this change are computed again; `explain()` on the plan says how many, and a run names each step that has some ([#976](https://github.com/sensein/senselab/issues/976)).
- `json_form` (2.x) writes a stored result as JSON with the number type of its arrays, so the result keeps its key when it is given back as JSON. Two kinds of input get new keys, and their results are computed again: evaluation scores of `Trials` with 32-bit arrays, and a list given to a `list[json]` input that holds a mapping of exactly the keys `dtype`, `shape` and `values` ([#978](https://github.com/sensein/senselab/issues/978)).
- A list of labels (2.x) with a text that ends in a NUL, as in fixed-width fields, is refused; it was read without the NUL. Strip the NUL, or pass a numpy array, which is held without it ([#978](https://github.com/sensein/senselab/issues/978)).
- `text.pii_spans` (2.x) faults an item whose answer was cut off at the token limit, instead of accepting a complete-looking answer and missing the spans it had not reached. Stored results are computed again ([#864](https://github.com/sensein/senselab/issues/864)).
- `video.localize_events` with backend `vllm` (2.x) gives the right times for events in a clip whose first frame comes late: above one period of `fps`, sound and frames are both sent from the first frame on. Before, the sound started earlier and the times were off by the gap, which the result's provenance now holds ([#847](https://github.com/sensein/senselab/issues/847)).

#### 💥 Breaking Change

- `results.outputs(port)` and a loop over the results of a run (2.x) give each output as a single call gives it, such as a `Transcript`, an `Intervals`, or an `Audio`. Before, they gave its stored form, a mapping, which a script had to turn into the value with `from_wire_form`; leave that call out now. `results.outputs` reads a value when it is asked for, so a loop over it holds one long recording at a time. `results.json_forms(port)` gives the outputs as JSON, and `sl.write_audio` takes an `Audio` only ([#791](https://github.com/sensein/senselab/issues/791)).
- `signal.summarize` (2.x, version 3) gives NaN where nothing was measured, in a column of any unit. Before, `mean`, `median`, `min`, and `max` of a `dB` or `dBFS` column read -138.47 there, as of a very quiet recording, and `std` and `iqr` read 0. A second output, `counts`, always says how many readings of each column were measured. `labels.check_rules` (version 2) also takes a level at the floor in single precision for not measured, where a rule could read it as very quiet ([#1148](https://github.com/sensein/senselab/issues/1148)).
- `audio.enhance`, `audio.scene_quality`, `audio.turn_taking` and `video.facial_affect` (2.x) do not run with their default model until you allow it. A run now refuses a model or tool whose license is non-commercial, and a model whose terms are missing or unclear, also one of your own that senselab has no license record of. That is 12 of the packaged models, and openSMILE. The message names the license, where the terms are and the line that allows it, such as `sl.use(config=sl.RunConfig(licenses=sl.LicensePolicy(accept={"pyannote/brouhaha"})))`; `accept` also takes `"non-commercial"`, `"unknown"` and `"all"`. It is refused before anything is installed, fetched or started, and a stored result made with such a model is served only when the model is allowed. `sl.plan` no longer raises `LicenseRefused`: it warns, `explain()` lists what will be refused, and running the plan raises it. senselab still ships all of them ([#758](https://github.com/sensein/senselab/issues/758)).
- `extract_objective_quality_features_from_audios` (torchaudio SQUIM) now reads 10 s windows of each recording by default and reports the median STOI, PESQ and SI-SDR over the windows. New arguments: `window_s` (`None` for one pass), `min_window_s`, `start_s`, `end_s` and `floor_s`. Each result gains `windows`, `windows_n` and `span_s`. Every non-empty span is read by default; `floor_s` sets a cut-off below which the values are NaN. An empty span, or one outside the recording, raises `ValueError`. To get the previous whole-recording values, pass `window_s=None`, or `torchaudio_squim={"window_s": None}` to `extract_features_from_audios` ([#614](https://github.com/sensein/senselab/issues/614))

---

# 1.3.0 (Fri Dec 12 2025)

#### 🚀 Enhancement

- B2ai feature extraction enhancements [#412](https://github.com/sensein/senselab/pull/412) ([@wilke0818](https://github.com/wilke0818))

#### Authors: 1

- [@wilke0818](https://github.com/wilke0818)

---

# 1.2.0 (Wed Nov 26 2025)

#### 🚀 Enhancement

- 276 Feature Implement Quality Control Framework [#277](https://github.com/sensein/senselab/pull/277) ([@ibevers](https://github.com/ibevers) rfbrito@node1703.inband)
- CI and Feature Extraction Optimization, nemo_toolkit containerization, pyannote-audio bump, and more minor edits [#407](https://github.com/sensein/senselab/pull/407) ([@fabiocat93](https://github.com/fabiocat93))

#### 🐛 Bug Fix

- Merge Rahul's QC changes [#365](https://github.com/sensein/senselab/pull/365) (rfbrito@node1703.inband [@ibevers](https://github.com/ibevers) [@Rahul-Brito](https://github.com/Rahul-Brito))
- 298 Task Update Bioacoustic QC Taxonomy Tree with B2AI Activities [#348](https://github.com/sensein/senselab/pull/348) ([@ibevers](https://github.com/ibevers))
- 347 Task Add Snorkel Automated Review [#356](https://github.com/sensein/senselab/pull/356) ([@ibevers](https://github.com/ibevers))
- Update Quality Control Metrics based on Satra's Feedback [#357](https://github.com/sensein/senselab/pull/357) ([@satra](https://github.com/satra) [@ibevers](https://github.com/ibevers) [@fabiocat93](https://github.com/fabiocat93))
- 296 Task Recursive Bioacoustic QC Class Structure [#345](https://github.com/sensein/senselab/pull/345) ([@ibevers](https://github.com/ibevers))
- 326 Task Calculate Evaluations over Windows [#344](https://github.com/sensein/senselab/pull/344) ([@ibevers](https://github.com/ibevers))
- 297 Task Parallelize Bioacoustic QC [#322](https://github.com/sensein/senselab/pull/322) ([@ibevers](https://github.com/ibevers))
- 300 task add bioacoustic qc checks based on b2ai [#320](https://github.com/sensein/senselab/pull/320) ([@ibevers](https://github.com/ibevers))
- bioacoustic qc store filepath if provided with waveform [#336](https://github.com/sensein/senselab/pull/336) ([@ibevers](https://github.com/ibevers))
- 305 task update bioacoustic qc to run on b2ai dataset [#306](https://github.com/sensein/senselab/pull/306) ([@ibevers](https://github.com/ibevers))
- Add 20 AQMs to bioacoustic qc [#304](https://github.com/sensein/senselab/pull/304) ([@ibevers](https://github.com/ibevers))
- 269 task add storage of qc aqms and check results in a dataframe [#278](https://github.com/sensein/senselab/pull/278) ([@ibevers](https://github.com/ibevers))
- 253 task implement initial version of bioacoustic quality control [#256](https://github.com/sensein/senselab/pull/256) ([@ibevers](https://github.com/ibevers))

#### ⚠️ Pushed to `main`

- Merge branch 'main' into 276-feature-implement-bioacoustic-quality-control-framework ([@ibevers](https://github.com/ibevers))

#### Authors: 6

- [@ibevers](https://github.com/ibevers)
- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))
- Rahul Brito ([@Rahul-Brito](https://github.com/Rahul-Brito))
- rfbrito (rfbrito@node1702.inband)
- rfbrito (rfbrito@node1703.inband)
- Satrajit Ghosh ([@satra](https://github.com/satra))

---

# 1.1.0 (Fri Nov 07 2025)

#### 🚀 Enhancement

- remove pydra dependency [#405](https://github.com/sensein/senselab/pull/405) ([@fabiocat93](https://github.com/fabiocat93) [@wilke0818](https://github.com/wilke0818))

#### ⚠️ Pushed to `main`

- Update CHANGELOG.md ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 2

- [@wilke0818](https://github.com/wilke0818)
- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 1.0.1 (Fri Oct 31 2025)

- Apparently, 1.0.0 was already taken and pypi refused to publish it and for this reason I forced it to 1.0.1

#### 💥 Breaking Change

- Bump aws-actions/configure-aws-credentials from 4 to 5 [#386](https://github.com/sensein/senselab/pull/386) ([@dependabot[bot]](https://github.com/dependabot[bot]))
- Bump actions/download-artifact from 4 to 5 [#385](https://github.com/sensein/senselab/pull/385) ([@dependabot[bot]](https://github.com/dependabot[bot]) [@fabiocat93](https://github.com/fabiocat93))
- Bump actions/setup-python from 5 to 6 [#384](https://github.com/sensein/senselab/pull/384) ([@dependabot[bot]](https://github.com/dependabot[bot]))
- Bump actions/checkout from 4 to 5 [#383](https://github.com/sensein/senselab/pull/383) ([@dependabot[bot]](https://github.com/dependabot[bot]) [@fabiocat93](https://github.com/fabiocat93))
- Bump actions/first-interaction from 2 to 3 [#387](https://github.com/sensein/senselab/pull/387) ([@dependabot[bot]](https://github.com/dependabot[bot]))

#### 🚀 Enhancement

- Remove old changelog entries [#394](https://github.com/sensein/senselab/pull/394) ([@fabiocat93](https://github.com/fabiocat93))
- Update version to 0.43.2c in CHANGELOG [#393](https://github.com/sensein/senselab/pull/393) ([@fabiocat93](https://github.com/fabiocat93))
- Alignment to what's described in the paper's draft [#392](https://github.com/sensein/senselab/pull/392) ([@fabiocat93](https://github.com/fabiocat93))
- CI dependencies update [#391](https://github.com/sensein/senselab/pull/391) ([@dependabot[bot]](https://github.com/dependabot[bot]) [@fabiocat93](https://github.com/fabiocat93))

#### Authors: 2

- [@dependabot[bot]](https://github.com/dependabot[bot])
- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.43.2b (Tue Oct 28 2025)

#### 💥 Breaking Change

- Bump aws-actions/configure-aws-credentials from 4 to 5 [#386](https://github.com/sensein/senselab/pull/386) ([@dependabot[bot]](https://github.com/dependabot[bot]))
- Bump actions/download-artifact from 4 to 5 [#385](https://github.com/sensein/senselab/pull/385) ([@dependabot[bot]](https://github.com/dependabot[bot]) [@fabiocat93](https://github.com/fabiocat93))
- Bump actions/setup-python from 5 to 6 [#384](https://github.com/sensein/senselab/pull/384) ([@dependabot[bot]](https://github.com/dependabot[bot]))
- Bump actions/checkout from 4 to 5 [#383](https://github.com/sensein/senselab/pull/383) ([@dependabot[bot]](https://github.com/dependabot[bot]) [@fabiocat93](https://github.com/fabiocat93))
- Bump actions/first-interaction from 2 to 3 [#387](https://github.com/sensein/senselab/pull/387) ([@dependabot[bot]](https://github.com/dependabot[bot]))

#### 🚀 Enhancement

- CI dependencies update [#391](https://github.com/sensein/senselab/pull/391) ([@dependabot[bot]](https://github.com/dependabot[bot]) [@fabiocat93](https://github.com/fabiocat93))

#### Authors: 2

- [@dependabot[bot]](https://github.com/dependabot[bot])
- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.43.2 (Mon Oct 20 2025)

#### 🐛 Bug Fix

- fix torch version to 2.8 [#390](https://github.com/sensein/senselab/pull/390) ([@fabiocat93](https://github.com/fabiocat93))

#### ⚠️ Pushed to `main`

- fix jupyter lab dependency ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 1

- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.43.1 (Tue Sep 16 2025)

#### 🐛 Bug Fix

- Quick patch [#382](https://github.com/sensein/senselab/pull/382) ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 1

- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.43.0 (Tue Sep 16 2025)

#### 🚀 Enhancement

- Torch upgrade + first documentation improvements [#380](https://github.com/sensein/senselab/pull/380) ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 1

- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.42.1 (Thu Sep 04 2025)

#### 🐛 Bug Fix

- handle when senselab-ai extras are not installed [#375](https://github.com/sensein/senselab/pull/375) ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 1

- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.42.0 (Thu Sep 04 2025)

#### 🚀 Enhancement

- senselab AI MVP + env.example + license & docs improvements [#369](https://github.com/sensein/senselab/pull/369) ([@fabiocat93](https://github.com/fabiocat93))

#### ⚠️ Pushed to `main`

- Update development_task.yaml ([@fabiocat93](https://github.com/fabiocat93))
- Update bug_report.yaml ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 1

- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.41.0 (Fri Aug 29 2025)

#### 🚀 Enhancement

- Add print_scriptline function [#368](https://github.com/sensein/senselab/pull/368) ([@ibevers](https://github.com/ibevers) [@fabiocat93](https://github.com/fabiocat93))

#### Authors: 2

- [@ibevers](https://github.com/ibevers)
- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.40.0 (Mon Aug 18 2025)

#### 🚀 Enhancement

- new tutorial for basic conversational audio analysis + Improved plotting utilities + Optimized preprocessing utilities using Pydra + Minors [#363](https://github.com/sensein/senselab/pull/363) ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 1

- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.39.0 (Thu Aug 14 2025)

#### 🚀 Enhancement

- added nvidia nemo diarization model [#338](https://github.com/sensein/senselab/pull/338) ([@fabiocat93](https://github.com/fabiocat93) [@satra](https://github.com/satra))

#### Authors: 2

- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))
- Satrajit Ghosh ([@satra](https://github.com/satra))

---

# 0.38.1 (Thu Aug 14 2025)

#### 🐛 Bug Fix

- fix: plotting in colab [#317](https://github.com/sensein/senselab/pull/317) ([@satra](https://github.com/satra) [@ibevers](https://github.com/ibevers) [@fabiocat93](https://github.com/fabiocat93))

#### Authors: 3

- [@ibevers](https://github.com/ibevers)
- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))
- Satrajit Ghosh ([@satra](https://github.com/satra))

---

# 0.38.0 (Thu Aug 14 2025)

#### 🚀 Enhancement

- run mediapipe on a docker runner [#360](https://github.com/sensein/senselab/pull/360) ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 1

- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.37.0 (Wed Aug 13 2025)

#### 🚀 Enhancement

- Migrate from Pydra v0 to v1 [#358](https://github.com/sensein/senselab/pull/358) ([@fabiocat93](https://github.com/fabiocat93))

#### 🔩 Dependency Updates

- Bump actions/first-interaction from 1 to 2 [#355](https://github.com/sensein/senselab/pull/355) ([@dependabot[bot]](https://github.com/dependabot[bot]) [@fabiocat93](https://github.com/fabiocat93))

#### Authors: 2

- [@dependabot[bot]](https://github.com/dependabot[bot])
- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.36.5 (Fri Jul 25 2025)

#### 🐛 Bug Fix

- Add PROVIDER_T to model classes [#353](https://github.com/sensein/senselab/pull/353) ([@ibevers](https://github.com/ibevers))

#### ⚠️ Pushed to `main`

- Update README.md ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 2

- [@ibevers](https://github.com/ibevers)
- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.36.4 (Wed Jun 11 2025)

#### 🐛 Bug Fix

- Add Word-Level Alignment [#215](https://github.com/sensein/senselab/pull/215) ([@ibevers](https://github.com/ibevers) [@fabiocat93](https://github.com/fabiocat93))
- Ci space [#343](https://github.com/sensein/senselab/pull/343) ([@fabiocat93](https://github.com/fabiocat93))

#### ⚠️ Pushed to `main`

- Update CONTRIBUTING.md ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 2

- [@ibevers](https://github.com/ibevers)
- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.36.3 (Wed Jun 04 2025)

#### 🐛 Bug Fix

- Fix nest_asyncio crash on uvloop: apply only when safe [#342](https://github.com/sensein/senselab/pull/342) ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 1

- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.36.2 (Fri May 23 2025)

#### 🐛 Bug Fix

- solving different blockers [#337](https://github.com/sensein/senselab/pull/337) ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 1

- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.36.1 (Tue Apr 22 2025)

#### 🐛 Bug Fix

- prevent model loading while importing plot_waveform. [#318](https://github.com/sensein/senselab/pull/318) ([@fabiocat93](https://github.com/fabiocat93))

#### 📝 Documentation

- Update README.md getting started link [#314](https://github.com/sensein/senselab/pull/314) ([@satra](https://github.com/satra))

#### Authors: 2

- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))
- Satrajit Ghosh ([@satra](https://github.com/satra))

---

# 0.36.0 (Fri Apr 18 2025)

#### 🚀 Enhancement

- added coqui-tts for text to speech [#313](https://github.com/sensein/senselab/pull/313) ([@fabiocat93](https://github.com/fabiocat93))

#### 📝 Documentation

- fixing install command to make it compatible with zsh, bash, and fish [#312](https://github.com/sensein/senselab/pull/312) ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 1

- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.35.2 (Wed Apr 16 2025)

#### 🐛 Bug Fix

- Feats documentation refactor [#310](https://github.com/sensein/senselab/pull/310) ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 1

- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.35.1 (Wed Apr 16 2025)

#### 🐛 Bug Fix

- fixing extract_praat_parselmouth_features_from_audios [#309](https://github.com/sensein/senselab/pull/309) ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 1

- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.35.0 (Mon Apr 14 2025)

#### 🚀 Enhancement

- Lazy load audios [#288](https://github.com/sensein/senselab/pull/288) ([@fabiocat93](https://github.com/fabiocat93) jordanwilke@Jordans-MacBook-Air.local [@wilke0818](https://github.com/wilke0818))

#### 🐛 Bug Fix

- removing timestamped_transcript workflow [#308](https://github.com/sensein/senselab/pull/308) ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 3

- [@wilke0818](https://github.com/wilke0818)
- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))
- Jordan Wilke (jordanwilke@Jordans-MacBook-Air.local)

---

# 0.34.1 (Sun Apr 13 2025)

#### 🐛 Bug Fix

- Enhanced stability for cca and cka [#294](https://github.com/sensein/senselab/pull/294) ([@fabiocat93](https://github.com/fabiocat93) [@satra](https://github.com/satra))

#### Authors: 2

- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))
- Satrajit Ghosh ([@satra](https://github.com/satra))

---

# 0.34.0 (Fri Apr 11 2025)

#### 🚀 Enhancement

- Added Audio.from_stream + enhanced Audio.from_filepath [#284](https://github.com/sensein/senselab/pull/284) ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 1

- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.33.1 (Tue Mar 25 2025)

#### 🐛 Bug Fix

- Fixed but where n_fft defaults to 1024 [#291](https://github.com/sensein/senselab/pull/291) ([@Evan8456](https://github.com/Evan8456) [@fabiocat93](https://github.com/fabiocat93))

#### ⚠️ Pushed to `main`

- Update README.md ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 2

- Evan Ng ([@Evan8456](https://github.com/Evan8456))
- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.33.0 (Fri Mar 14 2025)

#### 🚀 Enhancement

- Added sparc for voice cloning [#273](https://github.com/sensein/senselab/pull/273) ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 1

- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.32.0 (Wed Mar 12 2025)

#### 🚀 Enhancement

- adding freevc, openvoice and knnvc (new implementation) for voice cloning [#265](https://github.com/sensein/senselab/pull/265) ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 1

- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.31.2 (Mon Mar 10 2025)

#### 🐛 Bug Fix

- Fix docs [#266](https://github.com/sensein/senselab/pull/266) ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 1

- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.31.1 (Mon Mar 10 2025)

#### 🐛 Bug Fix

- Initialize HF models using their preferred data type [#264](https://github.com/sensein/senselab/pull/264) ([@fabiocat93](https://github.com/fabiocat93))

#### ⚠️ Pushed to `main`

- fixing docs ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 1

- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.31.0 (Mon Mar 10 2025)

#### 🚀 Enhancement

- Restructuring senselab in submodules (audio, text, video) [#258](https://github.com/sensein/senselab/pull/258) ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 1

- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.30.1 (Tue Mar 04 2025)

#### 🐛 Bug Fix

- Fixing cache pointer [#260](https://github.com/sensein/senselab/pull/260) (jordanwilke@dhcp-10-29-168-254.dyn.MIT.EDU [@wilke0818](https://github.com/wilke0818))
- experimenting with fixing seg fault during doc build [#257](https://github.com/sensein/senselab/pull/257) ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 3

- [@wilke0818](https://github.com/wilke0818)
- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))
- Jordan Wilke (jordanwilke@dhcp-10-29-168-254.dyn.MIT.EDU)

---

# 0.30.0 (Thu Feb 27 2025)

#### 🚀 Enhancement

- migrating to poetry 2 and ensuring arm arch on mac [#255](https://github.com/sensein/senselab/pull/255) ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 1

- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.29.1 (Mon Feb 24 2025)

#### 🐛 Bug Fix

- adding python-ffmpeg to the dependencies and updating audiomentations version [#254](https://github.com/sensein/senselab/pull/254) ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 1

- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.29.0 (Tue Feb 04 2025)

#### 🚀 Enhancement

- Created SER tutorial [#201](https://github.com/sensein/senselab/pull/201) (jordanwilke@dhcp-10-31-174-110.dyn.MIT.EDU [@wilke0818](https://github.com/wilke0818) [@fabiocat93](https://github.com/fabiocat93))

#### Authors: 7

- [@wilke0818](https://github.com/wilke0818)
- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))
- Jordan Wilke (jordanwilke@dhcp-10-29-150-110.dyn.mit.edu)
- Jordan Wilke (jordanwilke@dhcp-10-29-183-7.dyn.mit.edu)
- Jordan Wilke (jordanwilke@dhcp-10-29-183-7.dyn.MIT.EDU)
- Jordan Wilke (jordanwilke@dhcp-10-31-174-110.dyn.MIT.EDU)
- Jordan Wilke (jordanwilke@Jordans-MacBook-Air.local)

---

# 0.28.3 (Tue Feb 04 2025)

#### 🐛 Bug Fix

- Fix/workaround to Pydra serialization issue while keeping torch up to date [#248](https://github.com/sensein/senselab/pull/248) (jordanwilke@Jordans-MacBook-Air.local [@fabiocat93](https://github.com/fabiocat93) [@wilke0818](https://github.com/wilke0818))

#### Authors: 3

- [@wilke0818](https://github.com/wilke0818)
- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))
- Jordan Wilke (jordanwilke@Jordans-MacBook-Air.local)

---

# 0.28.2 (Mon Feb 03 2025)

#### 🐛 Bug Fix

- Fixing enhancement with segment duration < kernel size [#250](https://github.com/sensein/senselab/pull/250) ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 1

- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.28.1 (Sat Feb 01 2025)

#### 🐛 Bug Fix

- Fixing  timestamped-ASR with long audio recordings [#246](https://github.com/sensein/senselab/pull/246) ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 1

- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.28.0 (Fri Jan 31 2025)

#### 🚀 Enhancement

- enhancing speech enhancement [#244](https://github.com/sensein/senselab/pull/244) ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 1

- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.27.1 (Wed Jan 22 2025)

#### 🐛 Bug Fix

- Test Device Truly Available by Creating Trivial Object [#234](https://github.com/sensein/senselab/pull/234) ([@ibevers](https://github.com/ibevers) [@fabiocat93](https://github.com/fabiocat93))

#### Authors: 2

- [@ibevers](https://github.com/ibevers)
- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.27.0 (Wed Jan 22 2025)

#### 🚀 Enhancement

- Media Pipe Pose Estimation + Visualization [#203](https://github.com/sensein/senselab/pull/203) ([@brukew](https://github.com/brukew) [@fabiocat93](https://github.com/fabiocat93))

#### 📝 Documentation

- fixing import in the speaker emebeddings tutorial [#242](https://github.com/sensein/senselab/pull/242) ([@fabiocat93](https://github.com/fabiocat93))
- fixing broken colab link [#241](https://github.com/sensein/senselab/pull/241) ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 2

- Bruke Wossenseged ([@brukew](https://github.com/brukew))
- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.26.1 (Mon Dec 30 2024)

#### 🐛 Bug Fix

- Update model.py [#228](https://github.com/sensein/senselab/pull/228) ([@fabiocat93](https://github.com/fabiocat93))

#### 📝 Documentation

- Updating tutorial files [#210](https://github.com/sensein/senselab/pull/210) ([@900miles](https://github.com/900miles) [@fabiocat93](https://github.com/fabiocat93))

#### 🔩 Dependency Updates

- Bump codecov/codecov-action from 4 to 5 [#211](https://github.com/sensein/senselab/pull/211) ([@dependabot[bot]](https://github.com/dependabot[bot]) [@fabiocat93](https://github.com/fabiocat93))

#### Authors: 3

- [@900miles](https://github.com/900miles)
- [@dependabot[bot]](https://github.com/dependabot[bot])
- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.26.0 (Mon Dec 23 2024)

#### 🚀 Enhancement

- Bump the production-dependencies group across 1 directory with 3 updates [#218](https://github.com/sensein/senselab/pull/218) ([@dependabot[bot]](https://github.com/dependabot[bot]) [@fabiocat93](https://github.com/fabiocat93))

#### Authors: 2

- [@dependabot[bot]](https://github.com/dependabot[bot])
- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.25.0 (Tue Dec 10 2024)

#### 🚀 Enhancement

- updating torch version [#217](https://github.com/sensein/senselab/pull/217) ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 1

- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.24.1 (Tue Dec 03 2024)

#### 🐛 Bug Fix

- 146 bug voice activity detection import fails [#208](https://github.com/sensein/senselab/pull/208) (mbsilva@node098.ib.cluster [@900miles](https://github.com/900miles))

#### Authors: 2

- [@900miles](https://github.com/900miles)
- Miles B Silva (mbsilva@node098.ib.cluster)

---

# 0.24.0 (Thu Nov 21 2024)

#### 🚀 Enhancement

- support Python 3.12 [#206](https://github.com/sensein/senselab/pull/206) ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 1

- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.23.0 (Wed Nov 20 2024)

#### 🚀 Enhancement

- 199 task audio io [#202](https://github.com/sensein/senselab/pull/202) ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 1

- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.22.0 (Fri Nov 15 2024)

#### 🚀 Enhancement

- Parallelize feats extraction with opensmile [#181](https://github.com/sensein/senselab/pull/181) ([@fabiocat93](https://github.com/fabiocat93) [@satra](https://github.com/satra))

#### 🐛 Bug Fix

- patch fixes for b2aiprep updates [#180](https://github.com/sensein/senselab/pull/180) ([@satra](https://github.com/satra) [@fabiocat93](https://github.com/fabiocat93))

#### Authors: 2

- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))
- Satrajit Ghosh ([@satra](https://github.com/satra))

---

# 0.21.0 (Thu Nov 14 2024)

#### 🚀 Enhancement

- added extract_mel_filter_bank_from_spectrograms [#182](https://github.com/sensein/senselab/pull/182) ([@fabiocat93](https://github.com/fabiocat93) [@satra](https://github.com/satra))

#### Authors: 2

- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))
- Satrajit Ghosh ([@satra](https://github.com/satra))

---

# 0.20.0 (Thu Nov 14 2024)

#### 🚀 Enhancement

- Added CHAT file reader [#174](https://github.com/sensein/senselab/pull/174) ([@wilke0818](https://github.com/wilke0818) jordanwilke@dhcp-10-29-142-117.dyn.MIT.EDU [@fabiocat93](https://github.com/fabiocat93))

#### 🐛 Bug Fix

- Build status final fix [#191](https://github.com/sensein/senselab/pull/191) ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 3

- [@wilke0818](https://github.com/wilke0818)
- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))
- Jordan Wilke (jordanwilke@dhcp-10-29-142-117.dyn.MIT.EDU)

---

# 0.19.3 (Thu Nov 14 2024)

#### 🐛 Bug Fix

- fixing build status #2nd attempt [#190](https://github.com/sensein/senselab/pull/190) ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 1

- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.19.2 (Thu Nov 14 2024)

#### 🐛 Bug Fix

- fixing build status [#189](https://github.com/sensein/senselab/pull/189) ([@fabiocat93](https://github.com/fabiocat93))

#### ⚠️ Pushed to `main`

- Update README.md ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 1

- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.19.1 (Thu Nov 14 2024)

#### 🐛 Bug Fix

- Update pyproject.toml [#188](https://github.com/sensein/senselab/pull/188) ([@fabiocat93](https://github.com/fabiocat93))
- removing ACTION_PLAN.md [#187](https://github.com/sensein/senselab/pull/187) ([@fabiocat93](https://github.com/fabiocat93))
- Testing templates [#186](https://github.com/sensein/senselab/pull/186) ([@fabiocat93](https://github.com/fabiocat93))
- Experimenting with PR templates [#185](https://github.com/sensein/senselab/pull/185) ([@fabiocat93](https://github.com/fabiocat93))
- Update and rename advanced.md to pull_request_template.md [#184](https://github.com/sensein/senselab/pull/184) ([@fabiocat93](https://github.com/fabiocat93))
- Create SECURITY.md [#183](https://github.com/sensein/senselab/pull/183) ([@fabiocat93](https://github.com/fabiocat93))

#### ⚠️ Pushed to `main`

- Update tests.yaml ([@fabiocat93](https://github.com/fabiocat93))
- Rename pull_request_template.md to PULL_REQUEST_TEMPLATE.md ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 1

- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.19.0 (Thu Nov 14 2024)

#### 🚀 Enhancement

- Bump the production-dependencies group with 2 updates [#176](https://github.com/sensein/senselab/pull/176) ([@dependabot[bot]](https://github.com/dependabot[bot]) [@fabiocat93](https://github.com/fabiocat93))

#### 🔩 Dependency Updates

- Bump the development-dependencies group with 3 updates [#177](https://github.com/sensein/senselab/pull/177) ([@dependabot[bot]](https://github.com/dependabot[bot]) [@fabiocat93](https://github.com/fabiocat93))

#### Authors: 2

- [@dependabot[bot]](https://github.com/dependabot[bot])
- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.18.0 (Mon Nov 11 2024)

#### 🚀 Enhancement

- Features extraction [#175](https://github.com/sensein/senselab/pull/175) ([@fabiocat93](https://github.com/fabiocat93))

#### ⚠️ Pushed to `main`

- Update greetings.yaml ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 1

- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.17.0 (Wed Oct 02 2024)

#### 🚀 Enhancement

- Review and test data-augmentation [#102](https://github.com/sensein/senselab/pull/102) ([@fabiocat93](https://github.com/fabiocat93) [@ibevers](https://github.com/ibevers))

#### Authors: 2

- [@ibevers](https://github.com/ibevers)
- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.16.0 (Tue Oct 01 2024)

#### 🚀 Enhancement

- Bump the production-dependencies group with 6 updates [#172](https://github.com/sensein/senselab/pull/172) ([@dependabot[bot]](https://github.com/dependabot[bot]) [@fabiocat93](https://github.com/fabiocat93))

#### 🔩 Dependency Updates

- Bump aws-actions/configure-aws-credentials from 1 to 4 [#171](https://github.com/sensein/senselab/pull/171) ([@dependabot[bot]](https://github.com/dependabot[bot]))

#### Authors: 2

- [@dependabot[bot]](https://github.com/dependabot[bot])
- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.15.1 (Tue Oct 01 2024)

#### 🐛 Bug Fix

- Adjusting utilities for plotting spectrograms [#170](https://github.com/sensein/senselab/pull/170) ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 1

- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.15.0 (Tue Oct 01 2024)

#### 🚀 Enhancement

- re-organizing tutorials [#169](https://github.com/sensein/senselab/pull/169) ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 1

- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.14.5 (Tue Oct 01 2024)

#### 🐛 Bug Fix

- adjusting verification tutorial and fixtures [#168](https://github.com/sensein/senselab/pull/168) ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 1

- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.14.4 (Thu Sep 26 2024)

#### 🐛 Bug Fix

- adjusting windowing by returning an Audio instead of a waveform [#165](https://github.com/sensein/senselab/pull/165) ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 1

- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.14.3 (Thu Sep 26 2024)

#### 🐛 Bug Fix

- Update redundant imports [#128](https://github.com/sensein/senselab/pull/128) ([@fabiocat93](https://github.com/fabiocat93) [@ibevers](https://github.com/ibevers))

#### Authors: 2

- [@ibevers](https://github.com/ibevers)
- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.14.2 (Thu Sep 26 2024)

#### 🐛 Bug Fix

- ✨Add speaker verification tutorial and documentation [#100](https://github.com/sensein/senselab/pull/100) ([@ibevers](https://github.com/ibevers) [@fabiocat93](https://github.com/fabiocat93))
- First pr/issue wf [#166](https://github.com/sensein/senselab/pull/166) ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 2

- [@ibevers](https://github.com/ibevers)
- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.14.1 (Thu Sep 26 2024)

#### 🐛 Bug Fix

- fixing transformers version to 4.44.2 until they solve some issues with the text-to-speech pipeline [#167](https://github.com/sensein/senselab/pull/167) ([@fabiocat93](https://github.com/fabiocat93))
- switch to poetry - last [#164](https://github.com/sensein/senselab/pull/164) ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 1

- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.14.0 (Fri Sep 20 2024)

#### 🚀 Enhancement

- Add audio windowing iterator [#142](https://github.com/sensein/senselab/pull/142) ([@ibevers](https://github.com/ibevers) [@fabiocat93](https://github.com/fabiocat93))

#### Authors: 2

- [@ibevers](https://github.com/ibevers)
- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.13.0 (Fri Sep 20 2024)

#### 🚀 Enhancement

- GitHub wf experiments [#163](https://github.com/sensein/senselab/pull/163) ([@fabiocat93](https://github.com/fabiocat93) [@wilke0818](https://github.com/wilke0818))

#### Authors: 2

- [@wilke0818](https://github.com/wilke0818)
- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.12.0 (Thu Sep 12 2024)

#### 🚀 Enhancement

- Implement diaraization error rate [#152](https://github.com/sensein/senselab/pull/152) ([@wilke0818](https://github.com/wilke0818))

#### Authors: 1

- [@wilke0818](https://github.com/wilke0818)

---

# 0.11.0 (Thu Aug 22 2024)

#### 🚀 Enhancement

- Enhancing text to speech [#129](https://github.com/sensein/senselab/pull/129) ([@fabiocat93](https://github.com/fabiocat93) [@wilke0818](https://github.com/wilke0818))

#### 🐛 Bug Fix

- Add style tts dependency [#144](https://github.com/sensein/senselab/pull/144) ([@wilke0818](https://github.com/wilke0818))

#### Authors: 2

- [@wilke0818](https://github.com/wilke0818)
- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.10.0 (Fri Aug 16 2024)

#### 🚀 Enhancement

- 127 add timestamped transcription workflow [#138](https://github.com/sensein/senselab/pull/138) ([@ibevers](https://github.com/ibevers))

#### Authors: 1

- [@ibevers](https://github.com/ibevers)

---

# 0.9.0 (Fri Aug 16 2024)

#### 🚀 Enhancement

- Dataset update [#149](https://github.com/sensein/senselab/pull/149) ([@wilke0818](https://github.com/wilke0818))

#### Authors: 1

- [@wilke0818](https://github.com/wilke0818)

---

# 0.8.0 (Fri Aug 16 2024)

#### 🚀 Enhancement

- 110 review and test voice cloning task [#132](https://github.com/sensein/senselab/pull/132) ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 1

- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.7.9 (Fri Aug 09 2024)

#### 🐛 Bug Fix

- adding testmon as a dev dependency [#137](https://github.com/sensein/senselab/pull/137) ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 1

- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.7.8 (Fri Aug 09 2024)

#### 🐛 Bug Fix

- Adding documentation and tutorial and logger to voice activity detection and speaker diarization [#136](https://github.com/sensein/senselab/pull/136) ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 1

- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.7.7 (Fri Aug 09 2024)

#### 🐛 Bug Fix

- updating actions down and upload artifact to v4 [#135](https://github.com/sensein/senselab/pull/135) ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 1

- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.7.6 (Fri Aug 09 2024)

#### 🐛 Bug Fix

- Review and test speech-enhancement [#105](https://github.com/sensein/senselab/pull/105) ([@ibevers](https://github.com/ibevers) [@fabiocat93](https://github.com/fabiocat93))

#### Authors: 2

- [@ibevers](https://github.com/ibevers)
- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.7.5 (Thu Aug 08 2024)

#### 🐛 Bug Fix

- fixing bug in script line [#131](https://github.com/sensein/senselab/pull/131) ([@fabiocat93](https://github.com/fabiocat93))

#### ⚠️ Pushed to `main`

- Update README.md ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 1

- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.7.4 (Tue Jul 30 2024)

#### 🐛 Bug Fix

- Fixing doc style (adding button style) [#125](https://github.com/sensein/senselab/pull/125) ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 1

- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.7.3 (Tue Jul 30 2024)

#### 🐛 Bug Fix

- Changing the style of the doc (dark mode) [#123](https://github.com/sensein/senselab/pull/123) ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 1

- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.7.2 (Tue Jul 30 2024)

#### 🐛 Bug Fix

- fixing docs [#122](https://github.com/sensein/senselab/pull/122) ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 1

- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.7.1 (Mon Jul 29 2024)

#### 🐛 Bug Fix

- fixing link to tutorials and documentation style [#121](https://github.com/sensein/senselab/pull/121) ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 1

- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.7.0 (Mon Jul 29 2024)

#### 🚀 Enhancement

- 14 add forced alignment [#89](https://github.com/sensein/senselab/pull/89) ([@ibevers](https://github.com/ibevers) [@fabiocat93](https://github.com/fabiocat93))

#### 🐛 Bug Fix

- 109 review and test speech to text task [#119](https://github.com/sensein/senselab/pull/119) ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 2

- [@ibevers](https://github.com/ibevers)
- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.6.4 (Sun Jul 28 2024)

#### 🐛 Bug Fix

- Add and improve documentation for dimensionality reduction [#94](https://github.com/sensein/senselab/pull/94) (mbsilva@node097.ib.cluster [@900miles](https://github.com/900miles) [@fabiocat93](https://github.com/fabiocat93))

#### Authors: 5

- [@900miles](https://github.com/900miles)
- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))
- Miles B Silva (mbsilva@node063.ib.cluster)
- Miles B Silva (mbsilva@node088.ib.cluster)
- Miles B Silva (mbsilva@node097.ib.cluster)

---

# 0.6.3 (Thu Jul 25 2024)

#### 🐛 Bug Fix

- Update pyproject.toml [#114](https://github.com/sensein/senselab/pull/114) ([@satra](https://github.com/satra))

#### Authors: 1

- Satrajit Ghosh ([@satra](https://github.com/satra))

---

# 0.6.2 (Wed Jul 24 2024)

#### 🐛 Bug Fix

- Pydra [#115](https://github.com/sensein/senselab/pull/115) ([@wilke0818](https://github.com/wilke0818))

#### Authors: 1

- [@wilke0818](https://github.com/wilke0818)

---

# 0.6.1 (Tue Jul 23 2024)

#### 🐛 Bug Fix

- adjusting dependencies and github actions plus adding pooling methods as a task plus fixing speechbrain issues plus adding some documentation [#93](https://github.com/sensein/senselab/pull/93) ([@fabiocat93](https://github.com/fabiocat93) [@GasserElbanna](https://github.com/GasserElbanna) mbsilva@node087.ib.cluster [@900miles](https://github.com/900miles))
- pre_commit_experiments [#113](https://github.com/sensein/senselab/pull/113) ([@fabiocat93](https://github.com/fabiocat93))
- :sparkles: add pooling methods [#96](https://github.com/sensein/senselab/pull/96) ([@GasserElbanna](https://github.com/GasserElbanna))

#### 📝 Documentation

- Add documentation for speaker embeddings task and fix audio length bug [#97](https://github.com/sensein/senselab/pull/97) (mbsilva@node087.ib.cluster [@900miles](https://github.com/900miles) [@fabiocat93](https://github.com/fabiocat93))

#### Authors: 6

- [@900miles](https://github.com/900miles)
- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))
- Gasser Elbanna ([@GasserElbanna](https://github.com/GasserElbanna))
- Miles B Silva (mbsilva@node063.ib.cluster)
- Miles B Silva (mbsilva@node087.ib.cluster)
- Miles B Silva (mbsilva@node088.ib.cluster)

---

# 0.6.0 (Thu Jul 11 2024)

#### 🚀 Enhancement

- release 0.6.0 is for fixing bugs and adjusting docs [#92](https://github.com/sensein/senselab/pull/92) ([@ibevers](https://github.com/ibevers) [@fabiocat93](https://github.com/fabiocat93))

#### 🐛 Bug Fix

- Add b2ai speaker verification functions [#87](https://github.com/sensein/senselab/pull/87) ([@ibevers](https://github.com/ibevers))
- attempting to fix documentation [#84](https://github.com/sensein/senselab/pull/84) ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 2

- [@ibevers](https://github.com/ibevers)
- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.5.1 (Fri Jun 28 2024)

#### 🐛 Bug Fix

- fixing documentation issue [#83](https://github.com/sensein/senselab/pull/83) ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 1

- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.5.0 (Fri Jun 28 2024)

#### 🚀 Enhancement

- Release 050 [#82](https://github.com/sensein/senselab/pull/82) ([@fabiocat93](https://github.com/fabiocat93) mbsilva@node084.ib.cluster [@GasserElbanna](https://github.com/GasserElbanna))

#### 🐛 Bug Fix

- adding text embeddings extraction with sentencetransformers [#79](https://github.com/sensein/senselab/pull/79) ([@fabiocat93](https://github.com/fabiocat93))
- Add dimensionality reduction task [#81](https://github.com/sensein/senselab/pull/81) (mbsilva@node084.ib.cluster [@900miles](https://github.com/900miles))
- adding the text to speech task [#80](https://github.com/sensein/senselab/pull/80) ([@fabiocat93](https://github.com/fabiocat93))
- adding speech enhancement task [#78](https://github.com/sensein/senselab/pull/78) ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 6

- [@900miles](https://github.com/900miles)
- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))
- Gasser Elbanna ([@GasserElbanna](https://github.com/GasserElbanna))
- Miles B Silva (mbsilva@node076.ib.cluster)
- Miles B Silva (mbsilva@node084.ib.cluster)
- Miles B Silva (mbsilva@node085.ib.cluster)

---

# 0.4.0 (Fri Jun 21 2024)

#### 🚀 Enhancement

- Release 040 [#77](https://github.com/sensein/senselab/pull/77) ([@wilke0818](https://github.com/wilke0818) [@fabiocat93](https://github.com/fabiocat93) mbsilva@OPENMIND7.MIT.EDU)

#### 🐛 Bug Fix

- VAD and speaker diarization [#74](https://github.com/sensein/senselab/pull/74) ([@fabiocat93](https://github.com/fabiocat93))
- Audio classification functionality [#76](https://github.com/sensein/senselab/pull/76) ([@wilke0818](https://github.com/wilke0818))
- Add code for speaker embeddings task [#75](https://github.com/sensein/senselab/pull/75) (mbsilva@OPENMIND7.MIT.EDU [@fabiocat93](https://github.com/fabiocat93) [@900miles](https://github.com/900miles))
- senselab io [#70](https://github.com/sensein/senselab/pull/70) ([@wilke0818](https://github.com/wilke0818) [@fabiocat93](https://github.com/fabiocat93))

#### Authors: 5

- [@900miles](https://github.com/900miles)
- [@wilke0818](https://github.com/wilke0818)
- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))
- Miles B Silva (mbsilva@node059.ib.cluster)
- Miles B Silva (mbsilva@OPENMIND7.MIT.EDU)

---

# 0.3.0 (Mon Jun 17 2024)

#### 🚀 Enhancement

- making release process lighter [#66](https://github.com/sensein/senselab/pull/66) ([@fabiocat93](https://github.com/fabiocat93))
- Release 0.3.0 - let's go [#64](https://github.com/sensein/senselab/pull/64) ([@fabiocat93](https://github.com/fabiocat93))
- Release 0.3.0 [#59](https://github.com/sensein/senselab/pull/59) ([@fabiocat93](https://github.com/fabiocat93) [@wilke0818](https://github.com/wilke0818))

#### 🐛 Bug Fix

- Update test.yaml [#65](https://github.com/sensein/senselab/pull/65) ([@fabiocat93](https://github.com/fabiocat93))
- Adding voice cloning API [#60](https://github.com/sensein/senselab/pull/60) ([@fabiocat93](https://github.com/fabiocat93))
- adding torchaudio feats extraction [#61](https://github.com/sensein/senselab/pull/61) ([@fabiocat93](https://github.com/fabiocat93) [@wilke0818](https://github.com/wilke0818))

#### Authors: 2

- [@wilke0818](https://github.com/wilke0818)
- Fabio Catania ([@fabiocat93](https://github.com/fabiocat93))

---

# 0.2.1 (Thu Jun 13 2024)

#### 🐛 Bug Fix

- ref: adjust poetry to install opensmile dependency [#62](https://github.com/sensein/senselab/pull/62) ([@satra](https://github.com/satra))

#### Authors: 1

- Satrajit Ghosh ([@satra](https://github.com/satra))

---

# 0.2.0 (Mon Jun 10 2024)

#### 🚀 Enhancement

- Release 0.2.0 [#56](https://github.com/sensein/senselab/pull/56) ([@fabiocat93](https://github.com/fabiocat93))
- Including the new custom interface, pre-processing functions, utility functions [#52](https://github.com/sensein/senselab/pull/52) ([@fabiocat93](https://github.com/fabiocat93))
- Organizing classes and functions [#57](https://github.com/sensein/senselab/pull/57) ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 2

- [@fabiocat93](https://github.com/fabiocat93)
- [@wilke0818](https://github.com/wilke0818)

---

# 0.1.1 (Mon May 6 2024)

#### 🚀 Enhancement

- Setting up the general architecture ([@fabiocat93](https://github.com/fabiocat93))
- Setting up the pdoc documentation ([@fabiocat93](https://github.com/fabiocat93))
- Update CONTRIBUTING.md ([@fabiocat93](https://github.com/fabiocat93))
- Setting up ACTION_PLAN.md ([@fabiocat93](https://github.com/fabiocat93))
- Fixing style issues and adding codespell ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 1

- [@fabiocat93](https://github.com/fabiocat93)

---

# 0.1.0 (Mon May 6 2024)

#### 🚀 Enhancement

- This is a simple pull request to start the project and test CI [#1](https://github.com/sensein/senselab/pull/1) ([@fabiocat93](https://github.com/fabiocat93))

#### ⚠️ Pushed to `main`

- customized from sensein python template ([@fabiocat93](https://github.com/fabiocat93))
- Initial commit ([@fabiocat93](https://github.com/fabiocat93))

#### Authors: 1

- [@fabiocat93](https://github.com/fabiocat93)
