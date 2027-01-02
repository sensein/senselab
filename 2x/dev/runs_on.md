# Runs on

This page says on which recordings each tool ran. **It measures no accuracy: a tool can run on everything and be wrong
on all of it**, and one that refuses a recording it cannot handle does well. Nothing here says that one tool is better
than another.

**79 of 159 tools gave an output on a recording so far**, 8 on made-up values only. 3 ran, but gave nothing on any recording, 0 were tried and are not shown to run, 61 are not tried yet, and 8 are left out.

Each tool is a task on one of its backends, with one of its models and the params of the task's example, or others where
the tables say so. Most are tried on short recordings made by senselab, one for each way a recording can be hard, and
on a few real ones. Some take values that no recording gives, such as scored trials. These are tried on **made-up
values** only, the ones their own tests use, so that they ran says little. The words mean:

- **ran**: it gave an output, which nobody looked at;
- **ran, but gave nothing**: its output has no text, no row and no item, which can be right, as for a silence;
- **refused**: it said that it does not take the recording;
- **absent**: it said that there is nothing to give;
- **failed**: it broke with an error;
- **ran out of GPU memory**: it needs a larger GPU than the one named;
- **too slow**: it was stopped after 15 minutes;
- **not tried**: it was given up before, or a tool that makes its input gave none.

Under the recordings it gave nothing for is the reason it gave, for the recordings made by senselab only: a message about
a recording of somebody is not published. A tool that gave no output on any recording is **not shown to run**, and one
whose every output was empty **gave nothing on any recording**; neither is counted with those that gave an output. Both
may work on recordings that this check does not have. A tool that **crashed** before it had a result is named as such.

A tool that could not run where it was tried, for want of a GPU, of the computer's own memory or of the right to use a model, says nothing
here: it is not run yet.

Tools that tell speakers apart are kept from the children's recordings, whose license asks not to find out who a
speaker is.

To check a tool on your own recordings, see
[`check_robustness`](api/senselab/reference/evaluation.html).

## The recordings

### Sound

| Name | What it is | From |
|---|---|---|
| `clean` | one voice with little noise | made by senselab |
| `noise` | as much noise as voice | made by senselab |
| `echo` | each sound comes back once | made by senselab |
| `distant` | a far microphone: a reverberant room, some noise and a low level | made by senselab |
| `low_level` | a very low level | made by senselab |
| `clipping` | a level far above full scale | made by senselab |
| `silence` | digital silence | made by senselab |
| `very_short` | a fraction of a syllable | made by senselab |
| `long` | several minutes | made by senselab |
| `two_speakers` | two voices that take turns and overlap | made by senselab |
| `rate_8000` | 8 kHz | made by senselab |
| `rate_44100` | 44.1 kHz | made by senselab |
| `rate_48000` | 48 kHz | made by senselab |
| `stereo` | two channels | made by senselab |
| `six_channels` | six channels | made by senselab |
| `wav_24_bit` | 24-bit WAV | made by senselab |
| `wav_float` | 32-bit float WAV | made by senselab |
| `flac` | FLAC | made by senselab |
| `ogg` | Ogg Vorbis | made by senselab |
| `mp3` | MP3 | made by senselab |
| `meeting` | seventeen minutes of a meeting of four people, from a microphone on the table | [ami-es2004a](https://groups.inf.ed.ac.uk/ami/corpus/license.shtml), CC-BY-4.0 |
| `read_sentence_1` | an adult reading a sentence of a book aloud, in English | [librispeech-test-clean](https://www.openslr.org/12/), CC-BY-4.0 |
| `radio_noise` | people talking on the radio over the noise of a rocket launch, 1968 | [apollo-8-liftoff](https://commons.wikimedia.org/wiki/File:Apollo_8_liftoff.ogg), public-domain |
| `child_1` | a child reading a sentence aloud, in Icelandic | [samromur-children](https://huggingface.co/datasets/language-and-voice-lab/samromur_children), CC-BY-4.0 |
| `child_2` | a child reading a sentence aloud, in Icelandic | [samromur-children](https://huggingface.co/datasets/language-and-voice-lab/samromur_children), CC-BY-4.0 |
| `child_3` | a child reading a sentence aloud, in Icelandic | [samromur-children](https://huggingface.co/datasets/language-and-voice-lab/samromur_children), CC-BY-4.0 |

### Video

| Name | What it is | From |
|---|---|---|
| `no_person` | a moving pattern and a tone | made by senselab |
| `clip` | 64 frames, as many as a model of video clips reads at once | made by senselab |
| `phone` | upright, with stereo sound at 48 kHz, as phones record | made by senselab |
| `low_rate_sound` | sound sampled at 8 kHz | made by senselab |
| `small_frames` | very small frames | made by senselab |
| `large_frames` | 1920 by 1080 pixels | made by senselab |
| `uneven_rate` | frames missing at uneven intervals | made by senselab |
| `no_sound` | no audio stream | made by senselab |
| `one_frame` | a single frame | made by senselab |
| `meeting_room` | the same meeting from the corner of the room: people far away and from the side, without sound | [ami-es2004a](https://groups.inf.ed.ac.uk/ami/corpus/license.shtml), CC-BY-4.0 |
| `one_person` | three minutes of one person talking to the camera, with sound | [wikitongues-simon-cumbrian](https://commons.wikimedia.org/wiki/File:WIKITONGUES-_Simon_speaking_Cumbrian.webm), CC-BY-3.0 |
| `nobody` | three minutes of clouds from orbit, with nobody in view and a silent sound track | [hurricane-erin-from-orbit](https://www.nasa.gov/nasa-brand-center/images-and-media/), public-domain |

### Text

| Name | What it is | From |
|---|---|---|
| `sentence` | one sentence | written for this check |
| `empty` | no text at all | written for this check |
| `blank` | spaces and line breaks | written for this check |
| `one_word` | one word | written for this check |
| `long` | twenty thousand words | written for this check |
| `icelandic` | another language than English | written for this check |
| `chinese` | a script without spaces | written for this check |
| `emoji` | emoji and symbols | written for this check |
| `invented_person` | the name, birthday, address and phone number of somebody who does not exist | written for this check |

## The tools

<a id="runs-audio-speech-to-text"></a>

### [`audio.speech_to_text`](tasks/audio.speech_to_text.html)

**`transformers`** with `openai/whisper-large-v3-turbo`, on a GPU (NVIDIA H100 80GB HBM3), senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: `child_1`, `child_2`, `child_3`, `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `read_sentence_1`, `silence`, `two_speakers`, `wav_24_bit`, `wav_float`
- refused: `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
  - `audio.speech_to_text (transformers) takes mono audio at 16000 Hz; this has 1 channel at 44100 Hz. Before it, use signal.resample with target_rate=16000`: `rate_44100`, `rate_48000`, `rate_8000`
  - `audio.speech_to_text (transformers) takes mono audio at 16000 Hz; this has 6 channels at 16000 Hz. Before it, use signal.channels with op="mean", or op="select" if each channel holds one speaker`: `six_channels`, `stereo`
  - `whisper needs at least 0.025 s of audio, got 0.02 s`: `very_short`

**`crisperwhisper`** with `nyralabs/CrisperWhisper2.0_turbo`, on a GPU (NVIDIA H100 80GB HBM3), senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: `child_1`, `child_2`, `child_3`, `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `meeting`, `mp3`, `ogg`, `radio_noise`, `read_sentence_1`, `two_speakers`, `wav_24_bit`, `wav_float`
- ran, but gave nothing: `noise`, `silence`
- refused: `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
  - `audio.speech_to_text (crisperwhisper) takes mono audio at 16000 Hz; this has 1 channel at 44100 Hz. Before it, use signal.resample with target_rate=16000`: `rate_44100`, `rate_48000`, `rate_8000`
  - `audio.speech_to_text (crisperwhisper) takes mono audio at 16000 Hz; this has 6 channels at 16000 Hz. Before it, use signal.channels with op="mean", or op="select" if each channel holds one speaker`: `six_channels`, `stereo`
  - `crisperwhisper needs at least 0.025 s of audio, got 0.02 s`: `very_short`

**`qwen-asr`** with `Qwen/Qwen3-ASR-1.7B`, on a GPU (NVIDIA H100 80GB HBM3), senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: `child_1`, `child_2`, `child_3`, `read_sentence_1`, `two_speakers`
- ran, but gave nothing: `clean`, `clipping`, `echo`, `flac`, `low_level`, `mp3`, `noise`, `ogg`, `silence`, `very_short`, `wav_24_bit`, `wav_float`
- refused: `distant`, `long`, `meeting`, `radio_noise`, `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`
  - `the transcript was cut off at 512 tokens; raise max_new_tokens`: `distant`
  - `qwen-asr takes at most 120 s of audio, got 300 s; segment the audio first (for example by voice activity detection) and give each segment its span`: `long`
  - `audio.speech_to_text (qwen-asr) takes mono audio at 16000 Hz; this has 1 channel at 44100 Hz. Before it, use signal.resample with target_rate=16000`: `rate_44100`, `rate_48000`, `rate_8000`
  - `audio.speech_to_text (qwen-asr) takes mono audio at 16000 Hz; this has 6 channels at 16000 Hz. Before it, use signal.channels with op="mean", or op="select" if each channel holds one speaker`: `six_channels`, `stereo`

**`qwen-asr`** with `drivendata/pasketti-word`, on a GPU (NVIDIA H100 80GB HBM3), senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: `child_1`, `child_2`, `child_3`, `clean`, `clipping`, `distant`, `flac`, `noise`, `read_sentence_1`, `silence`, `very_short`, `wav_24_bit`, `wav_float`
- refused: `echo`, `long`, `low_level`, `meeting`, `mp3`, `ogg`, `radio_noise`, `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `two_speakers`
  - `the transcript was cut off at 512 tokens; raise max_new_tokens`: `echo`, `low_level`, `mp3`, `ogg`, `two_speakers`
  - `qwen-asr takes at most 120 s of audio, got 300 s; segment the audio first (for example by voice activity detection) and give each segment its span`: `long`
  - `audio.speech_to_text (qwen-asr) takes mono audio at 16000 Hz; this has 1 channel at 44100 Hz. Before it, use signal.resample with target_rate=16000`: `rate_44100`, `rate_48000`, `rate_8000`
  - `audio.speech_to_text (qwen-asr) takes mono audio at 16000 Hz; this has 6 channels at 16000 Hz. Before it, use signal.channels with op="mean", or op="select" if each channel holds one speaker`: `six_channels`, `stereo`

**`canary-qwen`** with `nvidia/canary-qwen-2.5b`, on a GPU (NVIDIA H100 80GB HBM3), senselab 8f7b382af908, 2026-12-28.

- ran: `child_1`, `child_2`, `child_3`, `clean`, `clipping`, `distant`, `flac`, `mp3`, `noise`, `ogg`, `read_sentence_1`, `wav_24_bit`, `wav_float`
- ran, but gave nothing: `echo`, `silence`
- refused: `long`, `low_level`, `meeting`, `radio_noise`, `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `two_speakers`, `very_short`
  - `canary-qwen takes at most 40 s of audio, got 300 s; cut it first`: `long`
  - `the transcript was cut off at 512 tokens; raise max_new_tokens or shorten the audio`: `low_level`, `two_speakers`
  - `audio.speech_to_text (canary-qwen) takes mono audio at 16000 Hz; this has 1 channel at 44100 Hz. Before it, use signal.resample with target_rate=16000`: `rate_44100`, `rate_48000`, `rate_8000`
  - `audio.speech_to_text (canary-qwen) takes mono audio at 16000 Hz; this has 6 channels at 16000 Hz. Before it, use signal.channels with op="mean", or op="select" if each channel holds one speaker`: `six_channels`, `stereo`
  - `canary-qwen needs at least 0.08 s of audio, got 0.02 s`: `very_short`

<a id="runs-audio-align"></a>

### [`audio.align`](tasks/audio.align.html)

**`qwen-aligner`** with `Qwen/Qwen3-ForcedAligner-0.6B`, on a GPU (NVIDIA H100 80GB HBM3), senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: `radio_noise`, `read_sentence_1`
- refused: `child_1`, `child_2`, `child_3`, `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `silence`, `two_speakers`, `wav_24_bit`, `wav_float`
  - `qwen-aligner aligns one language, and this recording's could not be told: the speech ... pelines.<name>.language' of its run config, for the whole run), or cut the recording where the language changes`: `clean`, `clipping`, `distant`, `echo`, `flac`, `low_level`, `mp3`, `noise`, `ogg`, `silence`, `two_speakers`, `wav_24_bit`, `wav_float`
  - `qwen-aligner places at most 180 s of audio in a segment, got 300 s; segment the audio first (for example by voice activity detection) and give each segment its span`: `long`
- not tried: `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
- no input from [`audio.speech_to_text`](tasks/audio.speech_to_text.html): `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
- made by another tool: `transcript` from [`audio.speech_to_text`](tasks/audio.speech_to_text.html) with `openai/whisper-large-v3-turbo`
- The recordings made by senselab have no words, and the transcript is what Whisper heard in them, such as a single syllable or a full stop. A refusal of such a transcript says nothing about speech. The aligners also refuse what is longer than they take at once.

**`mms`** with `facebook/mms-1b-all`, on a GPU (NVIDIA H100 80GB HBM3), senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: `read_sentence_1`
- refused: `child_1`, `child_2`, `child_3`, `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `silence`, `two_speakers`, `wav_24_bit`, `wav_float`
  - `mms aligns one language, and this recording's could not be told: the speech recognition was not ... me>.language' of its run config, for the whole run), or cut the recording where the language changes`: `clean`, `clipping`, `distant`, `echo`, `flac`, `low_level`, `mp3`, `noise`, `ogg`, `silence`, `two_speakers`, `wav_24_bit`, `wav_float`
  - `mms takes language ['ar', 'ca', 'cs', 'da', 'de', 'el', 'en', 'es', 'fa', 'fi', 'fr', 'he', ... wrongly (a packaged pipeline has it as 'pipelines.<name>.language' of its run config, for the whole run)`: `long`
- not tried: `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
- no input from [`audio.speech_to_text`](tasks/audio.speech_to_text.html): `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
- made by another tool: `transcript` from [`audio.speech_to_text`](tasks/audio.speech_to_text.html) with `openai/whisper-large-v3-turbo`
- The recordings made by senselab have no words, and the transcript is what Whisper heard in them, such as a single syllable or a full stop. A refusal of such a transcript says nothing about speech. The aligners also refuse what is longer than they take at once.

**`pasketti-phonetic`** with `drivendata/pasketti-phonetic`, on a GPU (NVIDIA H100 80GB HBM3), senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: `read_sentence_1`
- refused: `child_1`, `child_2`, `child_3`, `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `silence`, `two_speakers`, `wav_24_bit`, `wav_float`
  - `pasketti-phonetic aligns one language, and this recording's could not be told: the speech ... es.<name>.language' of its run config, for the whole run), or cut the recording where the language changes`: `clean`, `clipping`, `distant`, `echo`, `flac`, `low_level`, `mp3`, `noise`, `ogg`, `silence`, `two_speakers`, `wav_24_bit`, `wav_float`
  - `pasketti-phonetic takes language ['en'], and the transcript is in 'ja'; use another aligner, or ... gly (a packaged pipeline has it as 'pipelines.<name>.language' of its run config, for the whole run)`: `long`
- not tried: `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
- no input from [`audio.speech_to_text`](tasks/audio.speech_to_text.html): `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
- made by another tool: `transcript` from [`audio.speech_to_text`](tasks/audio.speech_to_text.html) with `openai/whisper-large-v3-turbo`
- The recordings made by senselab have no words, and the transcript is what Whisper heard in them, such as a single syllable or a full stop. A refusal of such a transcript says nothing about speech. The aligners also refuse what is longer than they take at once.

<a id="runs-audio-diarize"></a>

### [`audio.diarize`](tasks/audio.diarize.html)

**`pyannote`** with `pyannote/speaker-diarization-community-1`, on a GPU (NVIDIA H100 80GB HBM3), senselab 8f7b382af908, 2026-12-28.

- ran: `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `read_sentence_1`, `two_speakers`, `wav_24_bit`, `wav_float`
- ran, but gave nothing: `silence`
- refused: `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
  - `audio.diarize (pyannote) takes mono audio at 16000 Hz; this has 1 channel at 44100 Hz. Before it, use signal.resample with target_rate=16000`: `rate_44100`, `rate_48000`, `rate_8000`
  - `audio.diarize (pyannote) takes mono audio at 16000 Hz; this has 6 channels at 16000 Hz. Before it, use signal.channels with op="mean", or op="select" if each channel holds one speaker`: `six_channels`, `stereo`
  - `pyannote needs at least 0.0619375 s of audio, got 0.02 s`: `very_short`

**`sortformer`** with `nvidia/diar_sortformer_4spk-v1`, on a GPU (NVIDIA H100 80GB HBM3), senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `read_sentence_1`, `two_speakers`, `very_short`, `wav_24_bit`, `wav_float`
- ran, but gave nothing: `silence`
- refused: `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`
  - `audio.diarize (sortformer) takes mono audio at 16000 Hz; this has 1 channel at 44100 Hz. Before it, use signal.resample with target_rate=16000`: `rate_44100`, `rate_48000`, `rate_8000`
  - `audio.diarize (sortformer) takes mono audio at 16000 Hz; this has 6 channels at 16000 Hz. Before it, use signal.channels with op="mean", or op="select" if each channel holds one speaker`: `six_channels`, `stereo`

**`sortformer`** with `nvidia/diar_streaming_sortformer_4spk-v2`: not run yet.

<a id="runs-audio-embeddings"></a>

### [`audio.embeddings`](tasks/audio.embeddings.html)

**`speechbrain`** with `speechbrain/spkrec-ecapa-voxceleb`, on a GPU (NVIDIA H100 80GB HBM3), senselab 8f7b382af908, 2026-12-28.

- ran: `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `read_sentence_1`, `silence`, `two_speakers`, `wav_24_bit`, `wav_float`
- refused: `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
  - `audio.embeddings (speechbrain) takes mono audio at 16000 Hz; this has 1 channel at 44100 Hz. Before it, use signal.resample with target_rate=16000`: `rate_44100`, `rate_48000`, `rate_8000`
  - `audio.embeddings (speechbrain) takes mono audio at 16000 Hz; this has 6 channels at 16000 Hz. Before it, use signal.channels with op="mean", or op="select" if each channel holds one speaker`: `six_channels`, `stereo`
  - `speechbrain needs at least 0.04 s of audio, got 0.02 s`: `very_short`
- ran, without any value of `layer_embeddings`: `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `read_sentence_1`, `silence`, `two_speakers`, `wav_24_bit`, `wav_float`

**`transformers`** with `facebook/wav2vec2-base`, on a GPU (NVIDIA H100 80GB HBM3), senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: `clean`, `clipping`, `distant`, `echo`, `flac`, `low_level`, `mp3`, `noise`, `ogg`, `radio_noise`, `read_sentence_1`, `silence`, `two_speakers`, `wav_24_bit`, `wav_float`
- refused: `long`, `meeting`, `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
  - `the cost is measured to 180 s; split the audio (got 300 s)`: `long`
  - `audio.embeddings (transformers) takes mono audio at 16000 Hz; this has 1 channel at 44100 Hz. Before it, use signal.resample with target_rate=16000`: `rate_44100`, `rate_48000`, `rate_8000`
  - `audio.embeddings (transformers) takes mono audio at 16000 Hz; this has 6 channels at 16000 Hz. Before it, use signal.channels with op="mean", or op="select" if each channel holds one speaker`: `six_channels`, `stereo`
  - `transformers needs at least 0.025 s of audio, got 0.02 s`: `very_short`
- ran, without any value of `layer_embeddings`: `clean`, `clipping`, `distant`, `echo`, `flac`, `low_level`, `mp3`, `noise`, `ogg`, `radio_noise`, `read_sentence_1`, `silence`, `two_speakers`, `wav_24_bit`, `wav_float`

**`transformers`** with `openai/whisper-large-v3`, on a GPU (NVIDIA H100 80GB HBM3), senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `read_sentence_1`, `silence`, `two_speakers`, `wav_24_bit`, `wav_float`
- refused: `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
  - `audio.embeddings (transformers) takes mono audio at 16000 Hz; this has 1 channel at 44100 Hz. Before it, use signal.resample with target_rate=16000`: `rate_44100`, `rate_48000`, `rate_8000`
  - `audio.embeddings (transformers) takes mono audio at 16000 Hz; this has 6 channels at 16000 Hz. Before it, use signal.channels with op="mean", or op="select" if each channel holds one speaker`: `six_channels`, `stereo`
  - `transformers needs at least 0.025 s of audio, got 0.02 s`: `very_short`
- ran, without any value of `layer_embeddings`: `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `read_sentence_1`, `silence`, `two_speakers`, `wav_24_bit`, `wav_float`

<a id="runs-audio-classify"></a>

### [`audio.classify`](tasks/audio.classify.html)

**`transformers`** with `MIT/ast-finetuned-audioset-10-10-0.4593`, on a GPU (NVIDIA H100 80GB HBM3), senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: `child_1`, `child_2`, `child_3`, `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `read_sentence_1`, `silence`, `two_speakers`, `wav_24_bit`, `wav_float`
- refused: `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
  - `audio.classify (transformers) takes mono audio at 16000 Hz; this has 1 channel at 44100 Hz. Before it, use signal.resample with target_rate=16000`: `rate_44100`, `rate_48000`, `rate_8000`
  - `audio.classify (transformers) takes mono audio at 16000 Hz; this has 6 channels at 16000 Hz. Before it, use signal.channels with op="mean", or op="select" if each channel holds one speaker`: `six_channels`, `stereo`
  - `transformers needs at least 0.025 s of audio, got 0.02 s`: `very_short`

**`transformers`** with `superb/wav2vec2-base-superb-er`, on a GPU (NVIDIA H100 80GB HBM3), senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: `child_1`, `child_2`, `child_3`, `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `read_sentence_1`, `silence`, `two_speakers`, `wav_24_bit`, `wav_float`
- refused: `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
  - `audio.classify (transformers) takes mono audio at 16000 Hz; this has 1 channel at 44100 Hz. Before it, use signal.resample with target_rate=16000`: `rate_44100`, `rate_48000`, `rate_8000`
  - `audio.classify (transformers) takes mono audio at 16000 Hz; this has 6 channels at 16000 Hz. Before it, use signal.channels with op="mean", or op="select" if each channel holds one speaker`: `six_channels`, `stereo`
  - `transformers needs at least 0.025 s of audio, got 0.02 s`: `very_short`

**`yamnet`** with `jh4574/yamnet`, on the CPU, senselab 8f7b382af908, 2026-12-28.

- ran: `child_1`, `child_2`, `child_3`, `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `read_sentence_1`, `silence`, `two_speakers`, `very_short`, `wav_24_bit`, `wav_float`
- refused: `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`
  - `audio.classify (yamnet) takes mono audio at 16000 Hz; this has 1 channel at 44100 Hz. Before it, use signal.resample with target_rate=16000`: `rate_44100`, `rate_48000`, `rate_8000`
  - `audio.classify (yamnet) takes mono audio at 16000 Hz; this has 6 channels at 16000 Hz. Before it, use signal.channels with op="mean", or op="select" if each channel holds one speaker`: `six_channels`, `stereo`

<a id="runs-labels-membership"></a>

### [`labels.membership`](tasks/labels.membership.html)

**`numpy`**, on the CPU, senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: `child_1`, `child_2`, `child_3`, `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `read_sentence_1`, `silence`, `two_speakers`, `wav_24_bit`, `wav_float`
- not tried: `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
- no input from [`audio.classify`](tasks/audio.classify.html): `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
- made by another tool: `scores` from [`audio.classify`](tasks/audio.classify.html) with `MIT/ast-finetuned-audioset-10-10-0.4593`

<a id="runs-audio-speaker-enrollment"></a>

### [`audio.speaker_enrollment`](tasks/audio.speaker_enrollment.html)

**`numpy`**, on the CPU, senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `read_sentence_1`, `silence`, `two_speakers`, `wav_24_bit`, `wav_float`
- not tried: `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
- no input from [`audio.embeddings`](tasks/audio.embeddings.html): `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
- made by another tool: `embeddings` from [`audio.embeddings`](tasks/audio.embeddings.html) with `speechbrain/spkrec-ecapa-voxceleb`

<a id="runs-audio-speaker-similarity"></a>

### [`audio.speaker_similarity`](tasks/audio.speaker_similarity.html)

**`numpy`**, on the CPU, senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `read_sentence_1`, `silence`, `two_speakers`, `wav_24_bit`, `wav_float`
- not tried: `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
- no input from [`audio.embeddings`](tasks/audio.embeddings.html): `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
- made by another tool: `left` from [`audio.embeddings`](tasks/audio.embeddings.html) with `speechbrain/spkrec-ecapa-voxceleb`; `right` from [`audio.embeddings`](tasks/audio.embeddings.html) with `speechbrain/spkrec-ecapa-voxceleb`

<a id="runs-audio-embedding-mean"></a>

### [`audio.embedding_mean`](tasks/audio.embedding_mean.html)

**`numpy`**, on the CPU, senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `read_sentence_1`, `silence`, `two_speakers`, `wav_24_bit`, `wav_float`
- not tried: `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
- no input from [`audio.embeddings`](tasks/audio.embeddings.html): `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
- made by another tool: `embeddings` from [`audio.embeddings`](tasks/audio.embeddings.html) with `speechbrain/spkrec-ecapa-voxceleb`

<a id="runs-audio-embedding-centre"></a>

### [`audio.embedding_centre`](tasks/audio.embedding_centre.html)

**`numpy`**, on the CPU, senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `read_sentence_1`, `silence`, `two_speakers`, `wav_24_bit`, `wav_float`
- refused: `clean`
  - `the embedding is the centre, so it has no direction from the centre`: `clean`
- not tried: `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
- no input from [`audio.embeddings`](tasks/audio.embeddings.html): `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
- made by another tool: `embedding` from [`audio.embeddings`](tasks/audio.embeddings.html) with `speechbrain/spkrec-ecapa-voxceleb`; `centre` from [`audio.embeddings`](tasks/audio.embeddings.html) with `speechbrain/spkrec-ecapa-voxceleb`

<a id="runs-audio-enhance"></a>

### [`audio.enhance`](tasks/audio.enhance.html)

**`sepformer`** with `speechbrain/sepformer-wham16k-enhancement`, on a GPU (NVIDIA H100 80GB HBM3), senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: `child_1`, `child_2`, `child_3`, `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `read_sentence_1`, `silence`, `two_speakers`, `very_short`, `wav_24_bit`, `wav_float`
- refused: `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`
  - `audio.enhance (sepformer) takes mono audio at 16000 Hz; this has 1 channel at 44100 Hz. Before it, use signal.resample with target_rate=16000`: `rate_44100`, `rate_48000`, `rate_8000`
  - `audio.enhance (sepformer) takes mono audio at 16000 Hz; this has 6 channels at 16000 Hz. Before it, use signal.channels with op="mean", or op="select" if each channel holds one speaker`: `six_channels`, `stereo`
- an output to look at, for value outside range: `radio_noise`

**`clearvoice`** with `alibabasglab/FRCRN_SE_16K`: not run yet.

<a id="runs-audio-separate"></a>

### [`audio.separate`](tasks/audio.separate.html)

**`clearvoice`** with `alibabasglab/MossFormer2_SS_16K`: not run yet.

<a id="runs-audio-scene-quality"></a>

### [`audio.scene_quality`](tasks/audio.scene_quality.html)

**`brouhaha`** with `pyannote/brouhaha`, on a GPU (NVIDIA H100 80GB HBM3), senselab 8f7b382af908, 2026-12-28.

- ran: `child_1`, `child_2`, `child_3`, `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `read_sentence_1`, `silence`, `two_speakers`, `wav_24_bit`, `wav_float`
- refused: `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
  - `audio.scene_quality (brouhaha) takes mono audio at 16000 Hz; this has 1 channel at 44100 Hz. Before it, use signal.resample with target_rate=16000`: `rate_44100`, `rate_48000`, `rate_8000`
  - `audio.scene_quality (brouhaha) takes mono audio at 16000 Hz; this has 6 channels at 16000 Hz. Before it, use signal.channels with op="mean", or op="select" if each channel holds one speaker`: `six_channels`, `stereo`
  - `brouhaha needs at least 0.0619375 s of audio, got 0.02 s`: `very_short`

<a id="runs-audio-speech-probability"></a>

### [`audio.speech_probability`](tasks/audio.speech_probability.html)

**`silero`** with `https://raw.githubusercontent.com/snakers4/silero-vad/63d4a2a7bfce8cd9bb39ed8fa0afcb5236d73e01/src/silero_vad/data/silero_vad.onnx`: not run yet.

<a id="runs-text-pii-spans"></a>

### [`text.pii_spans`](tasks/text.pii_spans.html)

**`vllm`** with `google/gemma-4-31B-it-qat-w4a16-ct`, on a GPU (NVIDIA H100 80GB HBM3), senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: `invented_person`
- ran, but gave nothing: `blank`, `chinese`, `emoji`, `empty`, `icelandic`, `one_word`, `sentence`
- refused: `long`
  - `HTTP 400: Bad Request: This model's maximum context length is 8192 tokens. However, you ... educe the length of the input prompt or the number of requested output tokens. (parameter=input_tokens, valu`: `long`

**`transformers`** with `google/gemma-4-31B-it-qat-w4a16-ct`, on a GPU (NVIDIA H100 80GB HBM3), senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: `invented_person`
- ran, but gave nothing: `blank`, `chinese`, `emoji`, `empty`, `icelandic`, `one_word`, `sentence`
- ran out of GPU memory: `long`
  - `CUDA out of memory. Tried to allocate 928.00 MiB. GPU 0 has a total capacity of 79.19 GiB of ... mentation for Memory Management (https://pytorch.org/docs/stable/notes/cuda.html#environment-variables)`: `long`

**`clairic`** with `Cloudflare/clairic`, on a GPU (NVIDIA H100 80GB HBM3), senselab 1e0306ef67dc, 2026-12-29. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: `invented_person`
- ran, but gave nothing: `blank`, `chinese`, `emoji`, `empty`, `icelandic`, `long`, `one_word`, `sentence`
- a second run gave something else: `invented_person`

**`clairic-flash`** with `Cloudflare/clairic-flash`, on a GPU (NVIDIA H100 80GB HBM3), senselab 1e0306ef67dc, 2026-12-29. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: `invented_person`
- ran, but gave nothing: `blank`, `chinese`, `emoji`, `empty`, `icelandic`, `long`, `one_word`, `sentence`

**`gliner`** with `nvidia/gliner-PII`: not run yet.

<a id="runs-signal-resample"></a>

### [`signal.resample`](tasks/signal.resample.html)

**`numpy-sinc`**, on the CPU, senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: every recording (`child_1`, `child_2`, `child_3`, `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `rate_44100`, `rate_48000`, `rate_8000`, `read_sentence_1`, `silence`, `six_channels`, `stereo`, `two_speakers`, `very_short`, `wav_24_bit`, `wav_float`)
- an output to look at, for value outside range: `radio_noise`

<a id="runs-signal-pad"></a>

### [`signal.pad`](tasks/signal.pad.html)

**`numpy`**: not run yet.

<a id="runs-signal-concatenate"></a>

### [`signal.concatenate`](tasks/signal.concatenate.html)

**`numpy`**: not run yet.

<a id="runs-signal-stack"></a>

### [`signal.stack`](tasks/signal.stack.html)

**`numpy`**: not run yet.

<a id="runs-signal-mix"></a>

### [`signal.mix`](tasks/signal.mix.html)

**`numpy`**: not run yet.

<a id="runs-signal-channels"></a>

### [`signal.channels`](tasks/signal.channels.html)

**`numpy`**, on the CPU, senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: every recording (`child_1`, `child_2`, `child_3`, `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `rate_44100`, `rate_48000`, `rate_8000`, `read_sentence_1`, `silence`, `six_channels`, `stereo`, `two_speakers`, `very_short`, `wav_24_bit`, `wav_float`)
- an output to look at, for value outside range: `radio_noise`

<a id="runs-signal-mask-by-label"></a>

### [`signal.mask_by_label`](tasks/signal.mask_by_label.html)

**`numpy`**, on the CPU, senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `read_sentence_1`, `two_speakers`, `wav_24_bit`, `wav_float`
- refused: `silence`
  - `there is no labelled span to mask by`: `silence`
- not tried: `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
- no input from [`audio.diarize`](tasks/audio.diarize.html): `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
- an output to look at, for value outside range: `radio_noise`
- made by another tool: `spans` from [`audio.diarize`](tasks/audio.diarize.html) with `pyannote/speaker-diarization-community-1`

<a id="runs-signal-filter"></a>

### [`signal.filter`](tasks/signal.filter.html)

**`numpy`**, on the CPU, senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: every recording (`child_1`, `child_2`, `child_3`, `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `rate_44100`, `rate_48000`, `rate_8000`, `read_sentence_1`, `silence`, `six_channels`, `stereo`, `two_speakers`, `very_short`, `wav_24_bit`, `wav_float`)
- an output to look at, for value outside range: `radio_noise`

<a id="runs-signal-group-embeddings"></a>

### [`signal.group_embeddings`](tasks/signal.group_embeddings.html)

**`numpy`**, on the CPU, senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `read_sentence_1`, `silence`, `two_speakers`, `wav_24_bit`, `wav_float`
- not tried: `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
- no input from [`audio.embeddings`](tasks/audio.embeddings.html): `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
- ran, without any value of `second_similarity`: `clean`, `clipping`, `echo`, `flac`, `long`, `low_level`, `mp3`, `ogg`, `two_speakers`, `wav_24_bit`, `wav_float`
- ran, without any value of `similarity`: `distant`, `meeting`, `noise`, `radio_noise`, `read_sentence_1`, `silence`
- ran, without any value of `lowest_similarity`: `distant`, `meeting`, `noise`, `radio_noise`, `read_sentence_1`, `silence`
- made by another tool: `embeddings` from [`audio.embeddings`](tasks/audio.embeddings.html) with `speechbrain/spkrec-ecapa-voxceleb`

<a id="runs-signal-reduce"></a>

### [`signal.reduce`](tasks/signal.reduce.html)

**`numpy`**: not run yet.

<a id="runs-signal-rescale"></a>

### [`signal.rescale`](tasks/signal.rescale.html)

**`numpy`**, on the CPU, senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- tried on made-up values only, on no recording: ran

<a id="runs-signal-crop"></a>

### [`signal.crop`](tasks/signal.crop.html)

**`numpy`**, on the CPU, senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: every recording (`child_1`, `child_2`, `child_3`, `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `rate_44100`, `rate_48000`, `rate_8000`, `read_sentence_1`, `silence`, `six_channels`, `stereo`, `two_speakers`, `very_short`, `wav_24_bit`, `wav_float`)
- an output to look at, for value outside range: `radio_noise`
- made by another tool: `spans` from [`signal.windows`](tasks/signal.windows.html)

**`pyav`**, on the CPU, senselab 8f7b382af908, 2026-12-28.

- ran: every recording (`clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `one_person`, `phone`, `small_frames`, `uneven_rate`)
- made by another tool: `spans` from [`signal.windows`](tasks/signal.windows.html)

<a id="runs-signal-place"></a>

### [`signal.place`](tasks/signal.place.html)

**`numpy`**, on the CPU, senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- tried on made-up values only, on no recording: ran

<a id="runs-signal-merge-windows"></a>

### [`signal.merge_windows`](tasks/signal.merge_windows.html)

**`numpy`**, on the CPU, senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- tried on made-up values only, on no recording: ran

<a id="runs-signal-envelope"></a>

### [`signal.envelope`](tasks/signal.envelope.html)

**`numpy`**, on the CPU, senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: every recording (`child_1`, `child_2`, `child_3`, `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `rate_44100`, `rate_48000`, `rate_8000`, `read_sentence_1`, `silence`, `six_channels`, `stereo`, `two_speakers`, `very_short`, `wav_24_bit`, `wav_float`)
- an output to look at, for value outside range: `clipping`, `radio_noise`

<a id="runs-signal-windows"></a>

### [`signal.windows`](tasks/signal.windows.html)

**`numpy`**, on the CPU, senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: every recording (`child_1`, `child_2`, `child_3`, `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `rate_44100`, `rate_48000`, `rate_8000`, `read_sentence_1`, `silence`, `six_channels`, `stereo`, `two_speakers`, `very_short`, `wav_24_bit`, `wav_float`)

**`pyav`**, on the CPU, senselab 8f7b382af908, 2026-12-28.

- ran: every recording (`clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `one_person`, `phone`, `small_frames`, `uneven_rate`)

<a id="runs-signal-segment"></a>

### [`signal.segment`](tasks/signal.segment.html)

**`numpy`**: not run yet.

<a id="runs-signal-spectrum"></a>

### [`signal.spectrum`](tasks/signal.spectrum.html)

**`numpy`**, on the CPU, senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: `child_1`, `child_2`, `child_3`, `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `rate_44100`, `rate_48000`, `read_sentence_1`, `silence`, `six_channels`, `stereo`, `two_speakers`, `very_short`, `wav_24_bit`, `wav_float`
- refused: `rate_8000`
  - `bands {'high': (2000.0, 8000.0)} reach past Nyquist 4000.0 Hz at 8000.0 Hz; pass 'bands' that fit this rate`: `rate_8000`
- made by another tool: `spans` from [`signal.windows`](tasks/signal.windows.html)

<a id="runs-signal-spectrogram"></a>

### [`signal.spectrogram`](tasks/signal.spectrogram.html)

**`numpy`**: not run yet.

<a id="runs-signal-mel-filter-bank"></a>

### [`signal.mel_filter_bank`](tasks/signal.mel_filter_bank.html)

**`numpy`**: not run yet.

<a id="runs-signal-above-background"></a>

### [`signal.above_background`](tasks/signal.above_background.html)

**`numpy`**: not run yet.

<a id="runs-signal-activity"></a>

### [`signal.activity`](tasks/signal.activity.html)

**`numpy`**, on the CPU, senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: `child_1`, `child_2`, `child_3`, `clean`, `clipping`, `echo`, `flac`, `long`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `rate_44100`, `rate_48000`, `rate_8000`, `read_sentence_1`, `two_speakers`, `very_short`, `wav_24_bit`, `wav_float`
- ran, but gave nothing: `distant`, `low_level`, `silence`
- refused: `six_channels`, `stereo`
  - `signal.activity reads one channel, the series has 6; take their mean with signal.channels`: `six_channels`, `stereo`
- an output to look at, for value outside range: `radio_noise`
- It is given the level of each recording, and looks for -20 dB of full scale or more. The level of its example is for a track read above its own floor.

<a id="runs-signal-background-level"></a>

### [`signal.background_level`](tasks/signal.background_level.html)

**`numpy`**: not run yet.

<a id="runs-signal-track-movement"></a>

### [`signal.track_movement`](tasks/signal.track_movement.html)

**`numpy`**: not run yet.

<a id="runs-signal-select-rows"></a>

### [`signal.select_rows`](tasks/signal.select_rows.html)

**`numpy`**: not run yet.

<a id="runs-signal-select-embeddings"></a>

### [`signal.select_embeddings`](tasks/signal.select_embeddings.html)

**`numpy`**: not run yet.

<a id="runs-signal-not-requested"></a>

### [`signal.not_requested`](tasks/signal.not_requested.html)

**`numpy`**: not run yet.

<a id="runs-signal-spans"></a>

### [`signal.spans`](tasks/signal.spans.html)

**`numpy`**, on the CPU, senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: every recording (`child_1`, `child_2`, `child_3`, `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `rate_44100`, `rate_48000`, `rate_8000`, `read_sentence_1`, `silence`, `six_channels`, `stereo`, `two_speakers`, `very_short`, `wav_24_bit`, `wav_float`)
- made by another tool: `spans` from [`signal.windows`](tasks/signal.windows.html)

<a id="runs-signal-qc"></a>

### [`signal.qc`](tasks/signal.qc.html)

**`numpy`**, on the CPU, senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: every recording (`child_1`, `child_2`, `child_3`, `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `rate_44100`, `rate_48000`, `rate_8000`, `read_sentence_1`, `silence`, `six_channels`, `stereo`, `two_speakers`, `very_short`, `wav_24_bit`, `wav_float`)

<a id="runs-signal-summarize"></a>

### [`signal.summarize`](tasks/signal.summarize.html)

**`numpy`**, on the CPU, senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: every recording (`child_1`, `child_2`, `child_3`, `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `rate_44100`, `rate_48000`, `rate_8000`, `read_sentence_1`, `silence`, `six_channels`, `stereo`, `two_speakers`, `very_short`, `wav_24_bit`, `wav_float`)
- made by another tool: `measures` from [`signal.qc`](tasks/signal.qc.html)

<a id="runs-signal-changes"></a>

### [`signal.changes`](tasks/signal.changes.html)

**`numpy`**, on the CPU, senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- tried on made-up values only, on no recording: ran

<a id="runs-signal-synchronize"></a>

### [`signal.synchronize`](tasks/signal.synchronize.html)

**`numpy`**, on the CPU, senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: `meeting`, `radio_noise`
- refused: `child_1`, `child_2`, `child_3`, `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `mp3`, `noise`, `ogg`, `rate_44100`, `rate_48000`, `rate_8000`, `read_sentence_1`, `silence`, `six_channels`, `stereo`, `two_speakers`, `very_short`, `wav_24_bit`, `wav_float`
  - `0 windows match in both series within max_offset_s (0.1 s) at a correlation of 0.5 or more with ... ds 2. Widen max_offset_s if the lag is larger, or the signal is too periodic to align by correlation`: `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `mp3`, `noise`, `ogg`, `rate_44100`, `rate_48000`, `rate_8000`, `silence`, `two_speakers`, `wav_24_bit`, `wav_float`
  - `signal.synchronize reads one channel, reference has 6; take their mean with signal.channels`: `six_channels`, `stereo`
  - `320 samples at 16000.0 Hz hold 0 windows of 1.0 s, each 0.1 s from the ends; a drift needs 2`: `very_short`
- It is given each recording twice, as its two series, in windows of 1 s, since the recordings are short. It refuses a sound that repeats, as a voice does within a window, because several lags fit it equally well; one with several channels; and one too short for two windows.

<a id="runs-signal-synchrony"></a>

### [`signal.synchrony`](tasks/signal.synchrony.html)

**`numpy`**: not run yet.

<a id="runs-signal-impute"></a>

### [`signal.impute`](tasks/signal.impute.html)

**`numpy`**, on the CPU, senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: every recording (`child_1`, `child_2`, `child_3`, `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `rate_44100`, `rate_48000`, `rate_8000`, `read_sentence_1`, `silence`, `six_channels`, `stereo`, `two_speakers`, `very_short`, `wav_24_bit`, `wav_float`)
- an output to look at, for value outside range: `radio_noise`
- made by another tool: `gaps` from [`signal.qc`](tasks/signal.qc.html)

<a id="runs-signal-regularize"></a>

### [`signal.regularize`](tasks/signal.regularize.html)

**`numpy`**, on the CPU, senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- tried on made-up values only, on no recording: ran

<a id="runs-signal-detect-peaks"></a>

### [`signal.detect_peaks`](tasks/signal.detect_peaks.html)

**`numpy`**: left out, as it reads an electrocardiogram or an accelerometer, and no recording here has either.

<a id="runs-signal-event-rhythm"></a>

### [`signal.event_rhythm`](tasks/signal.event_rhythm.html)

**`numpy`**: not run yet.

<a id="runs-signal-loudness"></a>

### [`signal.loudness`](tasks/signal.loudness.html)

**`numpy`**: not run yet.

<a id="runs-metrics-wer"></a>

### [`metrics.wer`](tasks/metrics.wer.html)

**`numpy-wer`**, on the CPU, senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: `clean`, `clipping`, `flac`, `mp3`, `noise`, `ogg`, `read_sentence_1`, `silence`, `wav_24_bit`, `wav_float`
- refused: `child_1`, `child_2`, `child_3`, `echo`, `low_level`, `two_speakers`
  - `the reference has no words to score against`: `echo`, `low_level`, `two_speakers`
- not tried: `distant`, `long`, `meeting`, `radio_noise`, `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
- no input from [`audio.speech_to_text`](tasks/audio.speech_to_text.html): `distant`, `long`, `meeting`, `radio_noise`, `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
- made by another tool: `reference` from [`audio.speech_to_text`](tasks/audio.speech_to_text.html) with `openai/whisper-large-v3-turbo`; `hypothesis` from [`audio.speech_to_text`](tasks/audio.speech_to_text.html) with `Qwen/Qwen3-ASR-1.7B`

<a id="runs-metrics-mer"></a>

### [`metrics.mer`](tasks/metrics.mer.html)

**`numpy-mer`**: not run yet.

<a id="runs-metrics-wil"></a>

### [`metrics.wil`](tasks/metrics.wil.html)

**`numpy-wil`**: not run yet.

<a id="runs-metrics-wip"></a>

### [`metrics.wip`](tasks/metrics.wip.html)

**`numpy-wip`**: not run yet.

<a id="runs-metrics-cer"></a>

### [`metrics.cer`](tasks/metrics.cer.html)

**`numpy-cer`**: not run yet.

<a id="runs-metrics-der"></a>

### [`metrics.der`](tasks/metrics.der.html)

**`numpy-der`**, on the CPU, senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `read_sentence_1`, `two_speakers`, `wav_24_bit`, `wav_float`
- refused: `silence`
  - `the reference has no scored speech`: `silence`
- not tried: `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
- no input from [`audio.diarize`](tasks/audio.diarize.html): `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
- made by another tool: `reference` from [`audio.diarize`](tasks/audio.diarize.html) with `pyannote/speaker-diarization-community-1`; `hypothesis` from [`audio.diarize`](tasks/audio.diarize.html) with `nvidia/diar_sortformer_4spk-v1`

<a id="runs-metrics-eer"></a>

### [`metrics.eer`](tasks/metrics.eer.html)

**`numpy-eer`**, on the CPU, senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- tried on made-up values only, on no recording: ran

<a id="runs-metrics-span-f1"></a>

### [`metrics.span_f1`](tasks/metrics.span_f1.html)

**`numpy-span-f1`**, on the CPU, senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: `blank`, `chinese`, `emoji`, `empty`, `icelandic`, `invented_person`, `one_word`, `sentence`
- not tried: `long`
- no input from [`text.pii_spans`](tasks/text.pii_spans.html): `long`
- made by another tool: `reference` from [`text.classify`](tasks/text.classify.html) with `cardiffnlp/twitter-roberta-base-sentiment-latest`; `hypothesis` from [`text.pii_spans`](tasks/text.pii_spans.html) with `google/gemma-4-31B-it-qat-w4a16-ct`

<a id="runs-metrics-interval-detection"></a>

### [`metrics.interval_detection`](tasks/metrics.interval_detection.html)

**`numpy-interval-detection`**, on the CPU, senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `read_sentence_1`, `silence`, `two_speakers`, `wav_24_bit`, `wav_float`
- not tried: `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
- no input from [`audio.diarize`](tasks/audio.diarize.html): `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
- made by another tool: `reference` from [`audio.diarize`](tasks/audio.diarize.html) with `pyannote/speaker-diarization-community-1`; `hypothesis` from [`audio.diarize`](tasks/audio.diarize.html) with `nvidia/diar_sortformer_4spk-v1`

<a id="runs-metrics-event-detection"></a>

### [`metrics.event_detection`](tasks/metrics.event_detection.html)

**`numpy-event-detection`**, on the CPU, senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- tried on made-up values only, on no recording: ran

<a id="runs-metrics-box-detection"></a>

### [`metrics.box_detection`](tasks/metrics.box_detection.html)

**`numpy-box-detection`**: not run yet.

<a id="runs-metrics-pose-similarity"></a>

### [`metrics.pose_similarity`](tasks/metrics.pose_similarity.html)

**`numpy-pose-similarity`**: not run yet.

<a id="runs-metrics-tracking"></a>

### [`metrics.tracking`](tasks/metrics.tracking.html)

**`numpy-tracking`**: not run yet.

<a id="runs-metrics-resample-error"></a>

### [`metrics.resample_error`](tasks/metrics.resample_error.html)

**`numpy-resample-error`**, on the CPU, senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: `child_1`, `child_2`, `child_3`, `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `rate_44100`, `rate_48000`, `rate_8000`, `read_sentence_1`, `six_channels`, `stereo`, `two_speakers`, `very_short`, `wav_24_bit`, `wav_float`
- refused: `silence`
  - `the reference is silent, so a relative error is undefined`: `silence`
- made by another tool: `hypothesis` from [`signal.filter`](tasks/signal.filter.html)

<a id="runs-metrics-cca"></a>

### [`metrics.cca`](tasks/metrics.cca.html)

**`numpy-cca`**: left out, as it compares many recordings at once, and each call here has one.

<a id="runs-metrics-cka"></a>

### [`metrics.cka`](tasks/metrics.cka.html)

**`numpy-cka`**: left out, as it compares many recordings at once, and each call here has one.

<a id="runs-metrics-asr-agreement"></a>

### [`metrics.asr_agreement`](tasks/metrics.asr_agreement.html)

**`numpy-asr-agreement`**, on the CPU, senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: `clean`, `clipping`, `echo`, `flac`, `low_level`, `mp3`, `noise`, `ogg`, `read_sentence_1`, `silence`, `two_speakers`, `wav_24_bit`, `wav_float`
- not tried: `distant`, `long`, `meeting`, `radio_noise`, `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
- no input from [`audio.speech_to_text`](tasks/audio.speech_to_text.html): `distant`, `long`, `meeting`, `radio_noise`, `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
- ran, without any value of `by_span`: `clean`, `clipping`, `echo`, `flac`, `low_level`, `mp3`, `noise`, `ogg`, `read_sentence_1`, `silence`, `two_speakers`, `wav_24_bit`, `wav_float`
- ran, without any value of `inter_system_wer`: `clean`, `clipping`, `echo`, `flac`, `low_level`, `mp3`, `noise`, `ogg`, `silence`, `two_speakers`, `wav_24_bit`, `wav_float`
- ran, without any value of `inter_system_disagreement`: `echo`, `low_level`, `two_speakers`
- ran, without any value of `mean_confidence`: `echo`, `low_level`, `noise`, `read_sentence_1`, `silence`, `two_speakers`
- ran, without any value of `min_confidence`: `echo`, `low_level`, `noise`, `read_sentence_1`, `silence`, `two_speakers`
- ran, without any value of `low_confidence_fraction`: `echo`, `low_level`, `noise`, `read_sentence_1`, `silence`, `two_speakers`
- made by another tool: `primary` from [`audio.speech_to_text`](tasks/audio.speech_to_text.html) with `openai/whisper-large-v3-turbo`; `secondary` from [`audio.speech_to_text`](tasks/audio.speech_to_text.html) with `Qwen/Qwen3-ASR-1.7B`; `spans` from [`audio.diarize`](tasks/audio.diarize.html) with `pyannote/speaker-diarization-community-1`

<a id="runs-metrics-expected-words"></a>

### [`metrics.expected_words`](tasks/metrics.expected_words.html)

**`numpy`**: not run yet.

<a id="runs-audio-speaker-roles"></a>

### [`audio.speaker_roles`](tasks/audio.speaker_roles.html)

**`whisper-child-adult`** with `AlexXu811/whisper-child-adult`: not run yet.

**`vtc`** with `coml/VTC-2`: left out, as the authors of coml/VTC-2 state no license for it.

<a id="runs-audio-voice-features"></a>

### [`audio.voice_features`](tasks/audio.voice_features.html)

**`praat`**, on the CPU, senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: `child_1`, `child_2`, `child_3`, `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `read_sentence_1`, `silence`, `two_speakers`, `wav_24_bit`, `wav_float`
- refused: `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
  - `audio.voice_features (praat) takes mono audio at 16000 Hz; this has 1 channel at 44100 Hz. Before it, use signal.resample with target_rate=16000`: `rate_44100`, `rate_48000`, `rate_8000`
  - `audio.voice_features (praat) takes mono audio at 16000 Hz; this has 6 channels at 16000 Hz. Before it, use signal.channels with op="mean", or op="select" if each channel holds one speaker`: `six_channels`, `stereo`
  - `praat needs at least 0.06 s of audio, got 0.02 s`: `very_short`
- ran, without any value of `tracks`: `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `read_sentence_1`, `silence`, `two_speakers`, `wav_24_bit`, `wav_float`
- ran, without any value of `pitch_floor`: `silence`
- ran, without any value of `pitch_ceiling`: `silence`
- ran, without any value of `pitch_frames`: `silence`
- ran, without any value of `pitch_frames_outside_range`: `silence`
- ran, without any value of `pitch_range_fell_back`: `silence`
- ran, without any value of `pitch_range_from_fcpe`: `silence`
- ran, without any value of `mean_f0_hertz`: `silence`
- ran, without any value of `std_f0_hertz`: `silence`
- ran, without any value of `mean_intensity_db`: `silence`
- ran, without any value of `std_intensity_db`: `silence`
- ran, without any value of `range_ratio_intensity_db`: `silence`
- ran, without any value of `mean_hnr_db`: `silence`
- ran, without any value of `std_hnr_db`: `silence`
- ran, without any value of `spectral_slope`: `silence`
- ran, without any value of `spectral_tilt`: `silence`
- ran, without any value of `mean_f1_loc`: `silence`
- ran, without any value of `std_f1_loc`: `silence`
- ran, without any value of `mean_b1_loc`: `silence`
- ran, without any value of `std_b1_loc`: `silence`
- ran, without any value of `mean_f2_loc`: `silence`
- ran, without any value of `std_f2_loc`: `silence`
- ran, without any value of `mean_b2_loc`: `silence`
- ran, without any value of `std_b2_loc`: `silence`
- ran, without any value of `spectral_gravity`: `silence`
- ran, without any value of `spectral_std_dev`: `silence`
- ran, without any value of `spectral_skewness`: `silence`
- ran, without any value of `spectral_kurtosis`: `silence`
- ran, without any value of `local_jitter`: `silence`
- ran, without any value of `localabsolute_jitter`: `silence`
- ran, without any value of `rap_jitter`: `silence`
- ran, without any value of `ppq5_jitter`: `silence`
- ran, without any value of `ddp_jitter`: `silence`
- ran, without any value of `local_shimmer`: `silence`
- ran, without any value of `localDB_shimmer`: `silence`
- ran, without any value of `apq3_shimmer`: `silence`
- ran, without any value of `apq5_shimmer`: `silence`
- ran, without any value of `apq11_shimmer`: `silence`
- ran, without any value of `dda_shimmer`: `silence`

**`opensmile`**, on the CPU, senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: `child_1`, `child_2`, `child_3`, `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `rate_44100`, `rate_48000`, `rate_8000`, `read_sentence_1`, `silence`, `two_speakers`, `wav_24_bit`, `wav_float`
- refused: `six_channels`, `stereo`, `very_short`
  - `audio.voice_features (opensmile) takes mono audio; this has 6 channels at 16000 Hz. Before it, use signal.channels with op="mean", or op="select" if each channel holds one speaker`: `six_channels`, `stereo`
  - `opensmile needs at least 0.06 s of audio, got 0.02 s`: `very_short`
- ran, without any value of `tracks`: `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `rate_44100`, `rate_48000`, `rate_8000`, `read_sentence_1`, `silence`, `two_speakers`, `wav_24_bit`, `wav_float`

<a id="runs-audio-vocal-affect"></a>

### [`audio.vocal_affect`](tasks/audio.vocal_affect.html)

**`transformers`** with `3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes`: not run yet.

<a id="runs-audio-word-consensus"></a>

### [`audio.word_consensus`](tasks/audio.word_consensus.html)

**`numpy`**: not run yet.

<a id="runs-audio-redact"></a>

### [`audio.redact`](tasks/audio.redact.html)

**`numpy`**, on the CPU, senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: `child_1`, `child_2`, `child_3`, `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `read_sentence_1`, `silence`, `two_speakers`, `wav_24_bit`, `wav_float`
- not tried: `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
- no input from [`audio.speech_to_text`](tasks/audio.speech_to_text.html): `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
- an output to look at, for value outside range: `radio_noise`
- made by another tool: `spans` from [`text.pii_spans`](tasks/text.pii_spans.html) with `google/gemma-4-31B-it-qat-w4a16-ct`; `transcript` from [`audio.speech_to_text`](tasks/audio.speech_to_text.html) with `openai/whisper-large-v3-turbo`

<a id="runs-audio-augment"></a>

### [`audio.augment`](tasks/audio.augment.html)

**`numpy`**: not run yet.

<a id="runs-audio-reverberate"></a>

### [`audio.reverberate`](tasks/audio.reverberate.html)

**`numpy`**: not run yet.

<a id="runs-audio-mask-spans"></a>

### [`audio.mask_spans`](tasks/audio.mask_spans.html)

**`numpy`**: not run yet.

<a id="runs-audio-unwritten-speech"></a>

### [`audio.unwritten_speech`](tasks/audio.unwritten_speech.html)

**`numpy`**: not run yet.

<a id="runs-audio-backchannels"></a>

### [`audio.backchannels`](tasks/audio.backchannels.html)

**`numpy`**, on the CPU, senselab 8f7b382af908, 2026-12-28. **It ran, but gave nothing on any recording.** **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran, but gave nothing: `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `read_sentence_1`, `silence`, `two_speakers`, `wav_24_bit`, `wav_float`
- not tried: `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
- no input from [`audio.diarize`](tasks/audio.diarize.html): `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
- made by another tool: `ipus` from [`audio.diarize`](tasks/audio.diarize.html) with `pyannote/speaker-diarization-community-1`; `turns` from [`audio.diarize`](tasks/audio.diarize.html) with `pyannote/speaker-diarization-community-1`

<a id="runs-audio-turn-taking"></a>

### [`audio.turn_taking`](tasks/audio.turn_taking.html)

**`maai`** with `maai-kyoto/vap_en_kyoto`: left out, as the authors of https://dl.fbaipublicfiles.com/librilight/CPC_checkpoints/60k_epoch4-d0f474de.pt state no license for it.

<a id="runs-audio-turn-taking-events"></a>

### [`audio.turn_taking_events`](tasks/audio.turn_taking_events.html)

**`numpy`**: left out, as one of its inputs is made by audio.turn_taking, and the authors of https://dl.fbaipublicfiles.com/librilight/CPC_checkpoints/60k_epoch4-d0f474de.pt state no license for it.

<a id="runs-multimodal-demux"></a>

### [`multimodal.demux`](tasks/multimodal.demux.html)

**`pyav`**, on the CPU, senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `nobody`, `one_frame`, `one_person`, `phone`, `small_frames`, `uneven_rate`
- absent: `meeting_room`, `no_sound`
  - `no-audio`: `no_sound`
- an output to look at, for value outside range: `one_person`

<a id="runs-video-standardize"></a>

### [`video.standardize`](tasks/video.standardize.html)

**`libx264`**, on the CPU, senselab 8f7b382af908, 2026-12-28.

- ran: every recording (`clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `one_person`, `phone`, `small_frames`, `uneven_rate`)

**`nvenc`**, on a GPU (NVIDIA L40S), senselab 8f7b382af908, 2026-12-28.

- ran: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `one_person`, `phone`, `uneven_rate`
- refused: `small_frames`
  - `ffmpeg exited 234 on <path> [out#0/mp4 @ 0x5633e8306ec0] Nothing was written into output file, because at least one of its streams received no packets.`: `small_frames`
- a second run gave something else: `small_frames`
- It makes the smaller copy that is thrown away after use, the one profile it takes.

<a id="runs-video-embeddings"></a>

### [`video.embeddings`](tasks/video.embeddings.html)

**`transformers`** with `facebook/vjepa2-vitl-fpc64-256`, on a GPU (NVIDIA H100 80GB HBM3), senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: `clip`
- refused: `meeting_room`, `nobody`, `one_person`
- absent: `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
  - `too-short`: `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `one_frame`, `phone`, `small_frames`, `uneven_rate`

**`transformers`** with `facebook/vjepa2-vitg-fpc64-256`, on a GPU (NVIDIA H100 80GB HBM3), senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: `clip`
- refused: `meeting_room`, `nobody`, `one_person`
- absent: `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
  - `too-short`: `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `one_frame`, `phone`, `small_frames`, `uneven_rate`

<a id="runs-video-localize-events"></a>

### [`video.localize_events`](tasks/video.localize_events.html)

**`vllm`** with `Qwen/Qwen3-Omni-30B-A3B-Instruct`, on a GPU (NVIDIA H100 80GB HBM3), senselab 8f7b382af908, 2026-12-28. **It ran, but gave nothing on any recording.** **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran, but gave nothing: `clip`, `large_frames`, `no_person`, `one_frame`, `uneven_rate`
- refused: `low_rate_sound`, `nobody`, `one_person`, `phone`, `small_frames`
  - `video.localize_events (vllm) takes mono audio at 16000 Hz; this has 1 channel at 8000 Hz. Before it, use signal.resample with target_rate=16000`: `low_rate_sound`
  - `video.localize_events (vllm) takes mono audio at 16000 Hz; this has 2 channels at 48000 Hz. ...  op="mean", or op="select" if each channel holds one speaker, and signal.resample with target_rate=16000`: `phone`
  - `frames of 64x48 px are below the 56 px side the model reads without upsampling; give a larger video`: `small_frames`
- not tried: `meeting_room`, `no_sound`
- no input from [`multimodal.demux`](tasks/multimodal.demux.html): `meeting_room`, `no_sound`
- made by another tool: `audio` from [`multimodal.demux`](tasks/multimodal.demux.html)
- It is asked for a red square, as in its example. No video made by senselab shows one, so that it finds nothing there is no sign that it can find an event.

**`glimmer`** with `meta-models/Muse-Glimmer-1.5-30B`, on a GPU (NVIDIA H100 80GB HBM3), senselab 8f7b382af908, 2026-12-28. **It ran, but gave nothing on any recording.** **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran, but gave nothing: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- refused: `nobody`, `one_person`
- not tried: `meeting_room`, `no_sound`
- no input from [`multimodal.demux`](tasks/multimodal.demux.html): `meeting_room`, `no_sound`
- made by another tool: `audio` from [`multimodal.demux`](tasks/multimodal.demux.html)
- It is asked for a red square, as in its example. No video made by senselab shows one, so that it finds nothing there is no sign that it can find an event.

<a id="runs-video-sample-frames"></a>

### [`video.sample_frames`](tasks/video.sample_frames.html)

**`pyav`**, on the CPU, senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: every recording (`clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `one_person`, `phone`, `small_frames`, `uneven_rate`)
- ran, without any value of `histogram_distance`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `one_frame`, `one_person`, `phone`, `small_frames`, `uneven_rate`

<a id="runs-video-frame-metrics"></a>

### [`video.frame_metrics`](tasks/video.frame_metrics.html)

**`pyav`**, on the CPU, senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: every recording (`clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `one_person`, `phone`, `small_frames`, `uneven_rate`)
- ran, without any value of `tiles`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `one_person`, `phone`, `small_frames`, `uneven_rate`

<a id="runs-video-describe-scene"></a>

### [`video.describe_scene`](tasks/video.describe_scene.html)

**`transformers`** with `Qwen/Qwen3-VL-4B-Instruct`, on a GPU (NVIDIA H100 80GB HBM3), senselab 8f7b382af908, 2026-12-28.

- ran: every recording (`clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `one_person`, `phone`, `small_frames`, `uneven_rate`)

**`vllm`** with `Qwen/Qwen3-VL-4B-Instruct`, on a GPU (NVIDIA H100 80GB HBM3), senselab 8f7b382af908, 2026-12-28.

- ran: every recording (`clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `one_person`, `phone`, `small_frames`, `uneven_rate`)

<a id="runs-video-tiles"></a>

### [`video.tiles`](tasks/video.tiles.html)

**`opencv`**, on the CPU, senselab 8f7b382af908, 2026-12-28.

- ran: every recording (`clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `one_person`, `phone`, `small_frames`, `uneven_rate`)

<a id="runs-video-face-landmarks"></a>

### [`video.face_landmarks`](tasks/video.face_landmarks.html)

**`mediapipe`** with `litert-community/MediaPipe-FaceLandmarker`, on the CPU, senselab 5be470a8d8dd, 2026-12-29. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: every recording (`clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `one_person`, `phone`, `small_frames`, `uneven_rate`)
- ran, without any value of `head_pitch`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `head_yaw`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `head_roll`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `head_x`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `head_y`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `head_z`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `face_x`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `face_y`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `face_width`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `face_height`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `eye_horizontal`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `eye_vertical`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `mouth_aspect`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `_neutral`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `browDownLeft`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `browDownRight`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `browInnerUp`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `browOuterUpLeft`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `browOuterUpRight`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `cheekPuff`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `cheekSquintLeft`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `cheekSquintRight`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `eyeBlinkLeft`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `eyeBlinkRight`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `eyeLookDownLeft`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `eyeLookDownRight`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `eyeLookInLeft`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `eyeLookInRight`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `eyeLookOutLeft`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `eyeLookOutRight`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `eyeLookUpLeft`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `eyeLookUpRight`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `eyeSquintLeft`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `eyeSquintRight`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `eyeWideLeft`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `eyeWideRight`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `jawForward`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `jawLeft`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `jawOpen`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `jawRight`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `mouthClose`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `mouthDimpleLeft`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `mouthDimpleRight`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `mouthFrownLeft`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `mouthFrownRight`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `mouthFunnel`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `mouthLeft`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `mouthLowerDownLeft`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `mouthLowerDownRight`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `mouthPressLeft`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `mouthPressRight`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `mouthPucker`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `mouthRight`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `mouthRollLower`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `mouthRollUpper`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `mouthShrugLower`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `mouthShrugUpper`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `mouthSmileLeft`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `mouthSmileRight`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `mouthStretchLeft`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `mouthStretchRight`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `mouthUpperUpLeft`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `mouthUpperUpRight`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `noseSneerLeft`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `noseSneerRight`: `clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `motion_energy`: `one_frame`
- made by another tool: `tiles` from [`video.tiles`](tasks/video.tiles.html)

<a id="runs-video-gaze"></a>

### [`video.gaze`](tasks/video.gaze.html)

**`numpy`**: not run yet.

<a id="runs-video-track"></a>

### [`video.track`](tasks/video.track.html)

**`numpy`**: not run yet.

<a id="runs-video-kinematics"></a>

### [`video.kinematics`](tasks/video.kinematics.html)

**`numpy`**: not run yet.

<a id="runs-video-match-boxes"></a>

### [`video.match_boxes`](tasks/video.match_boxes.html)

**`numpy`**: not run yet.

<a id="runs-video-track-people"></a>

### [`video.track_people`](tasks/video.track_people.html)

**`transformers`** with `facebook/sam3`: not run yet.

<a id="runs-video-face-embeddings"></a>

### [`video.face_embeddings`](tasks/video.face_embeddings.html)

**`sface`** with `opencv/face_recognition_sface`, on the CPU, senselab 5be470a8d8dd, 2026-12-29. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: every recording (`clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `one_person`, `phone`, `small_frames`, `uneven_rate`)
- ran, without any value of `vectors`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `face_score`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `face_x`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `face_y`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `face_width`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `face_height`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `face_height_read`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `right_eye_x`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `right_eye_y`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `left_eye_x`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `left_eye_y`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `nose_x`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `nose_y`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `mouth_right_x`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `mouth_right_y`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `mouth_left_x`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `mouth_left_y`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- made by another tool: `tiles` from [`video.tiles`](tasks/video.tiles.html)

<a id="runs-video-face-boxes"></a>

### [`video.face_boxes`](tasks/video.face_boxes.html)

**`metrika`** with `metrika-labs/FaceDetector-medium`: not run yet.

**`mediapipe`** with `litert-community/MediaPipe-FaceDetector-BlazeFace-Full-Range`: not run yet.

**`retinaface`** with `akhaliq/RetinaFace-R50`: left out, as the authors of akhaliq/RetinaFace-R50 state no license for it.

**`yunet`** with `opencv/face_detection_yunet`, on the CPU, senselab 5be470a8d8dd, 2026-12-29. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: every recording (`clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `one_person`, `phone`, `small_frames`, `uneven_rate`)
- ran, without any value of `face_score`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `face_x`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `face_y`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `face_width`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `face_height`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `face_height_read`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `right_eye_x`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `right_eye_y`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `left_eye_x`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `left_eye_y`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `nose_x`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `nose_y`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `mouth_right_x`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `mouth_right_y`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `mouth_left_x`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `mouth_left_y`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- made by another tool: `tiles` from [`video.tiles`](tasks/video.tiles.html)

<a id="runs-video-body-pose"></a>

### [`video.body_pose`](tasks/video.body_pose.html)

**`mediapipe`** with `litert-community/MediaPipe-PoseLandmarker-Heavy`: not run yet.

**`movenet`** with `https://www.kaggle.com/api/v1/models/google/movenet/TfLite/singlepose-thunder-tflite-float16/1/download/4.tflite`: not run yet.

**`rtmw`** with `Tau-J/RTMPose`: not run yet.

<a id="runs-video-facial-affect"></a>

### [`video.facial_affect`](tasks/video.facial_affect.html)

**`emotieff`** with `https://raw.githubusercontent.com/sb-ai-lab/EmotiEffLib/8de2d590c5d6174cd6c381848db64da54daff46f/models/affectnet_emotions/onnx/enet_b0_8_va_mtl.onnx`, on a GPU (NVIDIA A100 80GB PCIe), senselab e3fa05cfef1d, 2026-12-30.

- ran: every recording (`clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `one_person`, `phone`, `small_frames`, `uneven_rate`)
- ran, without any value of `face_score`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `face_x`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `face_y`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `face_width`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `face_height`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `neutral`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `happy`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `sad`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `surprise`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `fear`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `disgust`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `anger`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `contempt`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `valence`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `arousal`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- made by another tool: `tiles` from [`video.tiles`](tasks/video.tiles.html)

**`pyfeat`** with `py-feat/face_multitask_v2`, on a GPU (NVIDIA H100 80GB HBM3), senselab 5be470a8d8dd, 2026-12-29. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: every recording (`clip`, `large_frames`, `low_rate_sound`, `meeting_room`, `no_person`, `no_sound`, `nobody`, `one_frame`, `one_person`, `phone`, `small_frames`, `uneven_rate`)
- ran, without any value of `face_score`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `face_x`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `face_y`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `face_width`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `face_height`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `head_pitch`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `head_yaw`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `head_roll`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `gaze_pitch`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `gaze_yaw`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `neutral`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `happy`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `sad`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `surprise`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `fear`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `disgust`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `anger`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `valence`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `arousal`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `AU01`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `AU02`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `AU04`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `AU05`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `AU06`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `AU07`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `AU09`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `AU10`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `AU11`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `AU12`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `AU14`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `AU15`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `AU17`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `AU20`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `AU23`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `AU24`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `AU25`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `AU26`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `AU28`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- ran, without any value of `AU43`: `clip`, `large_frames`, `low_rate_sound`, `no_person`, `no_sound`, `nobody`, `one_frame`, `phone`, `small_frames`, `uneven_rate`
- made by another tool: `tiles` from [`video.tiles`](tasks/video.tiles.html)

<a id="runs-video-active-speaker"></a>

### [`video.active_speaker`](tasks/video.active_speaker.html)

**`lr-asd`** with `https://raw.githubusercontent.com/Junhua-Liao/LR-ASD/1b6dcd2d8fc2895683de6508ec6294ec47d388ca/weight/pretrain_AVA.model`: not run yet.

<a id="runs-labels-floor-transfers"></a>

### [`labels.floor_transfers`](tasks/labels.floor_transfers.html)

**`numpy`**, on the CPU, senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `read_sentence_1`, `two_speakers`, `wav_24_bit`, `wav_float`
- ran, but gave nothing: `silence`
- not tried: `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
- no input from [`audio.diarize`](tasks/audio.diarize.html): `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
- ran, without any value of `offset_mean_s`: `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `mp3`, `noise`, `ogg`, `read_sentence_1`, `two_speakers`, `wav_24_bit`, `wav_float`
- ran, without any value of `offset_median_s`: `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `mp3`, `noise`, `ogg`, `read_sentence_1`, `two_speakers`, `wav_24_bit`, `wav_float`
- ran, without any value of `gap_share`: `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `mp3`, `noise`, `ogg`, `read_sentence_1`, `two_speakers`, `wav_24_bit`, `wav_float`
- ran, without any value of `overlap_share`: `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `mp3`, `noise`, `ogg`, `read_sentence_1`, `two_speakers`, `wav_24_bit`, `wav_float`
- ran, without any value of `no_gap_no_overlap_share`: `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `mp3`, `noise`, `ogg`, `read_sentence_1`, `two_speakers`, `wav_24_bit`, `wav_float`
- ran, without any value of `answers`: `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `read_sentence_1`, `two_speakers`, `wav_24_bit`, `wav_float`
- ran, without any value of `answer_offset_mean_s`: `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `read_sentence_1`, `two_speakers`, `wav_24_bit`, `wav_float`
- ran, without any value of `answer_offset_median_s`: `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `read_sentence_1`, `two_speakers`, `wav_24_bit`, `wav_float`
- ran, without any value of `after_question`: `meeting`, `radio_noise`
- made by another tool: `turns` from [`audio.diarize`](tasks/audio.diarize.html) with `pyannote/speaker-diarization-community-1`

<a id="runs-labels-overlaps"></a>

### [`labels.overlaps`](tasks/labels.overlaps.html)

**`numpy`**, on the CPU, senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `read_sentence_1`, `two_speakers`, `wav_24_bit`, `wav_float`
- ran, but gave nothing: `silence`
- not tried: `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
- no input from [`audio.diarize`](tasks/audio.diarize.html): `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
- ran, without any value of `floor_holding_index`: `clean`, `clipping`, `distant`, `echo`, `flac`, `long`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `read_sentence_1`, `two_speakers`, `wav_24_bit`, `wav_float`
- made by another tool: `spans` from [`audio.diarize`](tasks/audio.diarize.html) with `pyannote/speaker-diarization-community-1`

<a id="runs-labels-entrainment"></a>

### [`labels.entrainment`](tasks/labels.entrainment.html)

**`numpy`**, on the CPU, senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- tried on made-up values only, on no recording: ran

<a id="runs-labels-check-rules"></a>

### [`labels.check_rules`](tasks/labels.check_rules.html)

**`numpy`**: not run yet.

<a id="runs-audio-normalize-loudness"></a>

### [`audio.normalize_loudness`](tasks/audio.normalize_loudness.html)

**`numpy`**: not run yet.

<a id="runs-text-turns"></a>

### [`text.turns`](tasks/text.turns.html)

**`numpy`**, on the CPU, senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: `clean`, `clipping`, `distant`, `echo`, `flac`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `read_sentence_1`, `two_speakers`, `wav_24_bit`, `wav_float`
- refused: `long`, `silence`
  - `the packaged lexicon of text.turns is for English, and the transcript is in language 'ja'; give ... backchannel'] in 'lexicon', or give 'language=' to the speech recognition if it was detected wrongly`: `long`
  - `no speaker is given for the transcript's words`: `silence`
- not tried: `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
- no input from [`audio.speech_to_text`](tasks/audio.speech_to_text.html): `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
- ran, without any value of `turn_sd_s`: `clean`, `clipping`, `distant`, `echo`, `flac`, `low_level`, `mp3`, `noise`, `ogg`, `radio_noise`, `read_sentence_1`, `two_speakers`, `wav_24_bit`, `wav_float`
- ran, without any value of `turn_sd_words`: `clean`, `clipping`, `distant`, `echo`, `flac`, `low_level`, `mp3`, `noise`, `ogg`, `radio_noise`, `read_sentence_1`, `two_speakers`, `wav_24_bit`, `wav_float`
- made by another tool: `transcript` from [`audio.speech_to_text`](tasks/audio.speech_to_text.html) with `openai/whisper-large-v3-turbo`; `speakers` from [`audio.diarize`](tasks/audio.diarize.html) with `pyannote/speaker-diarization-community-1`

<a id="runs-text-dialogue-acts"></a>

### [`text.dialogue_acts`](tasks/text.dialogue_acts.html)

**`rules`**, on the CPU, senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: `clean`, `clipping`, `distant`, `echo`, `flac`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `read_sentence_1`, `two_speakers`, `wav_24_bit`, `wav_float`
- refused: `long`, `silence`
  - `the backend 'rules' is for English, and the transcript is in language 'ja'; use the backend ... um', 'stopwords'] in 'lexicon', or give 'language=' to the speech recognition if it was detected wrongly`: `long`
  - `no speaker is given for the transcript's words`: `silence`
- not tried: `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
- no input from [`audio.speech_to_text`](tasks/audio.speech_to_text.html): `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
- made by another tool: `transcript` from [`audio.speech_to_text`](tasks/audio.speech_to_text.html) with `openai/whisper-large-v3-turbo`; `speakers` from [`audio.diarize`](tasks/audio.diarize.html) with `pyannote/speaker-diarization-community-1`

**`vllm`** with `google/gemma-4-31B-it-qat-w4a16-ct`, on a GPU (NVIDIA H100 80GB HBM3), senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: `clean`, `clipping`, `distant`, `echo`, `flac`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `read_sentence_1`, `two_speakers`, `wav_24_bit`, `wav_float`
- refused: `long`, `silence`
  - `the packaged lexicon of text.dialogue_acts is for English, and the transcript is in language ... m', 'stopwords'] in 'lexicon', or give 'language=' to the speech recognition if it was detected wrongly`: `long`
  - `no speaker is given for the transcript's words`: `silence`
- not tried: `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
- no input from [`audio.speech_to_text`](tasks/audio.speech_to_text.html): `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
- made by another tool: `transcript` from [`audio.speech_to_text`](tasks/audio.speech_to_text.html) with `openai/whisper-large-v3-turbo`; `speakers` from [`audio.diarize`](tasks/audio.diarize.html) with `pyannote/speaker-diarization-community-1`

<a id="runs-text-disfluencies"></a>

### [`text.disfluencies`](tasks/text.disfluencies.html)

**`numpy`**, on the CPU, senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: `clean`, `clipping`, `distant`, `echo`, `flac`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `read_sentence_1`, `two_speakers`, `wav_24_bit`, `wav_float`
- refused: `long`, `silence`
  - `the packaged lexicon of text.disfluencies is for English, and the transcript is in language ... petition_exempt'] in 'lexicon', or give 'language=' to the speech recognition if it was detected wrongly`: `long`
  - `no speaker is given for the transcript's words`: `silence`
- not tried: `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
- no input from [`audio.speech_to_text`](tasks/audio.speech_to_text.html): `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
- ran, without any value of `filled_pause_mean_s`: `clean`, `clipping`, `distant`, `echo`, `flac`, `low_level`, `mp3`, `noise`, `ogg`, `radio_noise`, `read_sentence_1`, `two_speakers`, `wav_24_bit`, `wav_float`
- ran, without any value of `filled_pause_median_s`: `clean`, `clipping`, `distant`, `echo`, `flac`, `low_level`, `mp3`, `noise`, `ogg`, `radio_noise`, `read_sentence_1`, `two_speakers`, `wav_24_bit`, `wav_float`
- ran, without any value of `pause_before_mean_s`: `clean`, `clipping`, `distant`, `echo`, `flac`, `low_level`, `mp3`, `noise`, `ogg`, `radio_noise`, `read_sentence_1`, `two_speakers`, `wav_24_bit`, `wav_float`
- ran, without any value of `pause_after_mean_s`: `clean`, `clipping`, `distant`, `echo`, `flac`, `low_level`, `mp3`, `noise`, `ogg`, `radio_noise`, `read_sentence_1`, `two_speakers`, `wav_24_bit`, `wav_float`
- ran, without any value of `pause_before_s`: `radio_noise`
- ran, without any value of `pause_after_s`: `radio_noise`
- ran, without any value of `speaker_follows`: `radio_noise`
- made by another tool: `transcript` from [`audio.speech_to_text`](tasks/audio.speech_to_text.html) with `openai/whisper-large-v3-turbo`; `speakers` from [`audio.diarize`](tasks/audio.diarize.html) with `pyannote/speaker-diarization-community-1`

<a id="runs-text-turn-markers"></a>

### [`text.turn_markers`](tasks/text.turn_markers.html)

**`numpy`**, on the CPU, senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: `clean`, `clipping`, `distant`, `echo`, `flac`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `read_sentence_1`, `two_speakers`, `wav_24_bit`, `wav_float`
- refused: `long`, `silence`
  - `the packaged lexicon of text.turn_markers is for English, and the transcript is in language ... ou', 'stopwords'] in 'lexicon', or give 'language=' to the speech recognition if it was detected wrongly`: `long`
  - `no speaker is given for the transcript's words`: `silence`
- not tried: `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
- no input from [`audio.speech_to_text`](tasks/audio.speech_to_text.html): `rate_44100`, `rate_48000`, `rate_8000`, `six_channels`, `stereo`, `very_short`
- ran, without any value of `lexical_alignment_mean`: `clean`, `clipping`, `distant`, `echo`, `flac`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `read_sentence_1`, `two_speakers`, `wav_24_bit`, `wav_float`
- ran, without any value of `lexical_alignment`: `clean`, `clipping`, `distant`, `echo`, `flac`, `low_level`, `meeting`, `mp3`, `noise`, `ogg`, `radio_noise`, `read_sentence_1`, `two_speakers`, `wav_24_bit`, `wav_float`
- made by another tool: `transcript` from [`audio.speech_to_text`](tasks/audio.speech_to_text.html) with `openai/whisper-large-v3-turbo`; `speakers` from [`audio.diarize`](tasks/audio.diarize.html) with `pyannote/speaker-diarization-community-1`

<a id="runs-text-classify"></a>

### [`text.classify`](tasks/text.classify.html)

**`transformers`** with `cardiffnlp/twitter-roberta-base-sentiment-latest`, on a GPU (NVIDIA H100 80GB HBM3), senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: `chinese`, `emoji`, `icelandic`, `invented_person`, `long`, `one_word`, `sentence`
- ran, but gave nothing: `blank`, `empty`

**`transformers`** with `j-hartmann/emotion-english-distilroberta-base`: left out, as the authors of j-hartmann/emotion-english-distilroberta-base state no license for it.

<a id="runs-text-embeddings"></a>

### [`text.embeddings`](tasks/text.embeddings.html)

**`transformers`** with `google/embeddinggemma-2`: not run yet.

**`transformers`** with `ibm-granite/granite-embedding-small-english-r2`: not run yet.

**`transformers`** with `sentence-transformers/all-MiniLM-L6-v2`: not run yet.

**`transformers`** with `Qwen/Qwen3-Embedding-0.6B`: not run yet.

**`transformers`** with `microsoft/harrier-oss-v1-270m`: not run yet.

<a id="runs-text-decide"></a>

### [`text.decide`](tasks/text.decide.html)

**`clef`** with `Cloudflare/clef`, on a GPU (NVIDIA H100 80GB HBM3), senselab 509909a833f6, 2026-12-29.

- ran: `chinese`, `emoji`, `icelandic`, `invented_person`, `one_word`, `sentence`
- refused: `blank`, `empty`, `long`
  - `the text holds no word, so there is nothing to answer about`: `blank`, `empty`
  - `the text has 22231 tokens and with the questions 22372, over the limit of 16384: give a shorter text or fewer questions, or raise max_input_tokens`: `long`

**`clef-flash`** with `Cloudflare/clef-flash`, on a GPU (NVIDIA H100 80GB HBM3), senselab 509909a833f6, 2026-12-29.

- ran: `chinese`, `emoji`, `icelandic`, `invented_person`, `one_word`, `sentence`
- refused: `blank`, `empty`, `long`
  - `the text holds no word, so there is nothing to answer about`: `blank`, `empty`
  - `the text has 22231 tokens and with the questions 22372, over the limit of 16384: give a shorter text or fewer questions, or raise max_input_tokens`: `long`
- a second run gave something else: `chinese`, `emoji`, `invented_person`, `one_word`, `sentence`

<a id="runs-text-judge-masking"></a>

### [`text.judge_masking`](tasks/text.judge_masking.html)

**`vllm`** with `google/gemma-4-31B-it-qat-w4a16-ct`: not run yet.

**`glimmer`** with `meta-models/Muse-Glimmer-1.5-30B`: not run yet.

**`clef`** with `Cloudflare/clef`: not run yet.

<a id="runs-text-pii-patterns"></a>

### [`text.pii_patterns`](tasks/text.pii_patterns.html)

**`patterns`**: not run yet.

<a id="runs-text-syntax"></a>

### [`text.syntax`](tasks/text.syntax.html)

**`spacy`** with `https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl`: not run yet.

**`stanza`** with `stanfordnlp/stanza-en`: not run yet.

<a id="runs-text-valence"></a>

### [`text.valence`](tasks/text.valence.html)

**`numpy`**, on the CPU, senselab 8f7b382af908, 2026-12-28. **Run with another version of the tool, of one that makes its inputs, of the settings or of the recordings.**

- ran: `chinese`, `emoji`, `icelandic`, `invented_person`, `long`, `one_word`, `sentence`
- ran, but gave nothing: `blank`, `empty`
- made by another tool: `scores` from [`text.classify`](tasks/text.classify.html) with `cardiffnlp/twitter-roberta-base-sentiment-latest`
