# `audio.voice_features`

Acoustic voice measures over the whole recording: pitch (f0), intensity, jitter, shimmer, harmonics-to-noise ratio, formants, spectral shape, cepstral peak prominence (CPP), and speech rate; with openSMILE, the 88 eGeMAPS measures, including voiced and unvoiced segment rates and lengths.

**Helps answer:** [How does the voice sound: pitch, loudness, voice quality, breathiness?](../questions/how-the-voice-sounds/index.html), [How is the speech produced: rate, pauses, articulation?](../questions/speech-rate-and-pauses/index.html)

**Used for:** Describing voice and its change over time in speech and voice research: pitch level and variability, voice quality (jitter, shimmer, HNR, spectral tilt for breathiness) and vowel formants, cepstral peak prominence, and an estimated speech rate.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** none to choose; a backend loads its own, listed below
- **Refused until you allow it:** `opensmile` ([why and how](../concepts.html#licenses))
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-audio-voice-features)

</div>

## What you get

### `features` (Intervals)

Acoustic voice measures over the whole recording: pitch (f0), intensity, jitter, shimmer, harmonics-to-noise ratio, formants, spectral shape, cepstral peak prominence (CPP), and speech rate; with openSMILE, the 88 eGeMAPS measures, including voiced and unvoiced segment rates and lengths.

- **Units:** Per column; the feature table below lists each.
- **Time resolution:** One row for the recording.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

<details markdown="1">
<summary>51 columns from the <code>praat</code> backend, with their units</summary>

| Column | Unit |
|---|---|
| `duration` | s |
| `pitch_floor` | Hz |
| `pitch_ceiling` | Hz |
| `pitch_frames` | 1 |
| `pitch_frames_outside_range` | 1 |
| `pitch_range_fell_back` | 1 |
| `pitch_range_from_fcpe` | 1 |
| `mean_f0_hertz` | Hz |
| `std_f0_hertz` | Hz |
| `mean_intensity_db` | dB |
| `std_intensity_db` | dB |
| `range_ratio_intensity` | 1 |
| `mean_hnr_db` | dB |
| `std_hnr_db` | dB |
| `hnr_frames_left_out` | 1 |
| `spectral_slope` | dB |
| `spectral_tilt` | dB/Hz |
| `mean_f1_loc` | Hz |
| `std_f1_loc` | Hz |
| `mean_b1_loc` | Hz |
| `std_b1_loc` | Hz |
| `mean_f2_loc` | Hz |
| `std_f2_loc` | Hz |
| `mean_b2_loc` | Hz |
| `std_b2_loc` | Hz |
| `spectral_gravity` | Hz |
| `spectral_std_dev` | Hz |
| `spectral_skewness` | 1 |
| `spectral_kurtosis` | 1 |
| `local_jitter` | 1 |
| `localabsolute_jitter` | s |
| `rap_jitter` | 1 |
| `ppq5_jitter` | 1 |
| `ddp_jitter` | 1 |
| `jitter_periods_left_out` | 1 |
| `local_shimmer` | 1 |
| `localDB_shimmer` | dB |
| `apq3_shimmer` | 1 |
| `apq5_shimmer` | 1 |
| `apq11_shimmer` | 1 |
| `dda_shimmer` | 1 |
| `shimmer_periods_left_out` | 1 |
| `time_without_periods` | 1 |
| `mean_cpp` | dB |
| `std_dev_cpp` | dB |
| `cpp_frames` | 1 |
| `speaking_rate` | 1/s |
| `articulation_rate` | 1/s |
| `phonation_ratio` | 1 |
| `pause_rate` | 1/s |
| `mean_pause_dur` | s |

</details>

<details markdown="1">
<summary>88 columns from the <code>opensmile</code> backend, with their units</summary>

| Column | Unit |
|---|---|
| `F0semitoneFrom27.5Hz_sma3nz_amean` | semitone |
| `F0semitoneFrom27.5Hz_sma3nz_stddevNorm` | 1 |
| `F0semitoneFrom27.5Hz_sma3nz_percentile20.0` | semitone |
| `F0semitoneFrom27.5Hz_sma3nz_percentile50.0` | semitone |
| `F0semitoneFrom27.5Hz_sma3nz_percentile80.0` | semitone |
| `F0semitoneFrom27.5Hz_sma3nz_pctlrange0-2` | semitone |
| `F0semitoneFrom27.5Hz_sma3nz_meanRisingSlope` | semitone/s |
| `F0semitoneFrom27.5Hz_sma3nz_stddevRisingSlope` | semitone/s |
| `F0semitoneFrom27.5Hz_sma3nz_meanFallingSlope` | semitone/s |
| `F0semitoneFrom27.5Hz_sma3nz_stddevFallingSlope` | semitone/s |
| `loudness_sma3_amean` | 1 |
| `loudness_sma3_stddevNorm` | 1 |
| `loudness_sma3_percentile20.0` | 1 |
| `loudness_sma3_percentile50.0` | 1 |
| `loudness_sma3_percentile80.0` | 1 |
| `loudness_sma3_pctlrange0-2` | 1 |
| `loudness_sma3_meanRisingSlope` | 1/s |
| `loudness_sma3_stddevRisingSlope` | 1/s |
| `loudness_sma3_meanFallingSlope` | 1/s |
| `loudness_sma3_stddevFallingSlope` | 1/s |
| `spectralFlux_sma3_amean` | 1 |
| `spectralFlux_sma3_stddevNorm` | 1 |
| `mfcc1_sma3_amean` | 1 |
| `mfcc1_sma3_stddevNorm` | 1 |
| `mfcc2_sma3_amean` | 1 |
| `mfcc2_sma3_stddevNorm` | 1 |
| `mfcc3_sma3_amean` | 1 |
| `mfcc3_sma3_stddevNorm` | 1 |
| `mfcc4_sma3_amean` | 1 |
| `mfcc4_sma3_stddevNorm` | 1 |
| `jitterLocal_sma3nz_amean` | 1 |
| `jitterLocal_sma3nz_stddevNorm` | 1 |
| `shimmerLocaldB_sma3nz_amean` | dB |
| `shimmerLocaldB_sma3nz_stddevNorm` | 1 |
| `HNRdBACF_sma3nz_amean` | dB |
| `HNRdBACF_sma3nz_stddevNorm` | 1 |
| `logRelF0-H1-H2_sma3nz_amean` | dB |
| `logRelF0-H1-H2_sma3nz_stddevNorm` | 1 |
| `logRelF0-H1-A3_sma3nz_amean` | dB |
| `logRelF0-H1-A3_sma3nz_stddevNorm` | 1 |
| `F1frequency_sma3nz_amean` | Hz |
| `F1frequency_sma3nz_stddevNorm` | 1 |
| `F1bandwidth_sma3nz_amean` | Hz |
| `F1bandwidth_sma3nz_stddevNorm` | 1 |
| `F1amplitudeLogRelF0_sma3nz_amean` | dB |
| `F1amplitudeLogRelF0_sma3nz_stddevNorm` | 1 |
| `F2frequency_sma3nz_amean` | Hz |
| `F2frequency_sma3nz_stddevNorm` | 1 |
| `F2bandwidth_sma3nz_amean` | Hz |
| `F2bandwidth_sma3nz_stddevNorm` | 1 |
| `F2amplitudeLogRelF0_sma3nz_amean` | dB |
| `F2amplitudeLogRelF0_sma3nz_stddevNorm` | 1 |
| `F3frequency_sma3nz_amean` | Hz |
| `F3frequency_sma3nz_stddevNorm` | 1 |
| `F3bandwidth_sma3nz_amean` | Hz |
| `F3bandwidth_sma3nz_stddevNorm` | 1 |
| `F3amplitudeLogRelF0_sma3nz_amean` | dB |
| `F3amplitudeLogRelF0_sma3nz_stddevNorm` | 1 |
| `alphaRatioV_sma3nz_amean` | dB |
| `alphaRatioV_sma3nz_stddevNorm` | 1 |
| `hammarbergIndexV_sma3nz_amean` | dB |
| `hammarbergIndexV_sma3nz_stddevNorm` | 1 |
| `slopeV0-500_sma3nz_amean` | dB/Hz |
| `slopeV0-500_sma3nz_stddevNorm` | 1 |
| `slopeV500-1500_sma3nz_amean` | dB/Hz |
| `slopeV500-1500_sma3nz_stddevNorm` | 1 |
| `spectralFluxV_sma3nz_amean` | 1 |
| `spectralFluxV_sma3nz_stddevNorm` | 1 |
| `mfcc1V_sma3nz_amean` | 1 |
| `mfcc1V_sma3nz_stddevNorm` | 1 |
| `mfcc2V_sma3nz_amean` | 1 |
| `mfcc2V_sma3nz_stddevNorm` | 1 |
| `mfcc3V_sma3nz_amean` | 1 |
| `mfcc3V_sma3nz_stddevNorm` | 1 |
| `mfcc4V_sma3nz_amean` | 1 |
| `mfcc4V_sma3nz_stddevNorm` | 1 |
| `alphaRatioUV_sma3nz_amean` | dB |
| `hammarbergIndexUV_sma3nz_amean` | dB |
| `slopeUV0-500_sma3nz_amean` | dB/Hz |
| `slopeUV500-1500_sma3nz_amean` | dB/Hz |
| `spectralFluxUV_sma3nz_amean` | 1 |
| `loudnessPeaksPerSec` | 1/s |
| `VoicedSegmentsPerSec` | 1/s |
| `MeanVoicedSegmentLengthSec` | s |
| `StddevVoicedSegmentLengthSec` | s |
| `MeanUnvoicedSegmentLength` | s |
| `StddevUnvoicedSegmentLength` | s |
| `equivalentSoundLevel_dBp` | dB |

</details>

### `tracks` (Recording)

Frame by frame, only pitch (f0), its strength, HNR and formant frequencies and bandwidths; the other measures have no track.

- **Units:** Per channel; the feature table below lists each.
- **Time resolution:** Each group on its own frames: `f0_hz` and `f0_strength` from the FCPE tracker on a fixed 10 ms step (`hop_length_s` does not change it); HNR and formants on Praat's frames, a 5 ms step by default. Unvoiced frames are missing (NaN). Frame times are integer nanoseconds.
- **Stored as:** `timestamps_ns` (ns), `mtime_ns` (ns), `absolute_start_ns` (ns)

<details markdown="1">
<summary>11 columns from the <code>praat</code> backend, with their units</summary>

| Column | Unit |
|---|---|
| `f0_hz` | Hz |
| `f0_strength` | 1 |
| `hnr_db` | dB |
| `f1_hz` | Hz |
| `f2_hz` | Hz |
| `f3_hz` | Hz |
| `f4_hz` | Hz |
| `b1_hz` | Hz |
| `b2_hz` | Hz |
| `b3_hz` | Hz |
| `b4_hz` | Hz |

</details>

### `nuclei` (Events)

The times of the syllable nuclei the speech-rate features count, with their intensity in dB.

- **Units:** `time_ns` in integer nanoseconds; `value` in dB.
- **Time resolution:** One event per nucleus counted, on the audio's clock.
- **Stored as:** `time_ns` (ns), `time_step_ns` (ns)

### `period_marks` (Events)

The opening pulse of each glottal period, with its duration in s.

- **Units:** `time_ns` in integer nanoseconds; `value` in s.
- **Time resolution:** One event per period inside the f0 range, on the audio's clock.
- **Stored as:** `time_ns` (ns), `time_step_ns` (ns)

## Example

```python
from huggingface_hub import hf_hub_download

import senselab as sl

audio = hf_hub_download("sensein/senselab-examples", "audio/read_speech.flac", repo_type="dataset", revision="427e01a65937e8b0996a038afb9178a8ea3b8332")
result = sl.audio.voice_features(audio)
features = result.outputs["features"]
```

## Limits and accuracy

- Jitter, shimmer and HNR assume a sustained, periodic voice; in connected speech, and in rough or breathy disordered voice, they are less reliable and should be read with the recording.
- Praat leaves the most irregular periods out of jitter and shimmer, so a very rough voice can get a lower value than a less rough one. `jitter_periods_left_out` and `shimmer_periods_left_out` are the shares that `local_jitter` and `local_shimmer` leave out of the pairs of neighboring periods (a pause counts as one long period). The measures over several periods, such as `ppq5_jitter`, leave out more.
- `time_without_periods` is the share of the recording where Praat found no periods: voiceless sounds, pauses, and breaks of the voice alike. Read it with the shares above, which can fall in the roughest voice as fewer periods are found.
- HNR leaves out the frames that are quiet beside the loudest part of the recording, and more of them when the voice is breathy, which makes the HNR look better. `hnr_frames_left_out` is their share.
- `opensmile` leaves out frames by rules of its own and does not say how many.
- A higher `mean_cpp` means a stronger cepstral peak over the trend line in each frame, read as a more periodic voice. CPP depends on the `cpp_*` settings, so values from two settings must not be compared.
- Noise raises the speech rate: one read passage gave 3.8 syllables a second, and 4.8 with noise added.
- The speech-rate features are an estimate from the sound alone, with no transcript: `nuclei` are intensity peaks Praat counts as syllables. `mean_pause_dur` is missing for a recording without a pause; 1.x gave 0. For a rate from words, use `audio.speech_to_text` for the word times and count the words over the time they span.
- Measure on the raw recording, not on enhanced audio, and at a consistent microphone distance.
- `praat` takes mono 16 kHz audio and `opensmile` mono audio; convert other recordings first with `signal.channels` and `signal.resample`.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `praat` | Praat through parselmouth, the default, with the pitch range found by the FCPE pitch tracker; GPL-licensed code. | own env `praat` | cpu | - | yes | yes |
| `opensmile` | openSMILE's eGeMAPS v02 set, the standard 88 measures; not for commercial use. | own env `opensmile` | cpu | - | no | - |

Models a backend loads by itself, which a call does not name:

| Model | Backend | Role | Loaded for | License | Commercial use |
|---|---|---|---|---|---|
| `package:torchfcpe==0.0.4/torchfcpe/assets/fcpe_c_v001.pt#sha256=b9aeaeb673436eeda50ceafd632aa681aa63417e52eae4207503d180c9b10015` | praat | pitch | every call | MIT | yes |

Refused until you allow it, for its license: `opensmile`. [Licenses](../concepts.html#licenses) says why and how.

<a id="api-details"></a>

## Settings and programming details

Voice features of mono speech: `features` is one `Intervals` row, the recording, with a named column of each.

Under `output="track"`, `features` is `Absent` (`not-requested`) and `tracks` is one recording of irregular groups,
one per analysis, at its frame times, a missing frame NaN; under `summary`, `tracks` is `Absent`. `nuclei` holds
the syllable nuclei the speech-rate features count, and `period_marks` the glottal periods of a `track` call that
asks for them; each is `Absent` (`not-requested`) when the call asks for neither, and `opensmile` gives neither.
A feature the recording leaves undefined is NaN (a missing value). `praat` takes mono 16 kHz audio, so resample
first, and is the default backend; `opensmile` is not for commercial use. Measure spans of a recording by cropping
it first.

`senselab.audio.voice_features(...)` runs the task once. `senselab.audio.VoiceFeatures(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "audio.voice_features", "inputs": {"audio": "<path>"}, "params": {}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `audio` | `Audio` | The speech to measure, one channel, best of one speaker. Give a path to a local file, read when the call runs, or the Audio object. |

### Settings

Params of `audio.voice_features`: the `features` to measure, `summary` or `track` output, and the analysis.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `features` | array of string or null | `null` | Features of the backend's list; None takes all of them. A track is one feature. |
| `output` | `"summary"` or `"track"` | `"summary"` | `summary`: one value per feature over the recording; `track`: each feature at its frame times. |
| `f0_range_hz` | array or null | `null` | The lowest and highest f0 searched, in Hz; None derives it from the recording. |
| `win_length_s` | number (exclusiveMinimum 0) or null | `null` | Analysis window in seconds; None takes the backend's. |
| `hop_length_s` | number (exclusiveMinimum 0) or null | `null` | Frame step in seconds; None takes the backend's (the `praat` f0 track is fixed at 10 ms). |

### Settings of one backend

Params of the `praat` backend, given as `backend_params={"praat": {...}}`:

| Param | Type | Default | Meaning |
|---|---|---|---|
| `fcpe_voicing_threshold` | number (minimum 0, maximum 1) | `0.3` | A frame is voiced where FCPE's latent peak is over this. |
| `fcpe_range_low_percentile` | number (minimum 0) | `1.0` | The percentile of FCPE's voiced f0 that the range floor is taken from. |
| `fcpe_range_high_percentile` | number (maximum 100, exclusiveMinimum 0) | `99.0` | The percentile of FCPE's voiced f0 that the range ceiling is taken from. |
| `fcpe_range_margin` | number (minimum 1.0) | `1.2` | Divides the floor percentile and multiplies the ceiling percentile. |
| `fcpe_chunk_s` | number (exclusiveMinimum 0) | `240.0` | Seconds of audio per FCPE pass; results for an item longer than this depend on it. |
| `fcpe_overlap_s` | number (minimum 0.96) | `1.0` | Seconds of context either side of a chunk, over the receptive field of FCPE's convolutions. |
| `search_floor_hz` | number (exclusiveMinimum 0) | `50.0` | Lowest f0 of the range and of the wide search. |
| `search_ceiling_hz` | number (exclusiveMinimum 0) | `600.0` | Highest f0 of the range and of the wide search. |
| `pitch_floor_divisor` | number (exclusiveMinimum 0) | `1.5` | Where FCPE finds no voiced frame: divides the 5th percentile to give the floor. |
| `pitch_ceiling_quartile_multiplier` | number (exclusiveMinimum 0) | `2.5` | Multiplies the upper quartile in the ceiling's first term. |
| `pitch_pinned_percentile` | number (exclusiveMinimum 0) | `95.0` | The percentile the pinned test reads and the ceiling's second term scales. |
| `pitch_excursion_multiplier` | number (exclusiveMinimum 0) | `1.5` | Multiplies that percentile in the ceiling's second term. |
| `pitch_pinned_octave_ratio` | number (exclusiveMinimum 0) | `2.0` | Multiple of the search floor that percentile must clear for the narrowing to apply. |
| `max_formants` | integer (minimum 1) | `5` | Praat's maximum number of formants. |
| `maximum_formant_hz` | number (exclusiveMinimum 0) | `5000.0` | Praat's formant ceiling. |
| `pre_emphasis_from_hz` | number (exclusiveMinimum 0) | `50.0` | Praat's pre-emphasis corner. |
| `cpp_pitch_floor_hz` | number (exclusiveMinimum 0) | `60.0` | CPP: the pitch floor that sets the analysis window, in Hz. |
| `cpp_time_step_s` | number (exclusiveMinimum 0) | `0.002` | CPP: the hop between cepstrogram frames, in s. |
| `cpp_max_frequency_hz` | number (exclusiveMinimum 0) | `5000.0` | CPP: the upper edge of the analyzed band, in Hz. |
| `cpp_preemphasis_from_hz` | number (exclusiveMinimum 0) | `50.0` | CPP: the pre-emphasis corner before framing, in Hz. |
| `cpp_time_averaging_s` | number (minimum 0) | `0.01` | CPP: the first smoothing window, across frames, in s. |
| `cpp_quefrency_averaging_s` | number (minimum 0) | `0.001` | CPP: the second smoothing window, across quefrency, in s. |
| `cpp_peak_search_floor_hz` | number (exclusiveMinimum 0) | `60.0` | CPP: the lowest f0 the peak is searched for, in Hz. |
| `cpp_peak_search_ceiling_hz` | number (exclusiveMinimum 0) | `700.0` | CPP: the highest f0 the peak is searched for, in Hz. |
| `cpp_trend_start_s` | number (minimum 0) | `0.001` | CPP: the lowest quefrency the trend line is fitted over, in s. |
| `cpp_trend_end_s` | number (minimum 0) | `0.0` | CPP: the highest quefrency the trend line is fitted over, in s; 0 is the end. |
| `cpp_robust_tolerance` | number (exclusiveMinimum 0) | `0.05` | CPP: relative slope change below which the robust fit has converged. |
| `speech_rate_silence_db` | number | `-25.0` | Speech rate: the silence threshold, in dB below the 99th-percentile intensity. |
| `speech_rate_min_pause_s` | number (minimum 0) | `0.3` | Speech rate: the shortest pause counted as silent, in s. |
| `speech_rate_min_sounding_s` | number (minimum 0) | `0.1` | Speech rate: the shortest sounding interval, in s. |
| `speech_rate_minimum_pitch_hz` | number (exclusiveMinimum 0) | `50.0` | Speech rate: the minimum pitch of the intensity, in Hz. |
| `speech_rate_time_step_s` | number (exclusiveMinimum 0) | `0.016` | Speech rate: the intensity frame step, in s. |
| `speech_rate_silence_quantile` | number (exclusiveMinimum 0) | `0.99` | Speech rate: the intensity quantile the silence threshold is set from. |
| `speech_rate_min_dip_db` | number (minimum 0) | `4.0` | Speech rate: the smallest intensity dip beside a peak, in dB. |
| `speech_rate_noisy_min_dip_db` | number (minimum 0) | `2.0` | Speech rate: the smallest dip, in dB, when the mean HNR is below its threshold. |
| `speech_rate_hnr_threshold_db` | number | `60.0` | Speech rate: the mean HNR, in dB, below which the noisy dip is used. |
| `speech_rate_pitch_time_step_s` | number (exclusiveMinimum 0) | `0.02` | Speech rate: the frame step of the pitch used to voice a peak, in s. |
| `speech_rate_pitch_floor_hz` | number (exclusiveMinimum 0) | `30.0` | Speech rate: the pitch floor, in Hz. |
| `speech_rate_pitch_ceiling_hz` | number (exclusiveMinimum 0) | `450.0` | Speech rate: the pitch ceiling, in Hz. |
| `speech_rate_pitch_candidates` | integer (minimum 1) | `4` | Speech rate: the maximum number of pitch candidates. |
| `speech_rate_silence_threshold` | number (minimum 0) | `0.03` | Speech rate: the silence threshold of the pitch search. |
| `speech_rate_voicing_threshold` | number (minimum 0) | `0.25` | Speech rate: the voicing threshold of the pitch search. |
| `speech_rate_voiced_unvoiced_cost` | number (minimum 0) | `0.25` | Speech rate: the voiced/unvoiced cost of the pitch search. |
| `speech_rate_octave_cost` | number (minimum 0) | `0.01` | Speech rate: the octave cost of the pitch search. |
| `speech_rate_octave_jump_cost` | number (minimum 0) | `0.35` | Speech rate: the octave-jump cost of the pitch search. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `praat` | 8 | (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (GPL-3.0-or-later) AND (MIT) AND (PSF-2.0) | strong | every value |
| `opensmile` | 2 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (LicenseRef-audEERING-Research) AND (MIT) AND (MIT-0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | `output`: 'summary'; `f0_range_hz`: None; `win_length_s`: None; `hop_length_s`: None |

### Machine-readable

[audio.voice_features.json](audio.voice_features.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 2.
