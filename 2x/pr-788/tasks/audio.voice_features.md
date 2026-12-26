# `audio.voice_features`

Acoustic voice measures over the whole recording: pitch (f0), intensity, jitter, shimmer, harmonics-to-noise ratio, formants, spectral shape; with openSMILE, the 88 eGeMAPS measures, including voiced and unvoiced segment rates and lengths.

Helps answer: [How does the voice sound: pitch, loudness, voice quality, breathiness?](../index.html#how-the-voice-sounds), [How is the speech produced: rate, pauses, articulation?](../index.html#speech-rate-and-pauses)

## What you get

### `features` (Intervals)

Acoustic voice measures over the whole recording: pitch (f0), intensity, jitter, shimmer, harmonics-to-noise ratio, formants, spectral shape; with openSMILE, the 88 eGeMAPS measures, including voiced and unvoiced segment rates and lengths.

- **Units:** Per column; the feature table below lists each.
- **Time resolution:** One row for the recording.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

Columns from the `praat` backend:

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
| `range_ratio_intensity_db` | 1 |
| `mean_hnr_db` | dB |
| `std_hnr_db` | dB |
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
| `local_shimmer` | 1 |
| `localDB_shimmer` | dB |
| `apq3_shimmer` | 1 |
| `apq5_shimmer` | 1 |
| `apq11_shimmer` | 1 |
| `dda_shimmer` | 1 |

Columns from the `opensmile` backend:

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

### `tracks` (Recording)

The same measures frame by frame: f0, its strength, HNR and formant frequencies and bandwidths over time.

- **Units:** Per channel; the feature table below lists each.
- **Time resolution:** Each group on its own frames: `f0_hz` and `f0_strength` from the FCPE tracker on a fixed 10 ms step (`hop_length_s` does not change it); HNR and formants on Praat's frames, a 5 ms step by default. Unvoiced frames are missing (NaN). Frame times are integer nanoseconds.
- **Stored as:** `timestamps_ns` (ns), `mtime_ns` (ns), `absolute_start_ns` (ns)

Columns from the `praat` backend:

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

## What it is used for

Describing voice and its change over time in speech and voice research: pitch level and variability, voice quality (jitter, shimmer, HNR, spectral tilt for breathiness) and vowel formants.

## Limits

- Jitter, shimmer and HNR assume a sustained, periodic voice; in connected speech, and in rough or breathy disordered voice, they are less reliable and should be read with the recording.
- Measure on the raw recording, not on enhanced audio, and at a consistent microphone distance.
- `praat` takes mono 16 kHz audio; resample first.

## Choosing a backend

The execution profile picks the backend: by default the first listed that serves the model.

| Backend | Pick it when | Runs in | Devices | GPU memory | Commercial use |
|---|---|---|---|---|---|
| `praat` | Praat through parselmouth, the default, with the pitch range found by the FCPE pitch tracker; GPL-licensed code. | own env `praat` | cpu | - | yes |
| `opensmile` | openSMILE's eGeMAPS v02 set, the standard 88 measures; not for commercial use. | own env `opensmile` | cpu | - | no |

This task loads no model.

## Example

```python
from huggingface_hub import hf_hub_download

import senselab as sl

audio = hf_hub_download("sensein/senselab-examples", "audio/read_speech.flac", repo_type="dataset", revision="427e01a65937e8b0996a038afb9178a8ea3b8332")
result = sl.audio.voice_features(audio)
features = result.outputs["features"]
```

## API details

Voice features of mono speech: `features` is one `Intervals` row, the recording, with a named column of each.

Under `output="track"`, `features` is `Absent` (`not-requested`) and `tracks` is one recording of irregular groups,
one per analysis, at its frame times, a missing frame NaN; under `summary`, `tracks` is `Absent`. A feature the
recording leaves undefined is NaN (a missing value). `praat` takes mono 16 kHz audio, so resample first, and is the
default backend; `opensmile` is not for commercial use. Measure spans of a recording by cropping it first.

`senselab.audio.voice_features(...)` runs the task once. `senselab.audio.VoiceFeatures(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "audio.voice_features", "inputs": {"audio": "<path>"}, "params": {}, "model": null, "backend_params": {}}`.

Inputs:

| Port | Type | Given as |
|---|---|---|
| `audio` | `Audio` | a path to a local file, read when the call runs, or the Audio object |

Params. Params of `audio.voice_features`: the `features` to measure, `summary` or `track` output, and the analysis.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `features` | array of string or null | `null` | Features of the backend's list; None takes all of them. A track is one feature. |
| `output` | `"summary"` or `"track"` | `"summary"` | `summary`: one value per feature over the recording; `track`: each feature at its frame times. |
| `f0_range_hz` | array or null | `null` | The lowest and highest f0 searched, in Hz; None derives it from the recording. |
| `win_length_s` | number (exclusiveMinimum 0) or null | `null` | Analysis window in seconds; None takes the backend's. |
| `hop_length_s` | number (exclusiveMinimum 0) or null | `null` | Frame step in seconds; None takes the backend's (the `praat` f0 track is fixed at 10 ms). |

Backends in detail:

| Backend | Version | Code licence | Copyleft | Supports |
|---|---|---|---|---|
| `praat` | 5 | (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (GPL-3.0-or-later) AND (MIT) AND (PSF-2.0) | strong | every value |
| `opensmile` | 2 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (LicenseRef-audEERING-Research) AND (MIT) AND (MIT-0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | `output`: 'summary'; `f0_range_hz`: None; `win_length_s`: None; `hop_length_s`: None |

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

Machine-readable: [audio.voice_features.json](audio.voice_features.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
