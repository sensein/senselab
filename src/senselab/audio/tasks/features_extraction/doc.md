# Features extraction


<button class="tutorial-button" onclick="window.location.href='https://github.com/sensein/senselab/blob/main/tutorials/audio/features_extraction.ipynb'">Tutorial</button>


## Task Overview

This module provides the API for extracting voice and speech features from audio recordings using the `senselab` package. Features span multiple speech subsystems/clincal constructs—such as fluency, respiration, phonation, articulation, and spectral characteristics—and are derived using trusted libraries including `Praat-Parselmouth`, `OpenSMILE`, `Torchaudio`, and `Torchaudio-SQUIM`.

The following table summarizes the currently supported features, categorized by speech subsystem or clinical construct, and includes a description, units, implementation reference, and implementation status.


| **Speech Subsystem/ Clinical construct** | **Feature**                             | **Description**                                                                                      | **Unit**   | **Implementation**                                                                                                                                          | **Implemented** |
|------------------------------------------|-----------------------------------------|------------------------------------------------------------------------------------------------------|------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------|
| Fluency                                  | Duration                                | Total length of the audio recording                                                                  | sec        | Praat Parselmouth ([docs](https://sensein.group/senselab/senselab/audio/tasks/features_extraction/praat_parselmouth.html#extract_audio_duration))           | ✅               |
| Fluency                                  | Phonation Time                          | Length of all phonated sounds within the audio                                                       | sec        | N/A                                                                                                                                                         | No              |
| Fluency                                  | Phonation Ratio                         | Phonation time divided by duration                                                                   | --         | Praat Parselmouth ([docs](https://sensein.group/senselab/senselab/audio/tasks/features_extraction/praat_parselmouth.html#extract_speech_rate))              | ✅               |
| Fluency                                  | Mean Phrase Duration                    | Average duration of a phrase (continuous speech between pauses)                                      | sec        | N/A                                                                                                                                                         | No              |
| Fluency                                  | Coefficient of Variance Phrase Duration | Normalized variability of phrase durations                                                           | sec        | N/A                                                                                                                                                         | No              |
| Fluency                                  | Number of Spoken Units                  | Number of spoken units (phonemes, syllables, or words) identified in the audio                       | --         | N/A                                                                                                                                                         | No              |
| Fluency                                  | Mean Unit Duration                      | Phonation Time divided by the number of spoken units                                                 | sec        | N/A                                                                                                                                                         | No              |
| Fluency                                  | Speaking Rate                           | Number of spoken units divided by duration                                                           | unit sec⁻¹ | Praat Parselmouth ([docs](https://sensein.group/senselab/senselab/audio/tasks/features_extraction/praat_parselmouth.html#extract_speech_rate))              | ✅               |
| Fluency                                  | Articulation Rate                       | Number of spoken units divided by phonation time                                                     | unit sec⁻¹ | Praat Parselmouth ([docs](https://sensein.group/senselab/senselab/audio/tasks/features_extraction/praat_parselmouth.html#extract_speech_rate))              | ✅               |
| Fluency                                  | Mean Length of Run                      | Average number of units produced in runs between silences                                            | --         | N/A                                                                                                                                                         | No              |
| Fluency                                  | Number Pauses                           | Number of filled/silent pauses in a recording                                                        | unit       | N/A                                                                                                                                                         | No              |
| Fluency                                  | Pause Rate                              | Number of pauses divided by duration                                                                 | unit⁻¹     | Praat Parselmouth ( [docs](https://sensein.group/senselab/senselab/audio/tasks/features_extraction/praat_parselmouth.html#extract_speech_rate))             | ✅               |
| Fluency                                  | Pause Ratio                             | Total pause time divided by audio recording duration                                                 | --         | N/A                                                                                                                                                         | No              |
| Fluency                                  | Mean Pause Duration                     | Average duration of pauses (filled/silent)                                                           | sec        | Praat Parselmouth ( [docs](https://sensein.group/senselab/senselab/audio/tasks/features_extraction/praat_parselmouth.html#extract_speech_rate))             | ✅               |
| Fluency                                  | Coefficient of Variance Pause Duration  | Normalized variability in pause durations                                                            | --         | N/A                                                                                                                                                         | No              |
| Fluency                                  | Mean Phone Length                       | Average duration of phones                                                                           | sec        | N/A                                                                                                                                                         | No              |
| Fluency                                  | Phoneme-Dependent Duration              | Linear combination of average phone durations                                                        | sec        | N/A                                                                                                                                                         | No              |
| Fluency                                  | Voice Onset Time (VOT)                  | Time between release of a stop consonant and the onset of vocal fold vibration                       | sec        | N/A                                                                                                                                                         | No              |
| Fluency                                  | Maximum Phonation Time                  | Maximum duration of a continuous phonation (usually a vowel)                                         | sec        | N/A                                                                                                                                                         | No              |
| Fluency                                  | Pairwise Variability Index              | Temporal variability between successive speech unit intervals                                        | --         | N/A                                                                                                                                                         | No              |
| Respiration                              | Intensity                               | Sum of the squares of the signal amplitude (approximates loudness)                                   | dB         | Praat Parselmouth ([docs](https://sensein.group/senselab/senselab/audio/tasks/features_extraction/praat_parselmouth.html#extract_intensity_descriptors))    | ✅               |
| Respiration                              | Intensity Range                         | Range of loudness values in a speech signal                                                          | --         | Praat Parselmouth ( [docs](https://sensein.group/senselab/senselab/audio/tasks/features_extraction/praat_parselmouth.html#extract_intensity_descriptors))   | ✅               |
| Respiration                              | Voice Range Profile (VRP)               | Minimum and maximum intensity across a set of frequencies                                            | dBHz⁻¹     | N/A                                                                                                                                                         | No              |
| Respiration                              | Number of Breath Events                 | Count of inhalations in a recording                                                                  | --         | N/A                                                                                                                                                         | No              |
| Respiration                              | Speech Respiration Rate                 | Respiratory rate during speech                                                                       | unit⁻¹     | N/A                                                                                                                                                         | No              |
| Respiration                              | Speech Tidal Volume                     | Amount of air inhaled during a typical breath for speech                                             | mL         | N/A                                                                                                                                                         | No              |
| Respiration                              | Pause Intervals per Respiration         | Measure of breathing periodicity                                                                     | --         | N/A                                                                                                                                                         | No              |
| Respiration                              | Relative Loudness of Respiration        | Ratio of respiration loudness relative to speech intensity                                           | --         | N/A                                                                                                                                                         | No              |
| Respiration                              | Respiratory Exchange Latency            | Time interval between expiration and the subsequent inspiration                                      | s          | N/A                                                                                                                                                         | No              |
| Phonation                                | Fundamental Frequency (F0)              | Rate of vocal-fold vibration (perceived as pitch)                                                    | Hz         | Praat Parselmouth ([docs](https://sensein.group/senselab/senselab/audio/tasks/features_extraction/praat_parselmouth.html#extract_pitch_descriptors))        | ✅               |
| Phonation                                | Pitch Sigma                             | Standard deviation of F0, expressed in semitones                                                     | Semitones  | N/A                                                                                                                                                         | No              |
| Phonation                                | Jitter (Absolute)                       | Average absolute difference between consecutive F0 periods                                           | sec        | Praat Parselmouth ([docs](https://sensein.group/senselab/senselab/audio/tasks/features_extraction/praat_parselmouth.html#extract_jitter))                   | ✅               |
| Phonation                                | Jitter (Relative)                       | Absolute jitter divided by the average F0 period                                                     | %          | Praat Parselmouth ([docs](https://sensein.group/senselab/senselab/audio/tasks/features_extraction/praat_parselmouth.html#extract_jitter))                   | ✅               |
| Phonation                                | Shimmer (local)                         | Average absolute amplitude difference between consecutive F0 periods (relative measure)              | %          | Praat Parselmouth ([docs](https://sensein.group/senselab/senselab/audio/tasks/features_extraction/praat_parselmouth.html#extract_shimmer))                  | ✅               |
| Phonation                                | Shimmer (dB)                            | Difference in amplitude between consecutive F0 periods, expressed in dB                              | dB         | Praat Parselmouth ([docs](https://sensein.group/senselab/senselab/audio/tasks/features_extraction/praat_parselmouth.html#extract_shimmer))                  | ✅               |
| Phonation                                | Harmonic to Noise Ratio                 | Ratio of harmonic energy to noise energy in voiced segments                                          | dB         | Praat Parselmouth ([docs](https://sensein.group/senselab/senselab/audio/tasks/features_extraction/praat_parselmouth.html#extract_harmonicity_descriptors))  | ✅               |
| Phonation                                | Percentage of Unvoiced Frames           | Fraction of pitch frames detected as unvoiced                                                        | %          | N/A                                                                                                                                                         | No              |
| Phonation                                | Number of Voice Breaks                  | Count of interruptions in the fundamental period during sustained phonation                          | --         | N/A                                                                                                                                                         | No              |
| Phonation                                | Degree of Voice Breaks                  | Total duration of voice breaks relative to total signal duration                                     | %          | N/A                                                                                                                                                         | No              |
| Phonation                                | Hammarberg Index                        | Difference between dominant frequencies in two spectral ranges (0–2000 Hz and 2000–5000 Hz)          | Hz         | N/A                                                                                                                                                         | No              |
| Phonation                                | Spectral Slope                          | Slope of the long-term average spectrum                                                              | dB/octave  | Praat Parselmouth ([docs](https://sensein.group/senselab/senselab/audio/tasks/features_extraction/praat_parselmouth.html#extract_slope_tilt))               | ✅               |
| Phonation                                | Spectral Tilt                           | Tilt of the regression line through the long-term average spectrum                                   | --         | Praat Parselmouth ([docs](https://sensein.group/senselab/senselab/audio/tasks/features_extraction/praat_parselmouth.html#extract_slope_tilt))               | ✅               |
| Phonation                                | Cepstral Peak Prominence                | Integrative measure of temporal aperiodicity and spectral variation                                  | dB         | Praat Parselmouth ([docs](https://sensein.group/senselab/senselab/audio/tasks/features_extraction/praat_parselmouth.html#extract_cpp_descriptors))          | ✅               |
| Phonation                                | H1–H2                                   | Difference between the levels of the first two harmonics                                             | dB         | N/A                                                                                                                                                         | No              |
| Phonation                                | H1*-H2*                                 | Difference between the first two harmonics after removing formant influence                          | dB         | N/A                                                                                                                                                         | No              |
| Phonation                                | Harmonic Richness Factor                | Amplitude relationship between the fundamental and higher harmonics                                  | dB         | N/A                                                                                                                                                         | No              |
| Phonation                                | Parabolic Spectral Parameter            | Quantifies the spectral decay of the voice source                                                    | --         | N/A                                                                                                                                                         | No              |
| Phonation                                | Open Quotient                           | Ratio of the open phase of the glottal pulse to the fundamental period                               | --         | N/A                                                                                                                                                         | No              |
| Phonation                                | Closing Quotient                        | Ratio of the glottal closing phase to the fundamental period                                         | --         | N/A                                                                                                                                                         | No              |
| Phonation                                | Speed Quotient                          | Ratio between the durations of glottal opening and closing phases                                    | --         | N/A                                                                                                                                                         | No              |
| Phonation                                | Normalized Amplitude Quotient           | Ratio between the amplitude of the airflow and the peak flow derivative, normalized by period length | --         | N/A                                                                                                                                                         | No              |
| Articulation                             | Formant Frequencies                     | Center frequencies of vocal tract resonance peaks                                                    | Hz         | Praat Parselmouth ([docs](https://sensein.group/senselab/senselab/audio/tasks/features_extraction/praat_parselmouth.html#measure_f1f2_formants_bandwidths)) | ✅               |
| Articulation                             | Formant Bandwidths                      | Width of the spectral peak (3 dB down from the resonance peak)                                       | Hz         | Praat Parselmouth ([docs](https://sensein.group/senselab/senselab/audio/tasks/features_extraction/praat_parselmouth.html#measure_f1f2_formants_bandwidths)) | ✅               |
| Articulation                             | Formant Slopes                          | Rate of change in formant frequencies over time                                                      | Hz/ms      | N/A                                                                                                                                                         | No              |
| Articulation                             | Vocal Tract Coordination                | Cross-correlation between formant trajectories at set time delays                                    | --         | N/A                                                                                                                                                         | No              |
| Articulation                             | Vowel Space Area                        | Area of the quadrilateral defined by the four corner vowels in the F1–F2 space                       | --         | N/A                                                                                                                                                         | No              |
| Articulation                             | Formant Centralization Ratio (FCR)      | Ratio combining F1 and F2 values of corner vowels (/a/, /u/, /i/) as defined in the literature       | --         | N/A                                                                                                                                                         | No              |
| Articulation                             | Vowel Articulation Index (VAI)          | Reciprocal of the Formant Centralization Ratio                                                       | --         | N/A                                                                                                                                                         | No              |
| Articulation                             | Goodness of Pronunciation               | Posterior probabilities from an acoustic model reflecting pronunciation quality                      | --         | N/A                                                                                                                                                         | No              |
| Articulation                             | Wideband Perceptual Estimation of Speech Quality (PESQ) | Objective measure of speech quality based on perceptual modeling                                | --       | Torchaudio-SQUIM ([docs](https://sensein.group/senselab/senselab/audio/tasks/features_extraction/torchaudio_squim.html#extract_objective_quality_features_from_audios)) | ✅               |
| Articulation                             | Short-Time Objective Intelligibility (STOI)              | Predicts speech intelligibility by comparing short-time temporal envelopes of reference and degraded signals | --       | Torchaudio-SQUIM ([docs](https://sensein.group/senselab/senselab/audio/tasks/features_extraction/torchaudio_squim.html#extract_objective_quality_features_from_audios)) | ✅               |
| Articulation                             | Scale-Invariant Signal-to-Distortion Ratio (SI-SDR)      | Signal fidelity measure that is invariant to signal scale                                       | dB       | Torchaudio-SQUIM ([docs](https://sensein.group/senselab/senselab/audio/tasks/features_extraction/torchaudio_squim.html#extract_objective_quality_features_from_audios)) | ✅               |
| Articulation                             | Mean Opinion Score (MOS)                  | Subjective estimate of audio quality rated by a neural network model trained on human ratings   | --       | Torchaudio-SQUIM ([docs](https://sensein.group/senselab/senselab/audio/tasks/features_extraction/torchaudio_squim.html#extract_subjective_quality_features_from_audios)) | ✅               |
| Spectral                                 | Spectral Gravity                        | Spectral centroid (center of gravity) of the signal                                                  | Hz         | Praat Parselmouth ([docs](https://sensein.group/senselab/senselab/audio/tasks/features_extraction/praat_parselmouth.html#extract_spectral_moments))         | ✅               |
| Spectral                                 | Spectral Deviation                      | Spread of spectral energy around the centroid (second moment)                                        | Hz         | Praat Parselmouth ([docs](https://sensein.group/senselab/senselab/audio/tasks/features_extraction/praat_parselmouth.html#extract_spectral_moments))         | ✅               |
| Spectral                                 | Spectral Skewness                       | Asymmetry of the spectral energy distribution (third moment)                                         | Hz         | Praat Parselmouth ([docs](https://sensein.group/senselab/senselab/audio/tasks/features_extraction/praat_parselmouth.html#extract_spectral_moments))         | ✅               |
| Spectral                                 | Spectral Kurtosis                       | Flatness (peakedness) of the spectral distribution (fourth moment)                                   | Hz         | Praat Parselmouth ([docs](https://sensein.group/senselab/senselab/audio/tasks/features_extraction/praat_parselmouth.html#extract_spectral_moments))         | ✅               |
| Spectral                                 | Mel Frequency Cepstral Coefficients     | Multivariate spectral representation based on the Mel frequency scale                                | --         | Torchaudio ([docs](https://sensein.group/senselab/senselab/audio/tasks/features_extraction/torchaudio.html#extract_mfcc_from_audios))                       | ✅               |
| Spectral                                 | Linear Predictive Cepstral Coefficients | Cepstral coefficients derived through Linear Predictive Coding                                       | --         | N/A                                                                                                                                                         | No              |
| Spectral                                 | Perceptual Linear Prediction            | Spectral representation based on the Bark scale with equal-loudness pre-emphasis                     | --         | N/A                                                                                                                                                         | No              |


Beyond the descriptors listed below, users can extract additional acoustic representations such as:

- [OpenSMILE features](https://sensein.group/senselab/senselab/audio/tasks/features_extraction/opensmile.html#extract_opensmile_features_from_audios)
- [Spectrograms](https://sensein.group/senselab/senselab/audio/tasks/features_extraction/torchaudio.html#extract_spectrogram_from_audios)
- [Mel spectrograms](https://sensein.group/senselab/senselab/audio/tasks/features_extraction/torchaudio.html#extract_mel_spectrogram_from_audios)
- [Mel filterbanks](https://sensein.group/senselab/senselab/audio/tasks/features_extraction/torchaudio.html#extract_mel_filter_bank_from_audios)
  ([from spectrograms](https://sensein.group/senselab/senselab/audio/tasks/features_extraction/torchaudio.html#extract_mel_filter_bank_from_spectrograms))
- [Pitch values](https://sensein.group/senselab/senselab/audio/tasks/features_extraction/torchaudio.html#extract_pitch_from_audios)

### SQUIM objective quality over windows

`extract_objective_quality_features_from_audios` reads PESQ, STOI and SI-SDR over fixed windows of a
span of each recording and reports the median over the windows:

```python
extract_objective_quality_features_from_audios(
    audios,
    window_s=10.0,      # None reads the span in one pass
    min_window_s=3.0,   # a shorter trailing remainder folds into the previous window
    start_s=None,       # span start, default 0
    end_s=None,         # span end, default the recording's duration
    floor_s=0.0,        # a shorter span returns NaN with windows_n == 0; 0 reads every span
    device=None,
)
```

Each result carries `stoi`, `pesq` and `si_sdr` (the medians), `windows` (one
`{start_s, end_s, stoi, pesq, si_sdr}` per window), `windows_n` and `span_s`. A span outside
`0 <= start_s < end_s <= duration`, an empty one included, raises a `ValueError`. Every non-empty span is
read by default. Values from spans under about 0.5 s vary more than those from 10 s windows
([#614](https://github.com/sensein/senselab/issues/614)); set `floor_s` for a cut-off. `extract_features_from_audios` takes the same
keys as a dict, `torchaudio_squim={"window_s": None}`. Triage's `task_squim` plans its windows with the
same `plan_windows`, dropping rather than folding a short remainder.


**Note:** This section is actively under development. Coming updates will address usability, efficiency, clarity, robustness, and overall effectiveness. We welcome any feedback—feel free to reach out via email at [fabiocat@mit.edu](mailto:fabiocat@mit.edu) or open an issue on [GitHub](https://github.com/sensein/senselab/issues).

## SpeechScore (ClearerVoice-Studio)

Eighteen speech-quality metric families, in an isolated subprocess venv. From
[ClearerVoice-Studio](https://github.com/modelscope/ClearerVoice-Studio) (Apache-2.0); it has no pip
distribution, so it arrives as a sparse git clone at a pinned commit, which is also what pins its
three MOS predictors' weights.

**Four need no reference** — `DNSMOS`, `NISQA`, `DISTILL_MOS`, `SRMR` — which is what makes this usable
on a real recording. The other fourteen (`PESQ`, `NB_PESQ`, `STOI`, `SISDR`, `SNR`, `SSNR`,
`FWSEGSNR`, `LSD`, `LLR`, `CSIG`, `CBAK`, `COVL`, `MCD`, `BSSEval`) compare against a clean signal.

```python
from senselab.audio.tasks.features_extraction import extract_speechscore_metrics_from_audios

# No reference: the four predictors, on any recording.
scores = extract_speechscore_metrics_from_audios(audios)

# With a reference: everything, or a named subset.
scores = extract_speechscore_metrics_from_audios(
    audios, reference_audios=clean, metrics=["PESQ", "STOI", "DNSMOS"]
)
```

One dict per audio, keyed by metric name. `DNSMOS` returns `SIG`/`BAK`/`OVRL`/`P808_MOS`, `NISQA`
returns `mos_pred` plus four impairment dimensions, `BSSEval` returns `ISR`/`SAR`/`SDR`; the rest are
scalars. `SPEECHSCORE_METRICS` is the full table, with each metric's sub-fields and whether it needs a
reference.

**Asking for a reference-requiring metric without a reference raises.** Upstream would compute it
against a zero-padded copy of the test signal and return a plausible number — the classification is
senselab's own for that reason, since upstream's `intrusive` attribute is never read by its own code
and is inverted for three metrics.

`NISQA`, `DNSMOS` and `DISTILL_MOS` are neural and dominate the cost; drop them, or raise `timeout_s`,
if eighteen metrics over a long recording exceeds the default ceiling. Windowing is not offered:
upstream's windowed branch raises `NameError`.

Design, the pin, and the two constraints the worker has to satisfy to import it at all:
`specs/20260819-clearvoice-integration/design.md` §9.


## Phonetic posteriorgrams: sparse storage and phone boundaries

`extract_ppgs_from_audios` runs the ppgs `mel` model (float32; CPU, MPS or CUDA) over windows aligned
to ppgs' own chunk grid, so memory stays bounded for long recordings and the result equals a one-call
run. The checkpoint is loaded from the commit `ppgs_checkpoint()` resolves (`ppgs_model_revision()`
returns it for provenance), never through `refs/main`. `sparsify_ppg` stores the top phones per frame as a `SparsePPG` (COO arrays, `.save`/`.load`).
`ppg_phone_events` turns a posteriorgram into phone events with sub-frame onsets/offsets, transition
widths and logistic-equivalent sigmas; `ppg_boundary_probability` gives a continuous boundary signal.
`phone_rate_by_speaker`, `phone_class_duration_stats`, `turn_transition_timing` and `filler_support`
summarise events against speaker spans. Definitions and measurements:
`specs/20261017-104500-sparse-ppg-boundaries/design.md`.

### Praat: pitch-range rule, CPP method, voicing, and senselab 1.3's rules

Every Praat measure that needs a pitch range (pitch, intensity, HNR, slope and tilt, formants,
spectral moments, jitter, shimmer) takes it from `extract_pitch_values`, which offers three rules:

| `pitch_range_rule` | Range |
|---|---|
| `"narrowing"` (default) | From this recording's own percentiles inside `search_floor_hz`–`search_ceiling_hz` |
| `"binned"` | senselab 1.3: 60–250 Hz if the trimmed mean of a 50–600 Hz pass is below 170 Hz, otherwise 100–500 Hz (`binned_*` settings) |
| `"fixed"` | `search_floor_hz`–`search_ceiling_hz` itself, e.g. 50–1200 Hz |

`cpp_method="frames"` (default) pools every frame with `extract_cpp_descriptors`;
`cpp_method="voiced_intervals"` is senselab 1.3's method, Praat's own `Get CPPS` per voiced interval
with values of 4 dB or less dropped (`extract_cpp_descriptors_voiced_intervals`,
`VoicedIntervalCppSettings`).

`pitch_voicing_threshold` and `pitch_silence_threshold` set Praat's voicing and silence thresholds
for the range's wide pass and for the pass that mean and SD F0 come from. They default to Praat's own
0.45 and 0.03. A higher voicing threshold calls fewer unvoiced frames voiced and drops some voiced
ones, so the right value depends on the recordings: in tests held out by speaker
(sensein/b2aiprep#373), 0.65 was best on clinical and home recordings, where breath and noise
otherwise get called voiced, and Praat's 0.45 on clean laboratory speech, where false voicing is near
zero at any threshold.

senselab 1.3's Praat feature rules are the binned pitch range and voiced-interval CPP:

```python
from senselab.audio.tasks.features_extraction.praat_parselmouth import (
    extract_praat_parselmouth_features_from_audios,
)

[features] = extract_praat_parselmouth_features_from_audios(
    [audio],
    pitch_range_rule="binned",
    search_floor_hz=50.0,
    search_ceiling_hz=600.0,
    cpp_method="voiced_intervals",
)
```

These options cover feature extraction only. senselab 1.3's `resample_audios` also low-passed 16 kHz
audio at 7.9 kHz, even from 16 kHz to 16 kHz, which is not part of them. So they reproduce 1.3's
values exactly only on 16 kHz audio prepared that way (`resample_audios(..., 16000, lowcut=7900.0)`).
For other source rates 1.3 designed that filter at the target rate and used a different resampler, so
this does not reproduce its conversion there; on audio from the current conversion the features
follow 1.3's rules but differ by the conversion.

Through `extract_features_from_audios`, pass the same keys in `parselmouth={...}`. The settings are
part of the cache key of both functions, so one `cache_dir` can hold results under several settings.

Notes on these options:

- **Why the 1.3 rules are kept:** so values computed with senselab 1.3 can be recomputed. The binned
  rule's two ranges follow Vogel et al. 2009, https://doi.org/10.3758/BRM.41.2.318.
- **`"binned"` with no voiced frame:** 1.3's rule has no empty-contour guard. With no voiced frame,
  or a contour of one value, the trimmed mean is NaN, the threshold test is false and the high range
  (100–500 Hz) is returned with `pitch_failed` 0, so the measures that use the range are computed on
  that recording. This is kept because 1.3 computed it so; check `pitch_frames` (0) to find these
  recordings.
- **`"voiced_intervals"` is operation for operation 1.3,** including a failure of Praat's
  `To PowerCepstrogram` making the whole recording's CPP NaN. `cepstral_peak_prominence_frames` then
  counts voiced intervals, not frames.
- **`VoicedIntervalCppSettings` is separate from `CppsSettings`:** triage records `CppsSettings` field
  by field, so new fields there would change what existing runs recorded.
- **Invalid settings raise `ValueError`** before any analysis: an unknown `pitch_range_rule` or
  `cpp_method`, a range whose floor is not below its ceiling, or a threshold outside 0–1. A failed
  analysis, by contrast, returns NaN with `pitch_failed` 1.
- **The cache key:** joblib hashes a cached function's code and arguments, not the values a closure
  captures. So both functions pass every setting the closure reads as an argument (`settings_key`);
  without it, a cache filled under one setting would answer for another. The cached functions changed
  with these options, so existing caches are recomputed once.
