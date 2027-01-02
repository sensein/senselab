# How does the voice sound: pitch, loudness, voice quality, breathiness?

Fundamental frequency (pitch), intensity and loudness, jitter and shimmer, harmonics-to-noise ratio, formants, spectral slope and tilt, and openSMILE's eGeMAPS set, over the whole recording or frame by frame.

## Tasks

| Task | What it gives |
|---|---|
| [`signal.envelope`](../../tasks/signal.envelope.html) | How loud the signal is over time (Hilbert or RMS envelope), optionally in dB relative to full scale. |
| [`signal.spectrum`](../../tasks/signal.spectrum.html) | Spectral measures per window: band power, roll-off, dominant frequency, spectral entropy. |
| [`signal.spectrogram`](../../tasks/signal.spectrogram.html) | Power per frame: bins (`linear`), mel bands (`mel`) or MFCC coefficients (`mfcc`). |
| [`signal.mel_filter_bank`](../../tasks/signal.mel_filter_bank.html) | The bins weighted into HTK mel bands, one column per band. |
| [`signal.track_movement`](../../tasks/signal.track_movement.html) | How a track, such as a pitch or a level, moves within each span: the largest `rise` from a value to a later one, the largest `fall`, the `largest_step` from one reading to the next, and the `median`, `lowest`, and `highest` value. |
| [`signal.synchrony`](../../tasks/signal.synchrony.html) | The Pearson correlation of `first` with `second` at each lag, over the whole series or in windows, with the mean `\|r\|` of circular shifts of `second` and the share of them that reach `\|r\|`. |
| [`signal.loudness`](../../tasks/signal.loudness.html) | The integrated loudness of the whole recording, K-weighted and gated as in ITU-R BS.1770-4. |
| [`audio.voice_features`](../../tasks/audio.voice_features.html) | Acoustic voice measures over the whole recording: pitch (f0), intensity, jitter, shimmer, harmonics-to-noise ratio, formants, spectral shape, cepstral peak prominence (CPP), and speech rate; with openSMILE, the 88 eGeMAPS measures, including voiced and unvoiced segment rates and lengths. |
| [`labels.entrainment`](../../tasks/labels.entrainment.html) | Whether a speaker's measurements, such as mean pitch per turn, move toward and with those of the turn they answer: proximity, convergence and synchrony, each with a surrogate mean and a p-value. |

Also useful here: [`audio.embeddings`](../../tasks/audio.embeddings.html), [`signal.summarize`](../../tasks/signal.summarize.html).

## Example

Example (`docs_site/examples/how-the-voice-sounds.py`), reading the public [sensein/senselab-examples](https://huggingface.co/datasets/sensein/senselab-examples) dataset at a pinned commit:

```python
"""How the voice sounds: pitch, jitter, shimmer and HNR of a synthetic sustained vowel made at 120 Hz."""
# runs-on: cpu

from huggingface_hub import hf_hub_download

import senselab as sl

vowel_file = hf_hub_download(
    "sensein/senselab-examples",
    "audio/sustained_vowel_synthetic.wav",
    repo_type="dataset",
    revision="427e01a65937e8b0996a038afb9178a8ea3b8332",
)
vowel = sl.signal.resample(vowel_file, target_rate=16000).outputs["series"]
measures = ["mean_f0_hertz", "local_jitter", "local_shimmer", "mean_hnr_db"]
features = sl.audio.voice_features(vowel, features=measures).outputs["features"]
for name, unit, value in zip(features.value_names, features.value_units, features.values[0], strict=True):
    print(f"{name}: {value:.4g} {unit}")
```

Output, recorded by [CI run](https://github.com/sensein/senselab/actions/runs/53281290186) on `2027-01-02T09:58:46+00:00`: senselab `fef9474bce5c` (built from `fef9474bce5c`), dataset revision `427e01a65937`; calls: `signal.resample` v`5` on `numpy-sinc` v`5` (`cpu`); `audio.voice_features` v`2` on `praat` v`8` (`cpu`).

```text
mean_f0_hertz: 120 Hz
local_jitter: 0.004402 1
local_shimmer: 0.07673 1
mean_hnr_db: 14.49 dB
```