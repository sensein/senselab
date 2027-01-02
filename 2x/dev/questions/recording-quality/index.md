# How good is the recording?

Signal-to-noise ratio, room clarity (C50) and speech presence frame by frame, clipping, dropouts, flat stretches and mains hum, the sound events present, and a noise-suppressed copy of the speech. For video, light, sharpness and dark area frame by frame.

## Tasks

| Task | What it gives |
|---|---|
| [`audio.enhance`](../../tasks/audio.enhance.html) | The recording with background noise suppressed. |
| [`audio.scene_quality`](../../tasks/audio.scene_quality.html) | Frame by frame: the probability that speech is present, the signal-to-noise ratio and the room's clarity (C50, how much reverberation blurs speech). |
| [`signal.above_background`](../../tasks/signal.above_background.html) | How far each sample of a track, such as a level, is above the background around it: the percentile you name of the track within the window you name. |
| [`signal.background_level`](../../tasks/signal.background_level.html) | The quietest stretch of each channel of a level track: where it is, its mean level, and how long it is (0 when no stretch could be measured). |
| [`signal.qc`](../../tasks/signal.qc.html) | Runs where the signal is held at its extreme (clipping). |
| [`video.frame_metrics`](../../tasks/video.frame_metrics.html) | Light, contrast, sharpness, color, dark area and letterbox or pillarbox bars of each frame. |
| [`labels.check_rules`](../../tasks/labels.check_rules.html) | True when any rule fires, False when none does. |

Also useful here: [`audio.classify`](../../tasks/audio.classify.html), [`labels.membership`](../../tasks/labels.membership.html), [`audio.speech_probability`](../../tasks/audio.speech_probability.html), [`signal.spectrum`](../../tasks/signal.spectrum.html), [`signal.spectrogram`](../../tasks/signal.spectrogram.html), [`signal.activity`](../../tasks/signal.activity.html), [`signal.loudness`](../../tasks/signal.loudness.html), [`video.describe_scene`](../../tasks/video.describe_scene.html).

## Example

Example (`docs_site/examples/recording-quality.py`), reading the public [sensein/senselab-examples](https://huggingface.co/datasets/sensein/senselab-examples) dataset at a pinned commit:

```python
"""Recording quality: noise and reverberation of a noisy recording, and the faults of a clipped telephone one."""
# runs-on: cpu; needs HF_TOKEN (the Brouhaha model is gated)

from huggingface_hub import hf_hub_download

import senselab as sl

noisy = hf_hub_download(
    "sensein/senselab-examples",
    "audio/read_speech_noisy.flac",
    repo_type="dataset",
    revision="427e01a65937e8b0996a038afb9178a8ea3b8332",
)
telephone = hf_hub_download(
    "sensein/senselab-examples",
    "audio/read_speech_telephone.wav",
    repo_type="dataset",
    revision="427e01a65937e8b0996a038afb9178a8ea3b8332",
)
# The terms of the Brouhaha model are unclear, so senselab asks you to allow it.
sl.use(config=sl.RunConfig(licenses=sl.LicensePolicy(accept={"pyannote/brouhaha"})))
frames = sl.audio.scene_quality(noisy).outputs["frames"]
summary = sl.signal.summarize(frames, stats=["mean"]).outputs["summary"]
for name, unit, value in zip(summary.value_names, summary.value_units, summary.values[0], strict=True):
    print(f"{name}: {value:.2f} {unit}")

faults = sl.signal.qc(telephone).outputs
print(f"{len(faults['clipping'].start_ns)} clipped runs")
```

Output, recorded by [CI run](https://github.com/sensein/senselab/actions/runs/53281290186) on `2027-01-02T10:01:08+00:00`: senselab `fef9474bce5c` (built from `fef9474bce5c`), dataset revision `427e01a65937`; calls: `audio.scene_quality` v`1` on `brouhaha` v`2` (`cpu`, model `pyannote/brouhaha@c93c9b537732dd50c28c0366c73f560c3a7aeb02`, the default); `signal.summarize` v`4` on `numpy` v`4` (`cpu`); `signal.qc` v`2` on `numpy` v`2` (`cpu`).

```text
vad.mean: 0.99 1
snr.mean: 5.97 dB
c50.mean: 54.78 dB
71 clipped runs
```