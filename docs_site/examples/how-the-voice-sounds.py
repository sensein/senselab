"""How the voice sounds: pitch, jitter, shimmer and HNR of a synthetic sustained vowel made at 120 Hz."""
# runs-on: cpu

from _dataset import fetch

import senselab as sl

vowel = sl.signal.resample(fetch("audio/sustained_vowel_synthetic.wav"), target_rate=16000).outputs["series"]
measures = ["mean_f0_hertz", "local_jitter", "local_shimmer", "mean_hnr_db"]
features = sl.audio.voice_features(vowel, features=measures).outputs["features"]
for name, unit, value in zip(features.value_names, features.value_units, features.values[0], strict=True):
    print(f"{name}: {value:.4g} {unit}")
