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
