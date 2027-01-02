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
# The license of the Brouhaha model puts conditions on its use, so senselab asks you to allow it.
sl.use(config=sl.RunConfig(licenses=sl.LicensePolicy(accept={"pyannote/brouhaha"})))
frames = sl.audio.scene_quality(noisy).outputs["frames"]
summary = sl.signal.summarize(frames, stats=["mean"]).outputs["summary"]
for name, unit, value in zip(summary.value_names, summary.value_units, summary.values[0], strict=True):
    print(f"{name}: {value:.2f} {unit}")

faults = sl.signal.qc(telephone).outputs
print(f"{len(faults['clipping'].start_ns)} clipped runs")
