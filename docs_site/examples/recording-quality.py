"""Recording quality: noise and reverberation of a noisy recording, and the faults of a clipped telephone one."""
# runs-on: cpu; needs HF_TOKEN for the gated Brouhaha model

from _dataset import fetch

import senselab as sl

frames = sl.audio.scene_quality(fetch("audio/read_speech_noisy.flac")).outputs["frames"]
summary = sl.signal.summarize(frames, stats=["mean"]).outputs["summary"]
for name, unit, value in zip(summary.value_names, summary.value_units, summary.values[0], strict=True):
    print(f"{name}: {value:.2f} {unit}")

faults = sl.signal.qc(fetch("audio/read_speech_telephone.wav")).outputs
print(f"{len(faults['clipping'].start_ns)} clipped runs")
