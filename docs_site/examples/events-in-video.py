"""Events in a video: when the sound events in its soundtrack happen, on the video's timeline."""
# runs-on: cpu

from _dataset import fetch

import senselab as sl

audio = sl.multimodal.demux(fetch("video/events_synthetic.mkv")).outputs["audio"]
scores = sl.audio.classify(audio, win_length_s=1.0, hop_length_s=1.0).outputs["scores"]
top = sl.labels.membership(scores, top_k=1).outputs["labels"]
previous = None
for label, start in zip(top.label, top.start_ns, strict=True):
    if label != previous:  # print each change of the top label
        print(f"{start / 1e9:5.1f} s  {label}")
    previous = label
print(fetch("text/events_synthetic.json").read_text())  # the reference event times
