"""Events in a video: when the sound events in its soundtrack happen, on the video's timeline."""
# runs-on: cpu

from huggingface_hub import hf_hub_download

import senselab as sl

video = hf_hub_download(
    "sensein/senselab-examples",
    "video/events_synthetic.mkv",
    repo_type="dataset",
    revision="427e01a65937e8b0996a038afb9178a8ea3b8332",
)
reference = hf_hub_download(
    "sensein/senselab-examples",
    "text/events_synthetic.json",
    repo_type="dataset",
    revision="427e01a65937e8b0996a038afb9178a8ea3b8332",
)
audio = sl.multimodal.demux(video).outputs["audio"]
scores = sl.audio.classify(audio, win_length_s=1.0, hop_length_s=1.0).outputs["scores"]
top = sl.labels.membership(scores, top_k=1).outputs["labels"]
previous = None
for label, start in zip(top.label, top.start_ns, strict=True):
    if label != previous:  # print each change of the top label
        print(f"{start / 1e9:5.1f} s  {label}")
    previous = label
print(open(reference, encoding="utf-8").read())  # the reference event times
