"""A public video in which a man says his name: what is found, and where the sound is silenced."""
# runs-on: gpu (about 43 GB of GPU memory)

from pathlib import Path

from huggingface_hub import hf_hub_download
from senselab.pipelines import speech_pii

import senselab as sl

video = hf_hub_download(
    "sensein/senselab-examples",
    "video/wikitongues_simon_45s.mp4",
    repo_type="dataset",
    revision="427e01a65937e8b0996a038afb9178a8ea3b8332",
)
results = sl.run(speech_pii.build(), sl.Dataset.from_records([{"id": "talk", "inputs": {"video": Path(video)}}]))
text = results.outputs("transcript")["talk"].content
spans = results.outputs("spans")["talk"]
for label, start, end in sorted(zip(spans.label, spans.start, spans.end, strict=True), key=lambda s: -s[1]):
    text = f"{text[:start]}[{label}]{text[end:]}"  # from the last to the first, so that the places stay right
print(text)
masked = results.outputs("masked")["talk"]
for label, start, end in zip(masked.label, masked.start_ns, masked.end_ns, strict=True):
    print(f"{start / 1e9:5.1f} to {end / 1e9:5.1f} s  silenced: {label}")
