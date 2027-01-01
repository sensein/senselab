"""When a red square is on the screen of a made-up video, as the model of `localize_events` answers."""
# runs-on: gpu

import json
from pathlib import Path

from huggingface_hub import hf_hub_download
from senselab.pipelines import localize_events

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
asked = {
    "instruction": "List every interval in which one of the labels below occurs.",
    "labels": {"red square": "a red square is on the screen"},
}
sl.use(config=sl.RunConfig(settings={"pipelines": {"localize_events": asked}}))
results = sl.run(localize_events.build(), sl.Dataset.from_records([{"id": "clip", "inputs": {"video": Path(video)}}]))
found = results.outputs("segments")["clip"]
print("The model found:")
for label, start, end in zip(found.label, found.start_ns, found.end_ns, strict=True):
    print(f"{start / 1e9:5.1f} to {end / 1e9:5.1f} s  {label}")
print("The square was drawn:")
for event in json.loads(Path(reference).read_text("utf-8"))["events"]:
    print(f"{event['start_s']:5.1f} to {event['end_s']:5.1f} s")
