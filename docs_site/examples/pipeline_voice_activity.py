"""Where anyone is speaking in a conversation of two people."""
# runs-on: cpu, needs HF_TOKEN

from pathlib import Path

from huggingface_hub import hf_hub_download
from senselab.pipelines import voice_activity

import senselab as sl

conversation = hf_hub_download(
    "sensein/senselab-examples",
    "audio/conversation_two_speakers.flac",
    repo_type="dataset",
    revision="427e01a65937e8b0996a038afb9178a8ea3b8332",
)
recordings = sl.Dataset.from_records([{"id": "conversation", "inputs": {"audio": Path(conversation)}}])
results = sl.run(voice_activity.build(), recordings)
voice = results.outputs("voice")["conversation"]
for start, end in zip(voice.start_ns, voice.end_ns, strict=True):
    print(f"{start / 1e9:5.1f} to {end / 1e9:5.1f} s  someone speaks")
print(f"{sum(voice.end_ns - voice.start_ns) / 1e9:.1f} s of speech")
