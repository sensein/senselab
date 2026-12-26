"""Who is speaking, and when: the speaker turns of a two-person conversation."""
# runs-on: cpu; needs HF_TOKEN (the pyannote model is gated)

from huggingface_hub import hf_hub_download

import senselab as sl

conversation = hf_hub_download(
    "sensein/senselab-examples",
    "audio/conversation_two_speakers.flac",
    repo_type="dataset",
    revision="427e01a65937e8b0996a038afb9178a8ea3b8332",
)
reference = hf_hub_download(
    "sensein/senselab-examples",
    "text/conversation_two_speakers.rttm",
    repo_type="dataset",
    revision="427e01a65937e8b0996a038afb9178a8ea3b8332",
)
turns = sl.audio.diarize(conversation, num_speakers=2).outputs["turns"]
for label, start, end in zip(turns.label, turns.start_ns, turns.end_ns, strict=True):
    print(f"{label}: {start / 1e9:.2f}-{end / 1e9:.2f} s")
print(open(reference, encoding="utf-8").read())  # the reference turns
