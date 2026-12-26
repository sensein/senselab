"""Who is speaking, and when: the speaker turns of a two-person conversation."""
# runs-on: cpu; needs HF_TOKEN for the gated pyannote model

from _dataset import fetch

import senselab as sl

conversation = fetch("audio/conversation_two_speakers.flac")
turns = sl.audio.diarize(conversation, num_speakers=2).outputs["turns"]
for label, start, end in zip(turns.label, turns.start_ns, turns.end_ns, strict=True):
    print(f"{label}: {start / 1e9:.2f}-{end / 1e9:.2f} s")
print(fetch("text/conversation_two_speakers.rttm").read_text())  # the reference turns
