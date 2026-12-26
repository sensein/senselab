"""What was said: a transcript of read speech, beside its reference text."""
# runs-on: cpu

from huggingface_hub import hf_hub_download

import senselab as sl

speech = hf_hub_download(
    "sensein/senselab-examples",
    "audio/read_speech.flac",
    repo_type="dataset",
    revision="427e01a65937e8b0996a038afb9178a8ea3b8332",
)
reference = hf_hub_download(
    "sensein/senselab-examples",
    "text/read_speech.txt",
    repo_type="dataset",
    revision="427e01a65937e8b0996a038afb9178a8ea3b8332",
)
transcript = sl.audio.speech_to_text(speech, language="en").outputs["transcript"]
print(transcript.content)
print(open(reference, encoding="utf-8").read())  # the reference
