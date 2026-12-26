"""What was said: a transcript of read speech, beside its reference text."""
# runs-on: cpu

from _dataset import fetch

import senselab as sl

transcript = sl.audio.speech_to_text(fetch("audio/read_speech.flac"), language="en").outputs["transcript"]
print(transcript.content)
print(fetch("text/read_speech.txt").read_text())  # the reference
