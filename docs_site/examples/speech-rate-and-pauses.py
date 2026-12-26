"""Speech rate and pauses: words per minute and pauses from the word times of a conversation."""
# runs-on: cpu

from huggingface_hub import hf_hub_download

import senselab as sl

PAUSE_S = 0.25  # the shortest gap between words counted as a pause; choose it for your study

conversation = hf_hub_download(
    "sensein/senselab-examples",
    "audio/conversation_two_speakers.flac",
    repo_type="dataset",
    revision="427e01a65937e8b0996a038afb9178a8ea3b8332",
)
transcript = sl.audio.speech_to_text(conversation, language="en").outputs["transcript"]
words = [w for segment in transcript.segments for w in segment.children if w.span is not None]
seconds = (words[-1].span.end_ns - words[0].span.start_ns) / 1e9
gaps = [(b.span.start_ns - a.span.end_ns) / 1e9 for a, b in zip(words, words[1:])]
print(f"{len(words) / seconds * 60:.0f} words per minute over {seconds:.1f} s")
print(f"{sum(g >= PAUSE_S for g in gaps)} pauses of {PAUSE_S * 1000:.0f} ms or more")
