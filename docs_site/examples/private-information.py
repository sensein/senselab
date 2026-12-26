"""Private information: the identifying spans of a fictional clinical note."""
# runs-on: gpu (about 43 GB of GPU memory)

from huggingface_hub import hf_hub_download

import senselab as sl

note_file = hf_hub_download(
    "sensein/senselab-examples",
    "text/pii_synthetic_note.txt",
    repo_type="dataset",
    revision="427e01a65937e8b0996a038afb9178a8ea3b8332",
)
reference = hf_hub_download(
    "sensein/senselab-examples",
    "text/pii_synthetic_note.json",
    repo_type="dataset",
    revision="427e01a65937e8b0996a038afb9178a8ea3b8332",
)
note = open(note_file, encoding="utf-8").read()
spans = sl.text.pii_spans(note).outputs["spans"]
for label, start, end in zip(spans.label, spans.start, spans.end, strict=True):
    print(f"{label:10} {note[start:end]}")
print(open(reference, encoding="utf-8").read())  # the reference spans
