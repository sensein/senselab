"""Private information: the identifying spans of a fictional clinical note."""
# runs-on: gpu (about 43 GB of GPU memory)

from _dataset import fetch

import senselab as sl

note = fetch("text/pii_synthetic_note.txt").read_text()
spans = sl.text.pii_spans(note).outputs["spans"]
print(spans)
print(fetch("text/pii_synthetic_note.json").read_text())  # the reference spans
