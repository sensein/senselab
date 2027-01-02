# What private information is present, and how is it removed?

The spans of a transcript that identify a person, by category, and a copy of the audio with those words silenced or bleeped, with the masked intervals.

## Tasks

| Task | What it gives |
|---|---|
| [`text.pii_spans`](../../tasks/text.pii_spans.html) | The stretches of a text that identify a person (names, places, dates, contact details, ID numbers, organizations, rare conditions), each with its category and a score. |
| [`audio.redact`](../../tasks/audio.redact.html) | The recording with the identifying words silenced or replaced by a tone. |
| [`audio.mask_spans`](../../tasks/audio.mask_spans.html) | The recording with the stretches silenced or replaced by a tone. |
| [`audio.unwritten_speech`](../../tasks/audio.unwritten_speech.html) | Where someone speaks and no word is written near (`UNRECOGNIZED_SPEECH`). |
| [`text.decide`](../../tasks/text.decide.html) | How probable each option is as the answer to its question. |
| [`text.judge_masking`](../../tasks/text.judge_masking.html) | Each place where a name, place, organization, date, contact detail, or number of somebody is still in the text, with its kind. |
| [`text.pii_patterns`](../../tasks/text.pii_patterns.html) | The stretches of a text that have the form of a contact detail, an identifying number, a numeric date or an age over 89, each with its category and a score. |

Also useful here: [`metrics.span_f1`](../../tasks/metrics.span_f1.html).

## Ready-made pipelines

- [`speech_pii` pipeline](../../pipelines.html#speech_pii): Share video or audio recordings of speech with the words that identify a person removed. **It does not remove every name.** A word that the recognizer does not write is not searched. In three meetings of four people that was 21 % of the words spoken. The pipeline also silences speech with no written word near it and speech of several people at once, whatever is said there, and even so 60 % of the unwritten words stayed audible. The identifier, Gemma 4 31B (`google/gemma-4-31B-it-qat-w4a16-ct`) with its packaged instruction, is asked for what the HIPAA Safe Harbor rule lists: names of people, places smaller than a state, dates, ages over 89, contact details, ID numbers, employers, schools, and institutions, rare conditions, and other things that single a person out. It can miss a person. Countries and states are left in on purpose; other companies and characters of fiction are not asked for.

## Example

Example (`docs_site/examples/private-information.py`), reading the public [sensein/senselab-examples](https://huggingface.co/datasets/sensein/senselab-examples) dataset at a pinned commit:

```python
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
```

Output, recorded by a run on `Linux` on `2026-12-26T18:16:27+00:00`: senselab `c9eeb866ea13` (built from `c9eeb866ea13`), dataset revision `427e01a65937`; calls: `text.pii_spans` v`1` on `vllm` v`1` (`cuda`, model `google/gemma-4-31B-it-qat-w4a16-ct@52f3f65bc7a02d555763bc923bd1d9094898219d`, the default).

**Note: recorded with backend `vllm` v`1`; this build has v`3`.**

```text
DATE_TIME  14 May 2026
PERSON     Jordan Ellison
DATE_TIME  03/04/1982
PERSON     Casey Ellison
CONTACT    617-555-0142
CONTACT    jordan.ellison@example.com
LOCATION   42 Maple Lane, Springfield
LOCATION   01105
ID         MRN-0048213
PERSON     Priya Raman
{
  "entities": [
    {
      "label": "DATE",
      "text": "14 May 2026",
      "start": 13,
      "end": 24
    },
    {
      "label": "NAME",
      "text": "Jordan Ellison",
      "start": 26,
      "end": 40
    },
    {
      "label": "DATE_OF_BIRTH",
      "text": "03/04/1982",
      "start": 46,
      "end": 56
    },
    {
      "label": "NAME",
      "text": "Casey Ellison",
      "start": 101,
      "end": 114
    },
    {
      "label": "PHONE",
      "text": "617-555-0142",
      "start": 125,
      "end": 137
    },
    {
      "label": "EMAIL",
      "text": "jordan.ellison@example.com",
      "start": 139,
      "end": 165
    },
    {
      "label": "ADDRESS",
      "text": "42 Maple Lane, Springfield, MA 01105",
      "start": 176,
      "end": 212
    },
    {
      "label": "ID",
      "text": "MRN-0048213",
      "start": 236,
      "end": 247
    },
    {
      "label": "NAME",
      "text": "Priya Raman",
      "start": 265,
      "end": 276
    }
  ]
}
```

The lines above the JSON are the model's spans, in senselab's categories (`DATE_TIME`, `CONTACT`, `LOCATION`). The JSON is not model output: it is the dataset's reference annotation, which uses finer labels (`DATE`, `DATE_OF_BIRTH`, `PHONE`) and marks the address as one span; the model marks it as two and leaves out the state, `MA`.