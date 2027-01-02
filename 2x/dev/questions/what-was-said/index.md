# What was said, and when?

A transcript divided into segments and words, each with its start and end time, and the word error rate against a reference transcript, or how far two recognizers' transcripts agree when there is none. In a conversation, what each utterance does and how each speaker manages their turns.

## Tasks

| Task | What it gives |
|---|---|
| [`audio.speech_to_text`](../../tasks/audio.speech_to_text.html) | What was said: the text, divided into segments and, by default, words, each with its start and end time. |
| [`audio.align`](../../tasks/audio.align.html) | The same words, each placed where it is spoken in the audio. |
| [`metrics.asr_agreement`](../../tasks/metrics.asr_agreement.html) | The word count of each transcript, the primary scored against the secondary (`inter_system_wer`), the word edits over the longer count (`inter_system_disagreement`) and the primary's word confidences, over the whole recording. |
| [`metrics.expected_words`](../../tasks/metrics.expected_words.html) | What was said of each expected word (`status`): it was said `as_expected`, `replaced` by another word, or `left_out`. |
| [`audio.word_consensus`](../../tasks/audio.word_consensus.html) | One transcript of the recording, with every word that any recognizer read. |
| [`text.dialogue_acts`](../../tasks/text.dialogue_acts.html) | What each utterance does: asks, states, directs, agrees, thanks and so on, with a confidence. |
| [`text.turn_markers`](../../tasks/text.turn_markers.html) | Per turn: discourse markers, hedges, pronouns, politeness strategies and the share of content words taken up from the other speaker. |
| [`text.embeddings`](../../tasks/text.embeddings.html) | A vector that places one text in the model's space: texts with similar meaning are close. |
| [`text.syntax`](../../tasks/text.syntax.html) | One row for the text: `words` and `sentences`, `mean_words_per_sentence`, a count of the tokens of each universal part of speech (`pos_*`, punctuation and symbols included), `clauses` and `clauses_per_sentence`, and `mattr`, the moving-average type-token ratio over `mattr_window` words, with `mattr_too_short`. |

Also useful here: [`metrics.wer`](../../tasks/metrics.wer.html), [`metrics.mer`](../../tasks/metrics.mer.html), [`metrics.wil`](../../tasks/metrics.wil.html), [`metrics.wip`](../../tasks/metrics.wip.html), [`metrics.cer`](../../tasks/metrics.cer.html), [`audio.unwritten_speech`](../../tasks/audio.unwritten_speech.html), [`text.decide`](../../tasks/text.decide.html).

## Ready-made pipelines

- [`speech_pii` pipeline](../../pipelines.html#speech_pii): Share video or audio recordings of speech with the words that identify a person removed. **It does not remove every name.** A word that the recognizer does not write is not searched. In three meetings of four people that was 21 % of the words spoken. The pipeline also silences speech with no written word near it and speech of several people at once, whatever is said there, and even so 60 % of the unwritten words stayed audible. The identifier, Gemma 4 31B (`google/gemma-4-31B-it-qat-w4a16-ct`) with its packaged instruction, is asked for what the HIPAA Safe Harbor rule lists: names of people, places smaller than a state, dates, ages over 89, contact details, ID numbers, employers, schools, and institutions, rare conditions, and other things that single a person out. It can miss a person. Countries and states are left in on purpose; other companies and characters of fiction are not asked for.

## Example

Example (`docs_site/examples/what-was-said.py`), reading the public [sensein/senselab-examples](https://huggingface.co/datasets/sensein/senselab-examples) dataset at a pinned commit:

```python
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
```

Output, recorded by [CI run](https://github.com/sensein/senselab/actions/runs/53281290186) on `2027-01-02T10:03:31+00:00`: senselab `fef9474bce5c` (built from `fef9474bce5c`), dataset revision `427e01a65937`; calls: `audio.speech_to_text` v`1` on `transformers` v`14` (`cpu`, model `openai/whisper-large-v3-turbo@41f01f3fe87f28c78e2fbf8b568835947dd65ed9`, the default).

```text
but there is always a stronger sense of life when the sun is brilliant after rain and now he is pouring down his beams and making sparkles among the wet straw and lighting up every patch of vivid green moss on the red tiles of the cowshed and turning even the muddy water that is hurrying along the channel to the drain into a mirror for the yellow-billed ducks who are seizing the opportunity of getting a drink with as much body in it as possible
BUT THERE IS ALWAYS A STRONGER SENSE OF LIFE WHEN THE SUN IS BRILLIANT AFTER RAIN AND NOW HE IS POURING DOWN HIS BEAMS AND MAKING SPARKLES AMONG THE WET STRAW AND LIGHTING UP EVERY PATCH OF VIVID GREEN MOSS ON THE RED TILES OF THE COW SHED AND TURNING EVEN THE MUDDY WATER THAT IS HURRYING ALONG THE CHANNEL TO THE DRAIN INTO A MIRROR FOR THE YELLOW BILLED DUCKS WHO ARE SEIZING THE OPPORTUNITY OF GETTING A DRINK WITH AS MUCH BODY IN IT AS POSSIBLE
```