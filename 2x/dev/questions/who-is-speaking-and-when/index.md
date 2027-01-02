# Who is speaking, and when?

Speaker turns with start and end times, voice embeddings that tell speakers apart, and scores for comparing a voice with a person's enrolled voice. From a timed transcript, each speaker's turns, talk time and overlaps.

## Tasks

| Task | What it gives |
|---|---|
| [`audio.diarize`](../../tasks/audio.diarize.html) | Who speaks when: one interval per speaker turn, labeled by an anonymous speaker label. |
| [`audio.embeddings`](../../tasks/audio.embeddings.html) | A vector that places the recording in the model's space: recordings that sound alike are close. |
| [`audio.speaker_enrollment`](../../tasks/audio.speaker_enrollment.html) | One reference vector for a speaker, pooled from their recordings. |
| [`audio.speaker_similarity`](../../tasks/audio.speaker_similarity.html) | How alike two voice embeddings are. |
| [`audio.embedding_mean`](../../tasks/audio.embedding_mean.html) | The mean of a set of embeddings. |
| [`audio.embedding_centre`](../../tasks/audio.embedding_centre.html) | The embedding with the center subtracted. |
| [`audio.separate`](../../tasks/audio.separate.html) | The two voices the model separated, as two channels of one recording. |
| [`signal.group_embeddings`](../../tasks/signal.group_embeddings.html) | The group of each embedding, such as one per person: `label` where it is clearly in one, else a `status` of `unsure` or `left_out` with its `reason`. |
| [`signal.reduce`](../../tasks/signal.reduce.html) | Each embedding in fewer dimensions, by principal components, in the order given: `source` is the place of its value in the list, from 0, and `row` its row in that value, always 0 for an `Embedding`. |
| [`signal.select_embeddings`](../../tasks/signal.select_embeddings.html) | The rows that fulfill the rule, whole and in their order, with all their columns. |
| [`audio.speaker_roles`](../../tasks/audio.speaker_roles.html) | When each voice type of the model is heard, in the model's own labels: `child`, `adult` and `both` with `whisper-child-adult`; `KCHI` (the child who wears the recorder), `OCH` (another child), `MAL` (a man) and `FEM` (a woman) with `vtc`. |
| [`audio.backchannels`](../../tasks/audio.backchannels.html) | Short stretches of one speaker's speech whose midpoint lies inside another speaker's turn. |
| [`audio.turn_taking`](../../tasks/audio.turn_taking.html) | For each of two speakers, who is projected to hold the floor 0 to 0.6 s and 0.6 to 2 s ahead (`p_now`, `p_future`), whether they are speaking (`vad`) and whether they give a backchannel now (`p_bc`). |
| [`audio.turn_taking_events`](../../tasks/audio.turn_taking_events.html) | Each change of speaker: the gap, and whether the projection foresaw who takes the floor. |
| [`video.active_speaker`](../../tasks/video.active_speaker.html) | The rows given, with `speaking_score` for each: how much the face looks and sounds like the one speaking, as a logit. |
| [`labels.floor_transfers`](../../tasks/labels.floor_transfers.html) | The gap or overlap at every change of speaker between consecutive turns. |
| [`labels.overlaps`](../../tasks/labels.overlaps.html) | Where two speakers' spans overlap, whether the overlap is competitive and who keeps speaking. |
| [`text.turns`](../../tasks/text.turns.html) | The transcript divided into one segment per turn or backchannel, in start order. |

Also useful here: [`signal.select_rows`](../../tasks/signal.select_rows.html), [`signal.spans`](../../tasks/signal.spans.html), [`metrics.der`](../../tasks/metrics.der.html), [`metrics.eer`](../../tasks/metrics.eer.html).

## Ready-made pipelines

- [`voice_activity` pipeline](../../pipelines.html#voice_activity): Find where anyone is speaking in a recording, for talk time or to cut out silence.

## Example

Example (`docs_site/examples/who-is-speaking-and-when.py`), reading the public [sensein/senselab-examples](https://huggingface.co/datasets/sensein/senselab-examples) dataset at a pinned commit:

```python
"""Who is speaking, and when: the speaker turns of a two-person conversation."""
# runs-on: cpu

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
turns = sl.audio.diarize(conversation).outputs["turns"]
for label, start, end in zip(turns.label, turns.start_ns, turns.end_ns, strict=True):
    print(f"{label}: {start / 1e9:.2f}-{end / 1e9:.2f} s")
print(open(reference, encoding="utf-8").read())  # the reference turns
```

Output, recorded by [CI run](https://github.com/sensein/senselab/actions/runs/53281290186) on `2027-01-02T10:04:33+00:00`: senselab `fef9474bce5c` (built from `fef9474bce5c`), dataset revision `427e01a65937`; calls: `audio.diarize` v`2` on `sortformer` v`2` (`cpu`, model `nvidia/diar_streaming_sortformer_4spk-v2@84edd514b8ef68004c10086918cd62f2148cbd59`, the default).

```text
speaker_0: 0.40-2.88 s
speaker_1: 4.48-5.52 s
speaker_1: 6.72-9.60 s
speaker_0: 9.76-15.52 s
speaker_1: 17.04-17.84 s
speaker_1: 18.16-18.88 s
speaker_1: 19.52-20.80 s
speaker_0: 22.08-24.16 s
speaker_1: 26.16-27.20 s
speaker_1: 28.24-31.92 s
speaker_0: 32.24-33.28 s
speaker_0: 33.44-35.44 s
speaker_0: 36.16-37.12 s
speaker_1: 38.48-39.04 s
speaker_1: 39.60-41.44 s
SPEAKER conversation_two_speakers 1 0.000 3.275 <NA> <NA> A <NA> <NA>
SPEAKER conversation_two_speakers 1 3.875 5.925 <NA> <NA> B <NA> <NA>
SPEAKER conversation_two_speakers 1 9.300 6.625 <NA> <NA> A <NA> <NA>
SPEAKER conversation_two_speakers 1 16.825 4.410 <NA> <NA> B <NA> <NA>
SPEAKER conversation_two_speakers 1 21.635 2.680 <NA> <NA> A <NA> <NA>
SPEAKER conversation_two_speakers 1 25.515 6.755 <NA> <NA> B <NA> <NA>
SPEAKER conversation_two_speakers 1 31.970 5.215 <NA> <NA> A <NA> <NA>
SPEAKER conversation_two_speakers 1 37.885 4.020 <NA> <NA> B <NA> <NA>
```