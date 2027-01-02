# How well does a model do on my data?

Standard error measures against a reference: word error rate, diarization error rate, equal error rate, span F1 and interval and event detection scores. `sl.evaluation` judges on your data ([evaluation reference](../../api/senselab/reference/evaluation.html)): `classification_report` takes predictions made anywhere, such as a classifier of your own, checks the split and gives the scores beside chance; `compare_classifiers` gives the difference between two of them; `compare` runs several tools on your recordings and gives each one's score, the differences between them with intervals over people, and every failure; `check_robustness` says whether a tool runs at all on noisy, clipped, silent, short or oddly formatted recordings, which is not how well it does; `choose_band` suggests the `band` of `signal.group_embeddings` from people you know.

## Tasks

| Task | What it gives |
|---|---|
| [`metrics.wer`](../../tasks/metrics.wer.html) | Word error rate: substituted, deleted and inserted words over the reference's words. |
| [`metrics.mer`](../../tasks/metrics.mer.html) | Match error rate: substituted, deleted and inserted words over the reference's and the inserted words. |
| [`metrics.wil`](../../tasks/metrics.wil.html) | Word information lost: 1 minus the word information preserved (`metrics.wip`). |
| [`metrics.wip`](../../tasks/metrics.wip.html) | Word information preserved: the share of the reference's words that are correct, times that of the hypothesis's words. |
| [`metrics.cer`](../../tasks/metrics.cer.html) | Character error rate: substituted, deleted and inserted characters over the characters of the reference. |
| [`metrics.der`](../../tasks/metrics.der.html) | Diarization error rate: missed speech, false alarm and speaker confusion over the reference's speech time. |
| [`metrics.eer`](../../tasks/metrics.eer.html) | Equal error rate of same-speaker and different-speaker trials scored by cosine. |
| [`metrics.span_f1`](../../tasks/metrics.span_f1.html) | Exact-match F1, precision or recall of found text spans against reference spans, over all labels or one. |
| [`metrics.interval_detection`](../../tasks/metrics.interval_detection.html) | Detection of intervals against reference intervals by temporal overlap. |
| [`metrics.event_detection`](../../tasks/metrics.event_detection.html) | Detection of point events against reference events within a time tolerance. |
| [`metrics.box_detection`](../../tasks/metrics.box_detection.html) | The boxes found, missed, and given falsely in the labeled frames, at one overlap. |
| [`metrics.pose_similarity`](../../tasks/metrics.pose_similarity.html) | How alike the poses are to the labeled ones, or the share of people without one. |
| [`metrics.tracking`](../../tasks/metrics.tracking.html) | How well each track keeps to one person, and each person to one track. |
| [`metrics.resample_error`](../../tasks/metrics.resample_error.html) | Relative RMS error of a resampled series against its reference. |
| [`metrics.cca`](../../tasks/metrics.cca.html) | The mean of the squared canonical correlations of the two sets, over the smaller of the two ranks after centering (the number of canonical correlations): the share of the linear structure one set shares with the other. |
| [`metrics.cka`](../../tasks/metrics.cka.html) | Centered kernel alignment of the two sets: how alike their rows sit against each other, by a linear dot product or an RBF kernel whose squared width is `rbf_width` squared times the median squared distance between rows. |

Also useful here: [`metrics.asr_agreement`](../../tasks/metrics.asr_agreement.html), [`metrics.expected_words`](../../tasks/metrics.expected_words.html), [`audio.word_consensus`](../../tasks/audio.word_consensus.html), [`audio.augment`](../../tasks/audio.augment.html), [`audio.reverberate`](../../tasks/audio.reverberate.html).

## Example

_A worked example on a public recording is being prepared._

Two tools on your own recordings:

```python
import senselab as sl

recordings = sl.Dataset.from_records(
    [
        {"id": "rec-01", "entities": {"speaker": "ann"}, "inputs": {"audio": "rec-01.wav"}},
        {"id": "rec-02", "entities": {"speaker": "bob"}, "inputs": {"audio": "rec-02.wav"}},
    ]
)
result = sl.evaluation.compare(
    {
        "whisper": sl.audio.SpeechToText(),
        "vendor": {"rec-01": "good morning", "rec-02": "how are you"},  # outputs you already have
    },
    recordings,
    metric=sl.metrics.Wer(),
    references={"rec-01": "good morning", "rec-02": "how are you today"},
    group="speaker",  # the person in each recording, for the intervals
)
print(result)
```

Whether two tools run on generated recordings of many kinds:

```python
import soundfile

import senselab as sl


def loudest(audio):  # a tool of your own
    samples, rate = soundfile.read(audio)
    return {"peak": float(abs(samples).max())}


result = sl.evaluation.check_robustness({"qc": sl.signal.Qc(), "loudest": loudest}, "audio")
print(result)
```