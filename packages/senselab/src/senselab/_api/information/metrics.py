"""What the `metrics` tasks tell you."""

from senselab._api.information.types import CODE_EXAMPLES, About, Output

_METRIC_ONLY = "The only backend: the standard computation, no model."
_NS = "`start_ns`/`end_ns`, integer nanoseconds"
_AGREEMENT_COLUMNS = {"numpy-asr-agreement": "senselab.metrics.tasks._agreement:MEASURES"}


def _metric(measures: str, units: str) -> dict[str, Output]:
    return {"metric": Output(measures=measures, units=units, resolution="One number per comparison.")}


_SCORED = {
    "reference": "The transcript taken as true.",
    "hypothesis": "The transcript to score.",
}
_ENGLISH_NORMALIZER = (
    "The default normalizer is English: a reference in another language is refused, and one that names no "
    'language is read as English, which the run says. Use `normalise="none"` for other languages.'
)
_WRITTEN_TOGETHER = (
    "Words written together count as correct, as in `metrics.wer`: `a white paper` read as `a whitepaper` has no "
    "error. `jiwer`, which senselab 1.x used, counts two there: its word and match error rates are 0.67 and its word "
    'information lost is 0.83. With `normalise="none"`, without such words, and with spaces alone between words, the '
    "results are the same."
)
_NO_REFERENCE = "A reference without words is refused, whatever the hypothesis; `jiwer` gives 0 or 1 there."
_NO_SPACES = "In a language written without spaces a whole segment is one word: use `metrics.cer` there."
_POOLED = (
    "Over several recordings, `senselab.evaluation.compare` gives one rate in which the errors of all are counted "
    "together, so a long recording weighs more than a short one."
)
_NOT_POOLED = (
    "Over several recordings, `senselab.evaluation.compare` gives the mean of their values, in which each recording "
    "counts the same, however long it is. `jiwer` counts the words of all recordings first, and gives another number."
)
_AGREEMENT = (
    "The word count of each transcript, the primary scored against the secondary (`inter_system_wer`), the word edits "
    "over the longer count (`inter_system_disagreement`) and the primary's word confidences"
)


def _agreed(over: str, resolution: str) -> Output:
    return Output(
        measures=f"{_AGREEMENT}, {over}.",
        units=f"{_NS} of what was measured; word counts, ratios and probabilities.",
        resolution=resolution,
        columns=_AGREEMENT_COLUMNS,
    )


ABOUT: dict[str, About] = {
    "metrics.box_detection": About(
        questions=("evaluating-models", "events-in-video"),
        inputs={
            "reference": "The labeled boxes, a row for each box and labeled frame, with the tile as its label. A frame "
            "without anybody is a row with a missing (NaN) box.",
            "hypothesis": "The boxes to score, such as the faces of `video.face_boxes`.",
        },
        outputs=_metric(
            "The boxes found, missed, and given falsely in the labeled frames, at one overlap.",
            "A fraction; for `false_per_frame`, boxes per frame.",
        ),
        use="Comparing tools that find faces or people, on videos you have labeled.",
        limits=(
            "Results depend on the overlap; report it. Tools box more or less of a head than labels do, and one whose "
            'boxes are only wider counts as missing the face: compare them with `overlap="smaller"` too.',
            "A frame in which a tool has no row counts as not looked at, not as missed, unless you set "
            '`skipped="missed"`. Tools look at some frames only: at `fps=8`, a video of 29.97 frames a second gives '
            "about a quarter of the frames labeled every half second. Label frames that the tools look at, such as "
            "those at the times of their rows. A comparison prints how many each tool looked at, for which it scores "
            "each recording a second time.",
            "`false_per_frame` counts each tile of a picture as a frame.",
            "A box on somebody the labels leave out is false. Mark such places with `ignore`.",
        ),
        backends={"numpy-box-detection": _METRIC_ONLY},
        example=CODE_EXAMPLES["metrics.box_detection"],
    ),
    "metrics.pose_similarity": About(
        questions=("evaluating-models", "events-in-video"),
        inputs={
            "reference": "The labeled points, a row for each person and labeled frame, with the tile as its label, and "
            "the person's area. A frame without anybody is a row with missing (NaN) values.",
            "hypothesis": "The points to score, in columns of the same names.",
        },
        outputs=_metric(
            "How alike the poses are to the labeled ones, or the share of people without one.",
            "A fraction; for `oks`, 1 where every point is on its label.",
        ),
        use="Comparing tools that find body points, on videos you have labeled.",
        limits=(
            "Read `oks` beside `without_pose`: a person without a pose counts as 0 in the first, so a tool that leaves "
            "out the hard people and one that gets them wrong can have the same `oks`.",
            "A pose alike by less than 0.1 is taken as somebody else's (`min_oks_to_match`). On photographs that left "
            "out 1 to 2 of 100 right poses of four tools, and 11 and 22 of the two weakest, whose bad ones count as "
            "none. Of 100 people without a pose, 10 to 19 still got one of somebody beside them.",
            "Poses too many cost nothing here, so a tool that guesses many places can score high. Count the poses that "
            "nobody labeled beside this score.",
            "A labeled point that a tool never gives counts as 0 for everybody. A comparison names such points. To "
            "compare the others alone, name them in `spread`.",
            "COCO's constants were measured on its own pictures. How well they fit small children is not known.",
            'Only people in labeled frames that the tool looked at count, unless you set `skipped="missed"`. Label '
            "frames that the tools look at. A comparison prints how many each looked at, for which it scores "
            "each recording a second time.",
            "With `box_share` the area is a guess, and the result is not comparable with one from an outline.",
        ),
        backends={"numpy-pose-similarity": _METRIC_ONLY},
        example=CODE_EXAMPLES["metrics.pose_similarity"],
    ),
    "metrics.tracking": About(
        questions=("evaluating-models", "events-in-video"),
        inputs={
            "reference": "The labeled boxes, with the number of each one's person in the column `person`.",
            "hypothesis": "The boxes with their tracks, such as `boxes` of `video.track`.",
        },
        outputs=_metric(
            "How well each track keeps to one person, and each person to one track.",
            "A fraction; for `swaps` and `breaks`, how many for each labeled box.",
        ),
        use="Comparing trackers, or the settings of one, on videos in which you have labeled who is who.",
        limits=(
            "A swap mixes the data of two people, and a break only splits that of one. `idf1` does not say which of "
            "the two went wrong: read `swaps` and `breaks` beside it.",
            "A break is counted once for each new track. Somebody who goes back and forth between two tracks shows "
            "only in `idf1`.",
            "Boxes that the finder missed count as boxes without a track, and lower `idf1`. To compare trackers alone, "
            "give all of them the same boxes.",
            "The fewer frames a second, the harder it is to follow somebody: compare trackers at one rate.",
            'Only labeled frames that the tracker looked at count, unless you set `skipped="missed"`. Label frames '
            "that the trackers look at. A comparison prints how many each looked at, for which it scores "
            "each recording a second time.",
        ),
        backends={"numpy-tracking": _METRIC_ONLY},
        example=CODE_EXAMPLES["metrics.tracking"],
    ),
    "metrics.wer": About(
        questions=("evaluating-models", "what-was-said"),
        inputs=_SCORED,
        outputs=_metric(
            "Word error rate: substituted, deleted and inserted words over the reference's words.",
            "A fraction; 0 is perfect, and it can exceed 1.",
        ),
        use="Checking a speech recognition model on a hand-transcribed sample of your recordings.",
        limits=(
            _ENGLISH_NORMALIZER,
            _NO_REFERENCE,
            _NO_SPACES,
            _POOLED,
        ),
        backends={"numpy-wer": _METRIC_ONLY},
    ),
    "metrics.mer": About(
        questions=("evaluating-models", "what-was-said"),
        inputs=_SCORED,
        outputs=_metric(
            "Match error rate: substituted, deleted and inserted words over the reference's and the inserted words.",
            "A fraction from 0 to 1; 0 is perfect.",
        ),
        use="Checking a speech recognition model on a hand-transcribed sample of your recordings.",
        limits=(
            _ENGLISH_NORMALIZER,
            _NO_REFERENCE,
            _WRITTEN_TOGETHER,
            _NO_SPACES,
            "Several alignments can have the same number of errors and another match error rate. The one counted is "
            "that of `jiwer`.",
            _POOLED,
        ),
        backends={"numpy-mer": _METRIC_ONLY},
    ),
    "metrics.wil": About(
        questions=("evaluating-models", "what-was-said"),
        inputs=_SCORED,
        outputs=_metric(
            "Word information lost: 1 minus the word information preserved (`metrics.wip`).",
            "A fraction from 0 to 1; 0 is perfect.",
        ),
        use="Checking a speech recognition model on a hand-transcribed sample of your recordings.",
        limits=(
            _ENGLISH_NORMALIZER,
            _NO_REFERENCE,
            _WRITTEN_TOGETHER,
            _NO_SPACES,
            _NOT_POOLED,
        ),
        backends={"numpy-wil": _METRIC_ONLY},
    ),
    "metrics.wip": About(
        questions=("evaluating-models", "what-was-said"),
        inputs=_SCORED,
        outputs=_metric(
            "Word information preserved: the share of the reference's words that are correct, times that of the "
            "hypothesis's words.",
            "A fraction from 0 to 1; 1 is perfect.",
        ),
        use="Checking a speech recognition model on a hand-transcribed sample of your recordings.",
        limits=(
            _ENGLISH_NORMALIZER,
            _NO_REFERENCE,
            _WRITTEN_TOGETHER,
            _NO_SPACES,
            _NOT_POOLED,
        ),
        backends={"numpy-wip": _METRIC_ONLY},
    ),
    "metrics.cer": About(
        questions=("evaluating-models", "what-was-said"),
        inputs=_SCORED,
        outputs=_metric(
            "Character error rate: substituted, deleted and inserted characters over the characters of the reference.",
            "A fraction; 0 is perfect, and it can exceed 1.",
        ),
        use="Checking a speech recognition model on a hand-transcribed sample of your recordings.",
        limits=(
            _ENGLISH_NORMALIZER,
            _NO_REFERENCE,
            "The space between two words is a character. Segments are joined by a space, so in a language written "
            "without spaces a text cut into other segments counts as errors: give `count_spaces=False` there.",
            "A run of spaces counts as one. `jiwer` counts each.",
            "Words written together are an error here, unlike in `metrics.wer`: `white paper` read as "
            "`whitepaper` is one error.",
            _POOLED,
        ),
        backends={"numpy-cer": _METRIC_ONLY},
    ),
    "metrics.expected_words": About(
        questions=("what-was-said", "evaluating-models"),
        inputs={
            "said": "The transcript of what was said.",
            "expected": "The text that should have been said, such as a reading passage.",
        },
        outputs={
            "words": Output(
                measures="What was said of each expected word (`status`): it was said `as_expected`, `replaced` by "
                "another word, or `left_out`. A said word that stands for no expected one is `added`. `expected` and "
                "`said` are the two words, and `span` is when the word was said.",
                units="Words as written. `span` has `start_ns` and `end_ns` in integer nanoseconds, on the clock of "
                "the transcript, and is None for a word left out and for one without a time in the transcript.",
                resolution="One row per expected word and one per added word, in the order of the texts.",
            )
        },
        use="Checking a reading passage or a sentence to repeat, word by word: which words to listen to, and where in "
        "the recording they are. The counts of `status` give the share of the text that was said and the word error "
        "rate, as in the example.",
        limits=(
            "The table compares the transcript, not the speech: a mistake of the recognizer looks like one of the "
            "reader, and a recognizer that tidies speech hides repetitions.",
            "The words of all speakers count, an examiner's too, so give the transcript of one speaker.",
            "Only the words are compared. Their times decide nothing, so a pause does not change which word counts.",
            "The words are matched with the fewest edits (words replaced, left out, or added), and of these matches "
            "with the most words as expected. If the whole text was said in order, every word is `as_expected`, each "
            "the first time it can be, and all else is `added`: of `I went, I went home` for `I went home` the first "
            "`I went` counts. Of one word said several times in a row the first counts. Of two words that changed "
            "places the one said first is `as_expected`, and the other is both `left_out` and `added`.",
            "A text read twice therefore shows the first reading, and the second as `added`. If the second reading has "
            "no mistake, a word that was wrong in the first is taken from the next place it is said, and the words "
            "after it from there on; the wrong word is then `added`, not `replaced`. With mistakes in both, the words "
            "shown can come from either. To judge each reading, cut the recording between them.",
            "Of a text read in part the rest is `left_out`. Whether enough was read is your rule, from the counts.",
            "Fillers such as `um`, words broken off, and what a recognizer writes in brackets are words like any "
            "other: most are `added`, but one said where an expected word is missing stands as its replacement. "
            "Of several words said at one place the first is shown as the replacement: of `the um dog sat` for `the "
            "cat sat`, `cat` is `replaced` by `um`, with its time, and `dog` is `added`.",
            "A number written `20` and `twenty`, or two spellings of a word, are different words, and so are `cowshed` "
            "and `cow shed`, `dont` and `don't`, and `cafe` and `café`. Case and punctuation do not count.",
            "Signs are ignored: `-5` and `5%` are the word `5`, so of `5 percent off`, said as `5% off`, `percent` is "
            "`left_out`.",
            "In scripts written without spaces each letter is a word, with the time of the transcript's word it is "
            "part of. So are the parts of a compound such as `ice-cream`.",
            "The rate from the counts can differ from that of `metrics.wer`, which always takes `cowshed` and `cow "
            "shed` as equal. By default it also rewrites English numbers and spellings and leaves out fillers; with "
            '`normalise="none"` it counts a difference in case or punctuation as an error.',
            "An hour of speech, 9,000 words, takes about 5 seconds and 0.1 GB of memory; both grow with the "
            "square of the length.",
        ),
        backends={"numpy": "The only backend: an alignment of the words, no model."},
        example=CODE_EXAMPLES["metrics.expected_words"],
    ),
    "metrics.asr_agreement": About(
        questions=("what-was-said", "evaluating-models"),
        inputs={
            "primary": "The transcript whose words are counted.",
            "secondary": "The transcript of another recognizer of the same recording.",
            "spans": "Without it, the whole recording is measured (`recording`). The spans to measure one by one "
            "(`by_span`), such as speaker turns.",
        },
        outputs={
            "recording": _agreed("over the whole recording", "One row per recording."),
            "by_span": _agreed("over the words of each span you give, such as a speaker turn", "One row per span."),
        },
        use="Finding the recordings or turns where two recognizers disagree, to check by hand, without a reference "
        "transcript.",
        limits=(
            "Agreement is not accuracy: no column is an error rate of either transcript, and the predicted error rate "
            "(`estimate`) is always absent.",
            "Measuring by span needs word times in both transcripts, and words are not split by speaker.",
            "The default hesitation words and low-confidence threshold come from senselab 1.x and are not fitted or "
            "checked on any 2.x recognizer.",
        ),
        backends={"numpy-asr-agreement": "The only backend: word edit distance, no model."},
    ),
    "metrics.der": About(
        questions=("evaluating-models", "who-is-speaking-and-when"),
        inputs={
            "reference": "The speaker turns taken as true, labeled by speaker.",
            "hypothesis": "The speaker turns to score, on the same clock. Its speaker names may differ.",
        },
        outputs=_metric(
            "Diarization error rate: missed speech, false alarm and speaker confusion over the "
            "reference's speech time.",
            "A fraction; 0 is perfect.",
        ),
        use="Checking diarization on hand-labeled turns from your recordings.",
        limits=("A forgiveness collar around boundaries changes the result; report the one used.",),
        backends={"numpy-der": _METRIC_ONLY},
    ),
    "metrics.eer": About(
        questions=("evaluating-models", "who-is-speaking-and-when"),
        inputs={
            "trials": "Pairs of embeddings, each marked as the same speaker or not.",
        },
        outputs=_metric(
            "Equal error rate of same-speaker and different-speaker trials scored by cosine.",
            "A fraction; 0 is perfect.",
        ),
        use="Checking a speaker model, or a threshold for `audio.speaker_similarity`, on your data.",
        limits=("Needs both same-speaker and different-speaker trials.",),
        backends={"numpy-eer": _METRIC_ONLY},
    ),
    "metrics.cca": About(
        questions=("evaluating-models",),
        inputs={
            "first": "A list of embeddings of the items, each one `Embedding` or many as `EmbeddingRows`, all of one "
            "space; the rows are read in order, an absent value being one row.",
            "second": "A list of embeddings of the same items, in the same order, with the same number of rows; a "
            "different space and number of dimensions than `first` are allowed.",
        },
        outputs=_metric(
            "The mean of the squared canonical correlations of the two sets, over the smaller of the two ranks "
            "after centering (the number of canonical correlations): the share of the linear structure one set "
            "shares with the other.",
            "A fraction from 0 to 1; 1 is the same linear structure.",
        ),
        use="Comparing two ways of representing the same recordings, such as two embedding models.",
        limits=(
            "A high value means the sets span alike places, not that the same recording has alike rows: an "
            "invertible linear mixing of one set leaves the value unchanged, and the sets need not agree on any "
            "single item.",
            "With `n` items, centered data span at most `n - 1` dimensions. If either set varies in all `n - 1`, "
            "every correlation is 1 by construction, so the task refuses it: give more items. If the two ranks sum "
            "to more than `n - 1`, at least the excess over `n - 1` correlations are 1 by construction; the result "
            "carries a note, `correlations_that_are_1_by_construction`, counting them, and the value is lifted by "
            "them.",
            "Unrelated sets do not give 0: they give about the larger of the two ranks divided by `n - 1`, such as "
            "0.48 for 400 items of 192 dimensions.",
            "A pair with an absent or missing member is left out and counted, `pairs_left_out`. A dimension "
            "constant over the items, or a sum of others, up to float32 rounding, adds no correlation. A set with "
            "no varying dimension is refused. The result counts only the pairs scored.",
            "The value grows with the ranks fitted, so compare sets with the same number of items and the same ranks.",
        ),
        backends={"numpy-cca": _METRIC_ONLY},
    ),
    "metrics.cka": About(
        questions=("evaluating-models",),
        inputs={
            "first": "A list of embeddings of the items, each one `Embedding` or many as `EmbeddingRows`, all of one "
            "space; the rows are read in order, an absent value being one row.",
            "second": "A list of embeddings of the same items, in the same order, with the same number of rows; a "
            "different space and number of dimensions than `first` are allowed.",
        },
        outputs=_metric(
            "Centered kernel alignment of the two sets: how alike their rows sit against each other, by a linear "
            "dot product or an RBF kernel whose squared width is `rbf_width` squared times the median squared "
            "distance between rows.",
            "A fraction from 0 to 1; 1 is the same pattern of rows against each other.",
        ),
        use="Comparing two ways of representing the same recordings, such as two embedding models.",
        limits=(
            "A high value means the items are alike or apart in the same pattern, not that the rows themselves are "
            "alike: with `standardize` off, a rotation of one set leaves the value unchanged, and the sets need not "
            "agree on any single item.",
            "The RBF value depends on `rbf_width` and on the spread of the rows; report both. With "
            "`standardize` on, a rotation changes the value.",
            "A pair with an absent or missing member is left out and counted, `pairs_left_out`, and a dimension "
            "constant over the items carries no value. A set with no varying dimension, and fewer than three pairs, "
            "are refused. The result counts only the pairs scored.",
            "This is the plain, biased estimator, not the debiased one, so unrelated sets do not give 0: with 32 "
            "dimensions, two independent normal sets give about 0.77 at 10 items (5th to 95th percentile 0.69 to "
            "0.84, over 2,000 draws) and about 0.14 at 200. Compare sets on the same number of items and "
            "dimensions.",
        ),
        backends={"numpy-cka": _METRIC_ONLY},
    ),
    "metrics.span_f1": About(
        questions=("evaluating-models", "private-information"),
        inputs={
            "reference": "The labeled text spans taken as true.",
            "hypothesis": "The labeled text spans to score, of the same text.",
        },
        outputs=_metric(
            "Exact-match F1, precision or recall of found text spans against reference spans, over all labels or one.",
            "A fraction; 1 is perfect.",
        ),
        use="Checking identifier detection against a hand-marked sample.",
        limits=("Only exact matches count; a span off by one character is a miss.",),
        backends={"numpy-span-f1": _METRIC_ONLY},
    ),
    "metrics.interval_detection": About(
        questions=("evaluating-models",),
        inputs={
            "reference": "The labeled intervals taken as true.",
            "hypothesis": "The labeled intervals to score.",
        },
        outputs=_metric(
            "Detection of intervals against reference intervals by temporal overlap.",
            "A fraction (precision, recall, F1 or average precision).",
        ),
        use="Checking event or segment detectors against hand-marked intervals.",
        limits=("Results depend on the overlap threshold; report it.",),
        backends={"numpy-interval-detection": _METRIC_ONLY},
    ),
    "metrics.event_detection": About(
        questions=("evaluating-models", "events-in-video"),
        inputs={
            "reference": "The labeled events taken as true.",
            "hypothesis": "The labeled events to score.",
        },
        outputs=_metric(
            "Detection of point events against reference events within a time tolerance.",
            "A fraction (precision, recall or F1).",
        ),
        use="Checking peak or event detectors against hand-marked times.",
        limits=("Results depend on the tolerance; report it.",),
        backends={"numpy-event-detection": _METRIC_ONLY},
    ),
    "metrics.resample_error": About(
        questions=("evaluating-models",),
        inputs={
            "reference": "The series taken as exact.",
            "hypothesis": "The resampled series to score.",
        },
        outputs=_metric("Relative RMS error of a resampled series against its reference.", "A fraction."),
        use="Checking a resampling chain.",
        limits=("Both series must have the same rate and length.",),
        backends={"numpy-resample-error": _METRIC_ONLY},
    ),
}
