"""What the `text` and `labels` tasks tell you."""

from senselab._api.information.types import CODE_EXAMPLES, GLIMMER_POLICY, About, Output

ABOUT: dict[str, About] = {
    "text.pii_spans": About(
        questions=("private-information",),
        inputs={
            "text": "The text to search, such as the text of a transcript.",
        },
        outputs={
            "spans": Output(
                measures="The stretches of a text that identify a person (names, places, dates, contact details, ID "
                "numbers, organizations, rare conditions), each with its category and a score.",
                units="Character offsets into the text; categories such as PERSON or LOCATION.",
                resolution="Character-exact.",
            )
        },
        use="Finding identifiers in transcripts before sharing them, and choosing what `audio.redact` removes.",
        limits=(
            "A language model finds most but not all identifiers; review before releasing data.",
            "On 1,690 public texts (pieces of 38 meetings and made-up documents), Gemma 4 marked 88 to 93 % of the "
            "names, Clairic 79 to 82 %, and Clairic Flash 50 to 81 %; of the other details, such as dates and places, "
            "20 to 48, 20 to 37, and 12 to 30 %. Of what they marked in the meetings, 31 to 38, 5 to 6, and 23 to 26 % "
            "was no labeled detail. Marking every capitalized word and number finds 97 to 100 % of the names in "
            "written text, with 82 to 97 % marked wrongly, and none in lower case.",
            "The packaged guidance is written for English and for the speech tasks it names.",
            "Needs a GPU with about 43 GB (vLLM) or 77 GB (transformers) of memory.",
            "The clairic backends need about 71 GB (`clairic`) or 28 GB (`clairic-flash`) of GPU memory, and `nvcc` "
            "of a CUDA 13 toolkit named by `CUDA_HOME`; they were run on an H100.",
            'Only text written the same way is marked again: "MARIA" is not marked where only "Maria" is found. '
            "Names that are not English are untested, and text that holds instructions to the model can change what "
            "it finds.",
            "The clairic backends take up to 32 values of a category from a text, repeats included; more than 32 "
            "names, or other values of one category, fail it. Raise the limit with "
            '`backend_params={"clairic": {"max_items": 100}}` (`"clairic-flash"` for the other). '
            "Every query holds the whole text, so time and memory grow with its length and with `max_items`; long "
            "texts are not measured.",
            "The `gliner` backend finds no organizations or health conditions, and it is not asked for ages, so an "
            "age over 89 is not found as one. A span of more than 12 words and punctuation marks, such as a long "
            "web address, is not found. It reads a long text in overlapping windows of the model's own length.",
            "`gliner` refuses a `profile` with a category outside the packaged one's, or with none that it finds. It "
            "takes no guidance from it.",
            "The accuracy of the `gliner` backend is not evaluated.",
            "The `presidio` backend finds no organizations or health conditions. It does not look for web addresses, "
            "medical record, health plan, or account numbers, or ages as such. Names, places, and dates come from a "
            "model trained on written English; the rest is matched by patterns, mostly for the United States. It "
            "marks nationalities and religious or political groups as OTHER.",
            "`presidio` finds bank account, driver license, and passport numbers only with words such as `passport` "
            "near them, and not all of them then. It reads a text over 100,000 characters in overlapping windows.",
            "`presidio` refuses a `profile` with a category outside the packaged one's, or with none that it finds. It "
            "takes no guidance from it.",
            "The accuracy of the `presidio` backend is not evaluated.",
            "Positions count the characters of the text in the Unicode form NFC, where a letter and its accent are one "
            'character. To cut your own text by them, first use `unicodedata.normalize("NFC", text)`.',
        ),
        backends={
            "vllm": "Gemma 4 31B served by vLLM, the faster choice when the GPU has room.",
            "transformers": "The same model through transformers, without a server.",
            "clairic": (
                "Cloudflare's Clairic (27B), an extraction model asked for a list of values per category. It runs "
                "the code of its own repository at the pinned commit."
            ),
            "clairic-flash": "Cloudflare's Clairic Flash (9B), asked the same way, in less memory.",
            "gliner": (
                "NVIDIA's GLiNER PII model (`nvidia/gliner-PII`), asked the HIPAA-18 labels of 1.x, on a CPU or an "
                "NVIDIA GPU. Its license sets conditions on use, so a run refuses it until you accept it."
            ),
            "presidio": (
                "Microsoft Presidio with spaCy's large English pipeline (`en_core_web_lg`), with the entity types of "
                "1.x, on a CPU."
            ),
        },
    ),
    "text.pii_patterns": About(
        questions=("private-information",),
        inputs={
            "text": "The text to search, such as the text of a transcript.",
        },
        outputs={
            "spans": Output(
                measures="The stretches of a text that have the form of a contact detail, an identifying number, a "
                "numeric date or an age over 89, each with its category and a score. Names and places are not among "
                "them.",
                units="Character offsets into the text; the categories CONTACT, DATE_TIME and ID.",
                resolution="Character-exact.",
            )
        },
        use="Marking, on any computer and with no model, the details that have a fixed form, beside what "
        "`text.pii_spans` finds.",
        limits=(
            "It does not find names, places, organizations, health conditions or other identifying details, dates in "
            "words or years, ZIP codes, card numbers, or bare ten-digit numbers. It is never enough alone to make a "
            "text safe to share.",
            "It finds e-mail addresses, web and IPv4 addresses, telephone numbers of ten digits with separators, such "
            "as 617-555-0142, US social security numbers written 123-45-6789 or 123 45 6789, dates written 4/5/1971 or "
            "1971-04-05, and a number after a label such as `MRN` or `account number`, over all its groups of digits. "
            "IPv6 addresses, other telephone forms, other labels, and other numbers without a label are not found.",
            "It finds ages over 89 only in these phrasings: `94 years old`, `94 years of age`, `94 yrs old`, `94 y/o`, "
            "`aged 94`, `turned 94`, `I am 94` and `she is 94`, `over 94`, `in her late nineties`, and the same with "
            "the number in words. Another phrasing, such as `94 last May`, is not found.",
            "The labels and the age phrases are English.",
            "Its spans are of the type and categories of those of `text.pii_spans`, so `audio.redact` takes either. "
            "No tool joins two such results: to mask a recording by both, give `audio.redact` one of them, then give "
            "its masked audio to `audio.redact` again with the other.",
            "Its accuracy is not evaluated.",
            "Positions count the characters of the text in the Unicode form NFC, where a letter and its accent are one "
            'character. To cut your own text by them, first use `unicodedata.normalize("NFC", text)`.',
        ),
        backends={"patterns": "Regular expressions, on any computer, with no model."},
    ),
    "labels.membership": About(
        questions=("emotion-and-affect", "recording-quality"),
        inputs={
            "scores": "One row per window and one score column per label, as `audio.classify` gives them, or one row "
            "per span and label with its score, as `text.classify` gives them.",
        },
        outputs={
            "labels": Output(
                measures="The top labels of each window or span, from a classifier's scores.",
                units="Labels with the classifier's scores: shares or sigmoid scores from 0 to 1, or "
                "unbounded logits where the classifier gives those.",
                resolution="One row per kept label per window or span, of the type of `scores`.",
            )
        },
        use="Turning per-label scores into a readable list of what was detected where.",
        limits=(
            "Keeps the top `top_k` labels whatever their scores; filter low scores yourself.",
            "Rows of `TextSpans` with the same start and end are one span; a label twice in a span is refused.",
        ),
        backends={"numpy": "The only backend: no model."},
        example=CODE_EXAMPLES["labels.membership"],
    ),
    "labels.check_rules": About(
        questions=("recording-quality",),
        inputs={
            "measures": "The measurements to judge, one set per entry of `names`, in that order.",
        },
        outputs={
            "answer": Output(
                measures="True when any rule fires, False when none does.",
                units="A boolean.",
                resolution="One value per call.",
            ),
            "evidence": Output(
                measures="Which rules fired, and what each read. A row's label is the whole rule, such as "
                "`loud: mean of frames.level > 0.5 [dB]`; `value` is what it read, `threshold` what that was compared "
                "with, `fired` and `missing` are 1 or 0, and `missing_count` is how many readings were left out.",
                units="`value` and `threshold` in the unit in brackets in the row's label, `s` for durations and none "
                "for a `count`; the others have none.",
                resolution="One row per rule, on no recording's clock.",
            ),
        },
        use="Deciding whether a pipeline takes a step, such as asking a person to look at a recording: `answer` can be "
        "the gate of a `route`. The rules stand in one place, where you read and change them.",
        limits=(
            "A `Metric`, such as `metrics.wer` gives, is not taken: write its value as one row of an `Intervals`.",
            "A missing measure, an empty one, or a column in which nothing was measured has no value, and `if_missing` "
            "says whether the rule fires. The exception is `count` over a measure that is there, which reads 0.",
            "In a dB column a reading without power, as in digital silence, is left out of every statistic, `min` too. "
            "`missing_count` says how many were, so a recording that is mostly silent is judged on the rest.",
            "A rule in another unit than its column is refused. Two measures that share a column name and a unit, "
            "given in another order than `names`, are not noticed.",
            "Readings are finite or missing: an `Intervals` holds no infinite value.",
            "A column that a measure does not carry is an error, also in a measure with no rows; so is a rule on the "
            "spans of a measure without times, such as a single value.",
            "Comparisons are exact, with no tolerance.",
        ),
        backends={"numpy": "The only backend: no model."},
        example=CODE_EXAMPLES["labels.check_rules"],
    ),
    "text.judge_masking": About(
        questions=("private-information",),
        inputs={
            "text": "The masked text, with a placeholder such as `[NAME]` for each thing that was masked. The original "
            "is not needed.",
        },
        outputs={
            "left": Output(
                measures="Each place where a name, place, organization, date, contact detail, or number of somebody "
                "is still in the text, with its kind.",
                units="Character offsets into the text; kinds such as PERSON or LOCATION, named as in "
                "`text.pii_spans`. With `clef` also a score, the probability that the piece holds that kind.",
                resolution="The words found; with `clef` a piece of up to 100 words.",
            ),
            "reasons": Output(
                measures="The model's reason for each row of `left`, in a few words. The words found are replaced by "
                "`...` in it.",
                units="Character offsets into the text; the reason is the label.",
                resolution="The rows of `left`, in the same order. Absent with `clef`, which gives no reasons.",
            ),
        },
        use="Looking for what a masking missed, before a person reads the text. It does not change the text.",
        limits=(
            "An empty list is no proof that nothing is left, and no row says that a text is safe to share.",
            "The result holds what was left unmasked: `left` points at it, and a reason can hint at it or repeat a "
            "short word of it. Keep the result as private as the text.",
            "Of 216 made-up texts with one thing left in each, Gemma 4 found all 216, Muse Glimmer 1.5 found 211, and "
            "Clef 204; without capitals and punctuation 216, 210, and 177. None flagged the same texts fully masked. "
            "Real texts were not measured.",
            "Of 24 clean made-up texts of 3,000 words or more, Gemma 4 flagged 8 and the others none.",
            "Ages, spans of years, and vague times can be false alarms.",
            "Something a model lists that looks like a placeholder, such as a name in square brackets, gets no row; it "
            "is only counted, in `entries_shaped_as_placeholders`.",
            "A text can hold words written to mislead the model. It is told not to follow them, which is no guarantee.",
            "Needs a GPU.",
            GLIMMER_POLICY,
        ),
        backends={
            "vllm": "Gemma 4 31B asked for a list, the default.",
            "glimmer": "Muse Glimmer 1.5 30B asked for the same list; it reasons first and is slower.",
            "clef": "Clef (27B) asked one question per kind about each piece: a probability and no reason.",
        },
        example=CODE_EXAMPLES["text.judge_masking"],
    ),
    "text.decide": About(
        questions=("private-information", "what-was-said"),
        inputs={
            "texts": "The text the questions are about, in a list of one; or several texts, such as an original and "
            "its masked copy, with a name for each in `names`.",
        },
        outputs={
            "probabilities": Output(
                measures="How probable each option is as the answer to its question. Those of a question sum to 1.",
                units="Probabilities from 0 to 1, as the model gives them. Whether they are calibrated for your "
                "questions is not known.",
                resolution="One row per question and option.",
            ),
            "answers": Output(
                measures="The most probable option of each question. Options that share the highest probability are a "
                "row each, so a question with two rows has no single answer.",
                units="Probabilities from 0 to 1.",
                resolution="One row per question, more on a tie.",
            ),
            "levels": Output(
                measures="The `expected_level` of each `score`: the mean of its levels weighted by their "
                "probabilities. Without a `score` there are no rows.",
                units="Levels, counted from 0 for the first one given. The rows are about no time.",
                resolution="One row per question of the type `score`.",
            ),
            "size": Output(
                measures="The tokens of the texts, the tokens of the whole input, and the most that are taken.",
                units="Tokens of the model. The row is about no time.",
                resolution="One row.",
            ),
        },
        use="Asking closed questions about a transcript: whether something personal is left in it, which topic it is "
        "about, how severe a complaint is. The threshold and what follows from it are yours.",
        limits=(
            "Nothing is decided and no reason is given: the model writes no text.",
            "The probabilities were not measured on speech transcripts. Measure them on texts whose answers you know "
            "before a rule reads them.",
            "All questions are answered together: another question, or another order, can change the probabilities.",
            "An input over 16,384 tokens, texts and questions together, is refused and never cut. To take more, give "
            '`backend_params={"clef": {"max_input_tokens": 32768}}` (`"clef-flash"` for the other); how well a longer '
            "text is answered is not known.",
            "The wording of a question matters. Asked whether a text holds a name, address, or phone number, both "
            "models said yes to a text where each was replaced by a placeholder such as `[NAME]`. Told that "
            "placeholders do not count, they said no, but also when the name was left in beside the other "
            "placeholders. This was one short text: do not take a low probability as a sign that nothing personal is "
            "left.",
            "Needs a GPU with about 62 GB (`clef`) or 23 GB (`clef-flash`) of memory; they were run on an H100. A "
            "higher `max_input_tokens` needs more.",
            "A text asked again mostly gets the same numbers. Clef gave the same ones for five texts in two runs, and "
            "Clef Flash in three; in another run of Clef Flash they moved by up to 0.0009.",
            "The model cards state no languages, so none is refused. How well a text that is not English is answered "
            "was not measured: single texts in Spanish, Chinese, and Icelandic got an answer, and nobody checked it.",
            "Text that holds instructions to the model can change its answers. A text with one of the model's control "
            "tokens, such as `<|im_end|>`, is refused.",
        ),
        backends={
            "clef": "Clef (27B), the default.",
            "clef-flash": "Clef Flash (9B): faster, and less memory.",
        },
        example=CODE_EXAMPLES["text.decide"],
    ),
    "text.classify": About(
        questions=("emotion-and-affect",),
        inputs={
            "text": "The text to score, such as an utterance.",
        },
        outputs={
            "scores": Output(
                measures="A probability for each of the model's labels (sentiment or emotion) over the text, summing "
                "to one.",
                units="Probabilities from 0 to 1; `start`/`end` are character offsets into the text.",
                resolution="One row per label for the text scored.",
            ),
            "windows": Output(
                measures="The same probabilities for each window of a long text.",
                units="As `scores`.",
                resolution="One row per window and label; a window is at most the text the model reads at once.",
            ),
        },
        use="Scoring the sentiment or emotion expressed in the words of a transcript.",
        limits=(
            "Scores the words only, not how they sound.",
            "The default model gives sentiment; for emotion, pick `j-hartmann/emotion-english-distilroberta-base`, "
            "which states no license.",
            "A text longer than the model takes (512 tokens for both packaged models) is scored in windows, or on the "
            'first alone with `long_text="truncate"`.',
            "Both packaged models are for English. A text in another language is refused: one with that `language`, "
            "or a transcript that names it. With no language known the result records that English was assumed; "
            "with a model of your own, that its languages are not known to senselab.",
            "A model whose labels do not exclude each other is refused.",
        ),
        backends={"transformers": "Hugging Face sequence classifiers, on a CPU or a GPU."},
    ),
    "text.embeddings": About(
        questions=("what-was-said",),
        inputs={
            "text": "The text to embed, such as an utterance or a turn.",
        },
        outputs={
            "embedding": Output(
                measures="A vector that places one text in the model's space: texts with similar meaning are close.",
                units="None; of length 1 when the model or `normalize=True` says so, else as pooled. Compare two by "
                "cosine similarity, as `audio.speaker_similarity` does.",
                resolution="One vector per text.",
            ),
            "tokens": Output(
                measures="One vector per token of the text, from the model's last layer, when `pool` is `none`.",
                units="None; as the model gives them unless `normalize=True`.",
                resolution="One row per token, the special tokens the model adds included. A text read in windows "
                "gives the rows of each window in turn, so shared tokens appear twice. Rows carry no token text or "
                "position.",
            ),
        },
        use="Comparing, grouping or searching texts by meaning, and features for models of behavior.",
        limits=(
            "Accuracy is not evaluated.",
            "`pool` and `normalize`, when not given, are what the model's repository states, and a model that states "
            "none that this tool has is refused until they are given.",
            "Scores named here are from the MTEB leaderboard (https://huggingface.co/spaces/mteb/leaderboard, "
            "2027-01-02), English v2 and then multilingual v2. They are for written text, not transcribed talk.",
            "google/embeddinggemma-2 (67.5, 60.5) is multilingual, means its tokens, normalizes, and takes 8192 tokens "
            "at once. Its authors advise an `instruction`: `task: sentence similarity | query: ` to compare texts, "
            "`task: search result | query: ` for search queries, `title: none | text: ` for the documents searched. "
            "Its authors describe its training data only broadly, so its sources are unknown. Its card says "
            "deployments must follow the Gemma Prohibited Use Policy "
            "(https://ai.google.dev/gemma/prohibited_use_policy).",
            "ibm-granite/granite-embedding-small-english-r2 (61.1), the smallest openly licensed one, is for English, "
            "for computers with little memory. It pools the first token, does not normalize, takes 8192 tokens, and "
            "asks no instruction.",
            "Qwen/Qwen3-Embedding-0.6B (70.5, 64.3) is multilingual, pools the last token, normalizes, and takes 32768 "
            "tokens. Its authors advise an `instruction` before search queries only: `Instruct: Given a web search "
            "query, retrieve relevant passages that answer the query`, a line break, and `Query:`. Its paper lists "
            "MS MARCO, whose terms are non-commercial, "
            "among the training data, so it is refused until you accept it: "
            '`sl.use(config=sl.RunConfig(licenses=sl.LicensePolicy(accept={"Qwen/Qwen3-Embedding-0.6B"})))`.',
            "microsoft/harrier-oss-v1-270m (67.7, 66.5) is multilingual, pools the last token, normalizes, and takes "
            "32768 tokens. Its authors say queries need an `instruction`: `Instruct: ` and the task in one sentence, a "
            "line break, and `Query: `; documents need nothing. The leaderboard lists MS MARCO "
            "among its training data, so it is refused until you "
            "accept it: "
            '`sl.use(config=sl.RunConfig(licenses=sl.LicensePolicy(accept={"microsoft/harrier-oss-v1-270m"})))`.',
            "sentence-transformers/all-MiniLM-L6-v2 (59.0) is for English, takes 256 tokens and normalizes its mean "
            "over the tokens. Its card names training data with non-commercial terms, so it is refused until you "
            "accept it: "
            '`sl.use(config=sl.RunConfig(licenses=sl.LicensePolicy(accept={"sentence-transformers/all-MiniLM-L6-v2"})))`.',
            "Vectors made with and without an `instruction`, or with different ones, are not to be compared. A text "
            "read in windows holds the instruction in the first only.",
            "A longer text is embedded in windows, whose vectors are averaged by their token counts; "
            '`sentence-transformers` cuts it instead, as `long_text="truncate"` does.',
            "Only the last layer is given.",
            "A blank text has no vector.",
        ),
        backends={"transformers": "Hugging Face encoders, on a CPU or a GPU, loaded through transformers."},
    ),
    "text.syntax": About(
        questions=("what-was-said",),
        inputs={
            "text": "English text to measure, such as the text of one turn; run it once per turn.",
        },
        outputs={
            "measures": Output(
                measures="One row for the text: `words` and `sentences`, `mean_words_per_sentence`, a count of the "
                "tokens of each universal part of speech (`pos_*`, punctuation and symbols included), `clauses` and "
                "`clauses_per_sentence`, and `mattr`, the moving-average type-token ratio over `mattr_window` words, "
                "with `mattr_too_short`. Punctuation and symbols are not words, and a contraction counts as the parts "
                "the parser splits it into, such as `do` and `n't` for `don't`.",
                units="Counts, means, and `mattr` as a fraction",
                resolution="One row for the whole text given.",
            )
        },
        use="Describing the length, parts of speech, clause structure, and word variety of a text or of each turn.",
        limits=(
            "Its accuracy is not evaluated.",
            "Only English (`en`) is supported; the language is given, never guessed.",
            "The two backends are different parsers and give different counts: one analysis must stay with one of "
            "them.",
            "A clause is each sentence, plus each word whose Universal Dependencies relation is in `clause_deps` "
            "(by default `acl`, `advcl`, `ccomp`, `conj`, `csubj`, and `parataxis`, with their subtypes). A `conj` "
            "counts only when it is a verb or has its own subject, so `cats and dogs` adds no clause, and `xcomp` is "
            "not counted, so `I want to go` is one clause. The clauses follow the parser: finite and non-finite ones "
            "count alike.",
            "A text without punctuation, as a recognizer may give it, is in practice read as one sentence, so "
            "`sentences` is 1 and the means and `clauses_per_sentence` are those of the whole text.",
            "With `stanza`, memory grows steeply with the length of a sentence: 5,000 words without punctuation need "
            "several times the memory of the same words in sentences.",
            "`spacy` parses at most 1,000,000 characters: a longer text is a fault of its item, never cut.",
            "A text with fewer than `mattr_window` words has no `mattr` (NaN, with `mattr_too_short` 1).",
        ),
        backends={
            "spacy": "spaCy's small English pipeline (`en_core_web_sm`, MIT), on the CPU. The default.",
            "stanza": "Stanza's English parser, on a CPU or an NVIDIA GPU. Parts of the data it was trained on are "
            "for non-commercial use only, so its model is refused until you allow it.",
        },
        example=CODE_EXAMPLES["text.syntax"],
    ),
    "text.valence": About(
        questions=("emotion-and-affect",),
        inputs={
            "scores": "Spans of a text with a score per label, positive and negative among them.",
        },
        outputs={
            "valence": Output(
                measures="The positive score less the negative score of each scored span of a text.",
                units="From -1 to 1; `start`/`end` are character offsets into the text.",
                resolution="One row per span of the scores given.",
            )
        },
        use="One signed number per transcript, or per window of it, from `text.classify` sentiment scores.",
        limits=(
            "Other labels, such as neutral, do not enter the number.",
            "Every span needs both labels; with an emotion model, name them in `positive` and `negative`.",
        ),
        backends={"numpy": "The only backend: a subtraction, no model."},
    ),
}
