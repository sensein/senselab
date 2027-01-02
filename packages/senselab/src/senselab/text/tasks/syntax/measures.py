"""Language measures of a parsed text: word and sentence counts, parts of speech, clauses and word variety.

The measures take parsed tokens only; they import no parser, so they are tested without one. A token is a word
when it is not punctuation or a symbol and holds a letter or a digit: a contraction split by the parser, such as
`do` and `n't` for `don't`, counts as its parts. Types for word variety are the lower-cased word forms.
"""

from dataclasses import dataclass

UPOS = (
    "ADJ",
    "ADP",
    "ADV",
    "AUX",
    "CCONJ",
    "DET",
    "INTJ",
    "NOUN",
    "NUM",
    "PART",
    "PRON",
    "PROPN",
    "PUNCT",
    "SCONJ",
    "SYM",
    "VERB",
    "X",
)
"""The universal part-of-speech tags, in Universal Dependencies v2 order."""

CLAUSE_DEPS = ("acl", "advcl", "ccomp", "conj", "csubj", "parataxis")
"""Dependency labels that head a clause besides the root of each sentence. A label stands for its subtypes too, so
`acl` takes `acl:relcl`. `conj` counts only a verb or a word with its own subject."""
MIN_WINDOW = 2
"""The smallest `mattr_window`: a window of one would always give 1."""

MEASURES: dict[str, tuple[str, str, str]] = {
    "words": ("count", "Number of words.", "Counting the parser's word tokens"),
    "sentences": ("count", "Number of sentences.", "Counting the parser's sentences that hold a word"),
    "mean_words_per_sentence": (
        "count",
        "Mean number of words in a sentence.",
        "Arithmetic mean of words per sentence",
    ),
    **{
        f"pos_{tag.lower()}": (
            "count",
            f"Number of tokens tagged {tag}.",
            "Universal Dependencies v2 universal part-of-speech tags",
        )
        for tag in UPOS
    },
    "clauses": (
        "count",
        "Number of clauses: one per sentence, plus one per word with a `clause_deps` label; a `conj` counts only "
        "when it is a verb or has its own subject.",
        "Universal Dependencies dependency relations",
    ),
    "clauses_per_sentence": ("1", "Mean number of clauses in a sentence.", "Clauses divided by sentences"),
    "mattr": (
        "1",
        "Moving-average type-token ratio over windows of `mattr_window` words.",
        "Covington and McFall (2010), moving-average type-token ratio",
    ),
    "mattr_too_short": (
        "1",
        "1 when the text has fewer than `mattr_window` words, so `mattr` is NaN.",
        "The window of `mattr` is not shortened for a shorter text",
    ),
}
"""Each column, in order: its unit, what it means in one line, and its source."""


@dataclass(frozen=True)
class ParsedToken:
    """One token of a parsed text.

    Its form, universal part of speech, dependency relation, sentence, and whether a subject depends on it.
    """

    text: str
    upos: str
    deprel: str
    sentence: int
    has_subject: bool = False


def is_word(token: ParsedToken) -> bool:
    """Return whether `token` counts as a word: not punctuation or a symbol, and holding a letter or a digit."""
    return token.upos not in ("PUNCT", "SYM") and any(c.isalnum() for c in token.text)


def heads_clause(token: ParsedToken, clause_deps: tuple[str, ...]) -> bool:
    """Return whether `token` heads a clause by `clause_deps`: its label, or the label before `:`, is there.

    A `conj` counts only when it is a verb or has its own subject, so that `cats and dogs` is no second clause.
    """
    base = token.deprel.split(":")[0]
    if token.deprel not in clause_deps and base not in clause_deps:
        return False
    return base != "conj" or token.upos == "VERB" or token.has_subject


def measure(
    tokens: list[ParsedToken], *, window: int = 50, clause_deps: tuple[str, ...] = CLAUSE_DEPS
) -> dict[str, float]:
    """Return the measures of `tokens`, by column name, in `MEASURES` order.

    `mattr` is the mean, over every window of `window` consecutive words, of the distinct lower-cased forms in the
    window divided by `window`. With fewer than `window` words it is NaN and `mattr_too_short` is 1: no shorter
    window is used.

    Raises:
        ValueError: `window` is less than 2.
    """
    if window < MIN_WINDOW:
        raise ValueError(f"mattr_window is {window}, at least {MIN_WINDOW} is needed")
    words = [t for t in tokens if is_word(t)]
    sentences = {t.sentence for t in words}
    counted = [t for t in words if heads_clause(t, clause_deps)]
    found: dict[str, float] = {
        "words": float(len(words)),
        "sentences": float(len(sentences)),
        "mean_words_per_sentence": len(words) / len(sentences) if sentences else float("nan"),
    }
    for tag in UPOS:
        found[f"pos_{tag.lower()}"] = float(sum(1 for t in tokens if t.upos == tag))
    clauses = len(sentences) + len(counted)
    found["clauses"] = float(clauses)
    found["clauses_per_sentence"] = clauses / len(sentences) if sentences else float("nan")
    if len(words) < window:
        found["mattr"], found["mattr_too_short"] = float("nan"), 1.0
    else:
        forms = [t.text.lower() for t in words]
        ratios = [len(set(forms[i : i + window])) / window for i in range(len(forms) - window + 1)]
        found["mattr"], found["mattr_too_short"] = sum(ratios) / len(ratios), 0.0
    return {name: found[name] for name in MEASURES}
