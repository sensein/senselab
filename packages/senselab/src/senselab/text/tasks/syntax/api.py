"""The task `text.syntax`: language measures of a text."""

from pydantic import Field
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.languages import LANGUAGE_FORMS, LanguageCode
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Text

from senselab.text.tasks.syntax.measures import CLAUSE_DEPS


class SyntaxParams(TaskParams):
    """Params of `text.syntax`: the language, and how clauses and word variety are counted."""

    language: LanguageCode = Field(
        examples=["en"],
        json_schema_extra={"contract_probe": "en"},
        description=(
            f"The language of the text: {LANGUAGE_FORMS}. It is given, never guessed: only `en` is supported, "
            "and another language is refused, naming the supported ones."
        ),
    )
    mattr_window: int = Field(
        default=50,
        ge=2,
        description=(
            "The window of the moving-average type-token ratio, in words. A text with fewer words has no `mattr` "
            "(NaN, with `mattr_too_short` 1), never a value from a shorter window."
        ),
        examples=[10],
    )
    clause_deps: tuple[str, ...] = Field(
        default=CLAUSE_DEPS,
        description=(
            "Universal Dependencies relations that head a clause besides the root of each sentence, counted in "
            "`clauses`. A label stands for its subtypes too (`acl` takes `acl:relcl`), and `conj` counts only a "
            "verb or a word with its own subject. `xcomp` is not in the default, so `I want to go` is one clause."
        ),
        examples=[("advcl", "ccomp", "xcomp")],
    )


@task(name="text.syntax", version="1", kind="transform")
class Syntax:
    """Measure the words, sentences, parts of speech, clauses and word variety of a text.

    `measures` has one row for the text: `words` and `sentences`, a count for each universal part of speech
    (`pos_*`, which include punctuation and symbols), the mean words per sentence, `clauses` and the mean clauses
    per sentence, and `mattr`, the moving-average type-token ratio over `mattr_window` words. Punctuation is not a
    word; a contraction split by the parser, such as `don't` into `do` and `n't`, counts as its parts. A clause is
    each sentence, plus each word with a `clause_deps` relation. Run the task once on each turn's text for the
    measures of each turn.

    Limits: the language is a setting with no guess, and only `en` is supported. Its accuracy is not evaluated. The
    backends are different parsers and give different counts, so one analysis must stay with one of them.
    """

    inputs = {"text": Text}
    outputs = {"measures": Intervals}
    Params = SyntaxParams
