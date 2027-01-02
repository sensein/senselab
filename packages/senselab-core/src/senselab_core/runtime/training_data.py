"""What is known of the data a model was trained on, and the words every list, page, plan and record says it in.

It is shown beside the license of the weights and refuses no model: the license alone does
(`senselab_core.runtime.licenses.license_class`).
"""

from collections.abc import Iterable
from typing import Literal

from pydantic import Field, model_validator

from senselab_core.kernel._base import Frozen, FrozenMapping, NonEmptyStr
from senselab_core.kernel.license import License

Known = Literal["open", "restricted", "partly", "unknown"]
WORDS = FrozenMapping({"open": "open", "restricted": "restricted", "partly": "partly known", "unknown": "unknown"})
"""How each `TrainingData.known` is said to a person."""
TO_TELL: tuple[Known, ...] = ("restricted", "partly", "unknown")
"""The kinds a plan names its models of, in this order."""


class RestrictedData(Frozen):
    """A data set whose terms do not let everybody use it for any purpose: its name, the terms, and where they are."""

    name: NonEmptyStr
    terms: NonEmptyStr
    link: str = Field(pattern=r"^https?://")


class Reading(Frozen):
    """When the statement was read at its source; one that was only remembered is not recorded."""

    date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    how: Literal["read"]


class TrainingData(Frozen):
    """What is known of the data a model was trained on, that of the model it was built from included.

    `known` is `open` when every data set named is open to any use, `restricted` when one of them is not, `partly` when
    only part of the data is named or the terms of a data set were not found, and `unknown` when none is named.
    `datasets` are the names, and `restricted` those with restricted terms. `source` is where the data is stated.
    `note` says in a sentence what is missing, which `partly` needs, or what else to know.
    """

    known: Known
    datasets: tuple[NonEmptyStr, ...] = ()
    restricted: tuple[RestrictedData, ...] = ()
    note: NonEmptyStr | None = None
    source: str = Field(pattern=r"^https?://")
    verified: Reading

    @model_validator(mode="after")
    def _agrees(self) -> "TrainingData":
        if (self.known == "restricted") != bool(self.restricted):
            raise ValueError("training data is `restricted` when, and only when, `restricted` names a data set")
        if (self.known == "unknown") == bool(self.datasets):
            raise ValueError("training data names its `datasets`, or is `unknown` and names none")
        if self.known == "partly" and self.note is None:
            raise ValueError("training data that is `partly` known says in `note` what is missing")
        return self


def training_word(found: TrainingData | None) -> str:
    """Return `open`, `restricted`, `partly known` or `unknown`, the last for a model whose entry does not say."""
    return WORDS["unknown" if found is None else found.known]


def training_text(found: TrainingData | None) -> str:
    """Return what is known of the training data: the word, the data sets it rests on, then the note.

    Restricted data sets come with their terms and the address of these.
    """
    word = training_word(found)
    if found is None:
        return word
    limited = "; ".join(f"{r.name} ({r.terms}, {r.link})" for r in found.restricted)
    names = limited or ", ".join(found.datasets)
    said = f"{word}: {names}" if names else word
    return f"{said}. {found.note}" if found.note else said


def terms_text(record: License | None, found: TrainingData | None) -> str:
    """Return the license of a model's weights with what is known of its training data, as a result records them."""
    return f"{'no license record' if record is None else record.expression}; training data: {training_text(found)}"


def training_line(models: Iterable[tuple[str, TrainingData | None]]) -> str:
    """Return one line that names, by kind, the `models` whose data is not known to be open; empty when there is none.

    `models` are ids, each with its training data.
    """
    kinds: dict[str, dict[str, None]] = {WORDS[kind]: {} for kind in TO_TELL}
    for name, found in models:
        if (word := training_word(found)) in kinds:
            kinds[word][name] = None
    said = "; ".join(f"{word} for {', '.join(names)}" for word, names in kinds.items() if names)
    return (
        f"training data of the models: {said} (the models of a tool, `sl.models(<tool>)`, have the details)"
        if said
        else ""
    )
